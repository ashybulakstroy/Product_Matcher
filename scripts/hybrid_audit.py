"""Offline, read-only audit of draft rows. Run as python -m scripts.hybrid_audit JOB_ID.

Requires scikit-learn >=1.3. Optional local llama-server at 127.0.0.1:18766.
No edits to the invoice, training data, main ranker or stock.
"""
import argparse
import hashlib
from html import escape
import json
from pathlib import Path
import re
import tempfile
from urllib.request import urlopen, Request

import numpy as np
from App.invoicing import hybrid_search as hybrid
from App.invoicing.catalog_1c import catalog
from App.ocr.ocr_catalog_eval import load_catalog


def clusters(names):
    """Shared text space. Limit quadratic clustering to the 1C + receipt sample."""
    from sklearn.cluster import AgglomerativeClustering, MiniBatchKMeans, HDBSCAN
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.decomposition import TruncatedSVD
    from sklearn.preprocessing import normalize
    from threadpoolctl import threadpool_limits
    entries, _ = load_catalog(Path("data/reference/torgsoft_ref"))
    corpus = names + [e["name"] for e in entries]
    matrix = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 4), min_df=2,
                             sublinear_tf=True, dtype=np.float32).fit_transform(corpus)
    with threadpool_limits(2):
        x = normalize(TruncatedSVD(96, random_state=17, n_iter=4).fit_transform(matrix))
        k = MiniBatchKMeans(n_clusters=300, random_state=17, n_init=3, batch_size=1024)
        yield "KMeans", k.fit_predict(x)[:len(names)]
        sample = x[:len(names)].astype(float)
        yield "Ward", AgglomerativeClustering(n_clusters=300).fit_predict(sample)
        yield "HDBSCAN", HDBSCAN(min_cluster_size=4, min_samples=3).fit_predict(sample)


def purpose(name, context):
    """Generate and cache hypotheses locally. No product decisions are learned."""
    prompt = ("Выбери ОДНУ функцию товара из списка. Ответ только номер. "
              "Если данных недостаточно, выбери 0. Категория чека: " + context +
              ". Список: 0 неизвестно, " +
              ", ".join(f"{i} {label}" for i, label in enumerate(hybrid.FUNCTIONS, 1))
              + ". Товар: " + name)
    key = hashlib.sha256(("qwen2.5-1.5b:" + prompt).encode()).hexdigest()
    path = Path(tempfile.gettempdir()) / ("purpose-" + key + ".txt")
    if not path.exists():
        body = {"messages": [{"role": "user", "content": prompt}], "temperature": 0, "max_tokens": 5}
        req = Request("http://127.0.0.1:18766/v1/chat/completions", json.dumps(body).encode(),
                      {"Content-Type": "application/json"})
        with urlopen(req, timeout=90) as response:
            answer = json.load(response)["choices"][0]["message"]["content"]
        path.write_text(answer, encoding="utf8")
    value = path.read_text(encoding="utf8").strip()
    if value.isdecimal() and 0 < int(value) <= len(hybrid.FUNCTIONS):
        return list(hybrid.FUNCTIONS)[int(value)-1]
    return None


def render(report):
    def esc(value):
        return escape(str(value))

    blocks = ['''<!doctype html><html lang="ru"><meta charset="utf-8">
    <meta name="viewport" content="width=device-width,initial-scale=1">
    <title>Подбор из остатков 1С</title><style>
    body{background:#eef3f6;color:#142840;font:16px/1.5 system-ui;margin:auto;max-width:1080px;padding:3%}
    section{background:white;border-radius:12px;padding:22px;margin:20px 0;overflow:auto;break-inside:avoid}
    h2{font-size:19px;margin:0}table{border-collapse:collapse;width:100%;font-size:14px}
    td,th{padding:9px;border-bottom:1px solid #dae3ea;text-align:left;vertical-align:top}
    aside{background:#fff2ce;padding:12px;margin:12px 0}small{color:#436078}</style>''',
    f'<h1>Подбор из остатков 1С · {report["filled"]} из {report["total"]}</h1>',
    f'<small>Задание {esc(report["job"])} · Остатки на {esc(report["stock_as_of"])}</small>',
    f'<p>Тема чека — {esc(report["topic"])}. Показаны только незаполненные строки. '
    'Назначение от модели — гипотеза. Группировка по названиям не подтверждает взаимозаменяемость. '
    'В документ изменения не внесены.</p>']
    for d in report["diagnostics"]:
        blocks.append(f'<section><h2>№ {esc(d["row"])} · {esc(d["query"])} · нужно {esc(d["quantity"])}</h2>'
                      f'<p>По названию — {esc(", ".join(d["purpose"]) or "не определено")}. '
                      f'По модели — {esc(d["model_hypothesis"] or "нет ответа")}. '
                      f'<b>{esc(d["status"]).capitalize()}</b></p>')
        for g in d["check_combined_stock"]:
            blocks.append(f'<aside>{esc(g["name"])} · {esc(" + ".join(g["parts"]))} = '
                          f'{esc(g["total"])} {esc(g["unit"])} Уточните, независимы ли остатки, '
                          'совпадают ли характеристики и допустимо ли разделение. Карточки не объединены.</aside>')
        blocks.append('<small>Карточек в одной группе с запросом · ' +
                      ' · '.join(f'{esc(k)} {v}' for k,v in d['cluster_sizes'].items()) + '</small>')
        blocks.append('<table><tr><th>Карточка 1С</th><th>Остаток</th><th>Совпадения</th><th>Ограничения</th></tr>')
        for c in d['candidates']:
            signals = c['groups'] + c['clusters'] + (['тема чека'] if c['context'] else []) + (['модель'] if c['llm'] else [])
            blocks.append(f'<tr><td>{esc(c["name"])}</td><td>{esc(c["stock"])} {esc(c["unit"])}</td>'
                          f'<td>{esc(", ".join(signals))}</td><td>{esc(", ".join(c["reasons"]) or "Проверить вручную")}</td></tr>')
        blocks.append('</table></section>')
    return ''.join(blocks) + '</html>'


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("job")
    parser.add_argument("--llm", action="store_true")
    args = parser.parse_args()
    if not re.fullmatch("[a-f0-9]{32}", args.job):
        parser.error("expected a job ID")
    with urlopen(f"http://127.0.0.1:8021/api/jobs/{args.job}/invoice", timeout=120) as r:
        model = json.load(r)
    rows = model["generation"]["items"]
    stock = catalog()
    cards = [c for c in stock["items"] if not c.get("service") and c.get("name")]
    if not cards:
        parser.error("Нет доступной номенклатуры 1С")
    names = [c["name"] for c in cards] + [r["source_name"] for r in rows]
    files = [(p.name,p.stat().st_size,p.stat().st_mtime_ns)
             for p in sorted(Path("data/reference/torgsoft_ref").glob("*.xlsx"))]
    digest = hashlib.sha256(json.dumps([names,files], ensure_ascii=False).encode()).hexdigest()
    cache = Path(tempfile.gettempdir()) / ("hybrid-" + digest + ".npz")
    if not cache.exists():
        np.savez(cache, **dict(clusters(names)))
    with np.load(cache, allow_pickle=False) as z:
        labels = {k: v for k, v in z.items()}
    report = hybrid.audit_rows(rows, cards, labels, purpose if args.llm else None)
    report.update(job=args.job, stock_as_of=stock["stock_as_of"], snapshot=stock["snapshot_id"])
    path = Path(tempfile.gettempdir()) / ("hybrid-" + args.job + ".json")
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf8")
    path.with_suffix(".html").write_text(render(report), encoding="utf8")
    print(path)


if __name__ == "__main__":
    main()
