"""Collect concise search evidence for frequent unknown product families."""
from __future__ import annotations

import concurrent.futures
import json
import re
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "data/reference/syntetic/Unknown_Terms_V5.json"
OUTPUT = ROOT / "data/reference/syntetic/Unknown_Web_Research_V5.json"
MIN_FAMILY_SIZE = 5
WORKERS = 4


def strip_markdown(text: str) -> str:
    text = re.sub(r"!\[[^\]]*\]\([^)]*\)", " ", text)
    text = re.sub(r"\[([^\]]+)\]\([^)]*\)", r"\1", text)
    text = re.sub(r"https?://\S+", " ", text)
    text = re.sub(r"(?m)^\s*[*#>-]+\s*", " ", text)
    return " ".join(text.split())


def query_for(group: dict) -> str:
    key = str(group.get("group_key") or "")
    names = [str(x.get("name") or "") for x in group.get("items", [])[:3]]
    # Keep manufacturer/model identifiers when they appear in the example names.
    sample = " ".join(names[:2])
    return " ".join((key, sample)).strip()[:240]


def search(group: dict) -> dict:
    query = query_for(group)
    url = "https://r.jina.ai/http://search.yahoo.com/search?p=" + urllib.parse.quote(query)
    try:
        request = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(request, timeout=35) as response:
            text = response.read().decode("utf-8", "replace")
        marker = "## Search Results"
        if marker in text:
            text = text.split(marker, 1)[1]
        text = strip_markdown(text)
        return {
            "group_key": group.get("group_key"),
            "family_size": group.get("count", 0),
            "query": query,
            "evidence": text[:3000],
            "status": "results" if text else "empty",
        }
    except Exception as error:
        return {
            "group_key": group.get("group_key"),
            "family_size": group.get("count", 0),
            "query": query,
            "evidence": "",
            "status": f"search_error:{type(error).__name__}",
        }


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    groups = json.loads(SOURCE.read_text(encoding="utf-8-sig"))
    eligible = [g for g in groups if int(g.get("count", 0)) >= MIN_FAMILY_SIZE]
    cache = {}
    if OUTPUT.exists():
        try:
            cache = {x["group_key"]: x for x in json.loads(OUTPUT.read_text("utf-8"))}
        except (OSError, ValueError, KeyError):
            cache = {}
    todo = [
        g for g in eligible
        if g.get("group_key") not in cache
        or str(cache[g.get("group_key")].get("status", "")).startswith("search_error")
    ]
    print(f"frequent families={len(eligible)} cached={len(cache)} to_search={len(todo)}", flush=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=WORKERS) as executor:
        futures = {executor.submit(search, group): group for group in todo}
        for index, future in enumerate(concurrent.futures.as_completed(futures), 1):
            result = future.result()
            cache[result["group_key"]] = result
            if index % 10 == 0 or index == len(todo):
                ordered = [cache[g["group_key"]] for g in eligible if g.get("group_key") in cache]
                temporary = OUTPUT.with_suffix(".json.tmp")
                temporary.write_text(json.dumps(ordered, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
                temporary.replace(OUTPUT)
                print(f"searched {index}/{len(todo)}", flush=True)
    ordered = [cache[g["group_key"]] for g in eligible if g.get("group_key") in cache]
    OUTPUT.write_text(json.dumps(ordered, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    errors = sum(x["status"].startswith("search_error") for x in ordered)
    print(f"saved={len(ordered)} errors={errors} output={OUTPUT}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
