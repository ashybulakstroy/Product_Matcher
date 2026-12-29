"""Rebuild derived Torgsoft search profiles without changing source fields."""
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from App.invoicing import product_knowledge as knowledge
from App.invoicing.name_fallback import profile
from scripts.product_purposes import GROUPS, CONTEXT, BRANCHES


def normalize(value):
    return " ".join(value.lower().replace("ё", "е").split())


def enrich(data, types):
    families = {}
    for line in GROUPS.strip().splitlines():
        if not line.strip():
            continue
        purpose, members = line.split("|")
        for label in members.split(","):
            families[normalize(label)] = purpose
    by_family = defaultdict(set)
    branches = defaultdict(Counter)
    labels = {}
    for tid, kind in types.items():
        labels[tid] = kind["canonical_term"]
    for card in data["products"]:
        s = card["search_profile"]
        if s.get("type_id") and s.get("type"):
            labels[s["type_id"]] = s["type"]
            path = tuple(s.get("category", []))
            if len(path) >= 3 and s.get("type_source") == "name_parser":
                branches[path][s["type_id"]] += 1
    purposes = {tid:families[normalize(label)] for tid,label in labels.items() if normalize(label) in families}
    for tid, purpose in purposes.items():
        by_family[purpose].add(tid)
    for tid, kind in types.items():
        purpose = purposes.get(tid)
        aliases = [a for a in kind.get("aliases", []) if re.fullmatch(r"[\w .-]+", a)
                   and normalize(a) != normalize(labels[tid])]
        rules = {"aliases": aliases, "purpose": purpose,
                 "related": sorted(by_family[purpose] - {tid}) if purpose else []}
        kind["document_profile"] = {k:v for k,v in rules.items() if v}
    for card in data["products"]:
        s = card["search_profile"]
        path = tuple(s.get("category", []))
        tid = s.get("type_id")
        votes = branches.get(path)
        if not tid and votes:
            leader, count = votes.most_common(1)[0]
            if count >= 5 and count >= .9 * sum(votes.values()):
                tid = leader
                s["category_hint"] = {"type_id": tid, "type": labels[tid],
                                      "support": count, "total": sum(votes.values())}
        rule = types.get(tid, {}).get("document_profile", {})
        if rule.get("purpose"):
            s.setdefault("purpose", rule["purpose"])
            s["purpose_source"] = "category_hint" if "category_hint" in s else "type_group"
        if path == ("Узоры",) and normalize(card["GoodName"]).startswith("узор "):
            s["purpose"] = families["узор"]
            s["purpose_source"] = "category_hint"
            s["related_type_ids"] = sorted(by_family[s["purpose"]])
        if rule.get("related"):
            s.setdefault("related_type_ids", rule["related"])
        for label, branch, purpose, example in CONTEXT:
            if normalize(s.get("type", "")) == label and branch in path:
                s["purpose"] = purpose
                s["purpose_source"] = "category_hint"
                s["related_type_ids"] = sorted(by_family[families.get(example)] - {tid})
                break
        if rule.get("aliases"):
            s["aliases"] = rule["aliases"]
        if not s.get("purpose") and not s.get("definition"):
            for part in reversed(path):
                if part not in BRANCHES or (part == "Патрон" and "Электрика" not in path):
                    continue
                purpose, example = BRANCHES[part]
                s.update(purpose=purpose, purpose_source="category_hint")
                links = sorted(key for key,value in labels.items() if key != tid and normalize(value) == example)
                if links:
                    s["related_type_ids"] = links
                break
        if votes and tid and votes[tid] >= 3:
            peers = sorted(k for k,n in votes.items() if k != tid and n >= 3 and n >= .15*sum(votes.values()))
            if peers and len(peers) <= 3:
                s["category_peers"] = peers
        if s.get("purpose") and not s.get("definition") and s.get("type"):
            s["functional_description"] = s["type"] + " — " + s["purpose"].lower() + "."
        if not s.get("type"):
            s["needs_type_review"] = True
        s["comparison_fields"] = sorted(set(s.get("attributes", {})) | set(s.get("description_attributes", {})))
    data["document_matching"]["type_purposes"] = purposes
    # Keep drilling tools linked in the shared type index even for queries
    # without a unique Torgsoft card. Do not include the separate chisel group.
    drilling = sorted(by_family["Сверление отверстий"])
    groups = data["document_matching"]["related_groups"]
    if len(drilling) > 1 and not any(set(drilling) <= set(group) for group in groups):
        groups.append(drilling)

FITTINGS = {
    "T1045": ("Отрезок трубы с резьбой на одном конце.", "наружная"),
    "T0359": ("Соединительная деталь трубопровода с резьбой разной длины на концах.", "наружная"),
    "T0046": ("Разъёмное соединение участков трубопровода.", ""),
    "T0047": ("Соединительная деталь для двух участков трубы.", ""),
    "T0416": ("Соединительная деталь для подключения трубы или шланга.", ""),
    "T1177": ("Резьбовой переходник с внутренней и наружной резьбой.", ""),
}


def main():
    version = knowledge.version()
    data = knowledge.load(version)
    types = {a["type_id"]: a for a in data["types"]}
    for tid, (description, thread) in FITTINGS.items():
        types[tid]["pipe_profile"] = {
            "definition": description, "purpose": "Соединение трубопровода",
            "typical_thread": thread, "source": "Описание типа для подбора аналогов",
        }
    data["document_matching"]["pipe_terms"] = {
        "резьбовой патрубок": ["полусгон", "полу сгон", "приварная резьба", "резьба приварная", "патрубок резьбовой", "резьбовой патрубок"],
        "сгон": ["сгон", "бочонок", "ниппель", "футорка"],
        "соединение": ["муфта", "штуцер", "американка"],
        "переход": ["переходник", "переход", "редукция"],
    }
    for card in data["products"]:
        name = card["GoodName"]
        info = knowledge._describe(name, version)
        tid = info[0] if info else card.get("candidate_type_id")
        kind = types.get(tid, {})
        fields = dict(info[2]) if info else {}
        fields.pop("описание", None)
        context = " ".join(str(card.get(key) or "") for key in ("ShortName", "Description", "TheSize"))
        extra = {}
        if context.strip():
            for key, values in profile(context, kind.get("canonical_term"))[1].items():
                if key not in fields and key not in ("числа", "маркировка") and len(values) == 1:
                    extra[key] = next(iter(values))
        path = card.get("category_path", [])[1:]
        pipe = kind.get("pipe_profile", {}) if "Сантехника" in path else {}
        search = {"type_id": tid, "type": info[1] if info else kind.get("canonical_term"),
                  "type_source": "name_parser" if info else card.get("type_source"),
                  "definition": pipe.get("definition") or kind.get("definition"),
                  "category": path, "attributes": fields, "description_attributes": extra}
        if pipe:
            search["purpose"] = pipe["purpose"]
            search["family"] = "Трубопроводные фитинги"
            search["typical_thread"] = pipe["typical_thread"]
            size = re.search(r"[Øø]\s*(\d+)\b", name)
            if size:
                fields["диаметр, мм"] = size[1]
            if "Чугун" in path:
                search["material_hint"] = "чугун"
        card["search_profile"] = {k:v for k,v in search.items() if v}
    enrich(data, types)
    from scripts.enrich_reviewed_families import enrich as enrich_reviewed
    enrich_reviewed(data)
    from scripts.enrich_catalog_terms import enrich as enrich_catalog
    enrich_catalog(data)
    output = knowledge.FILE
    tmp = output.with_suffix(".json.new")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(output)


if __name__ == "__main__":
    main()
