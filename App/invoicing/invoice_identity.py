"""A product may occur once in a document, including its split lines."""


def product_keys(item):
    if not item or item.get("service"):
        return set()
    keys = set()
    for field, value in (("id", item.get("catalog_id") or item.get("id")),
                         ("code", item.get("code")), ("uuid", item.get("uuid")),
                         ("name", item.get("name"))):
        if value:
            text = " ".join(str(value).casefold().replace("ё", "е").split())
            if text and text != "00000000-0000-0000-0000-000000000000":
                keys.add((field, text))
    return keys


def duplicate_rows(rows):
    owners = {}
    for row_id, item in rows:
        keys = product_keys(item)
        first = next((owners[k] for k in keys if k in owners), None)
        if first is not None:
            yield row_id, first
        else:
            owners.update(dict.fromkeys(keys, row_id))
