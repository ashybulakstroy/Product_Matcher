"""Read-only checks of saved native receipts, edits, and downstream invoice fields."""
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from App.invoicing.receipt_adapter import snapshot_from_receipt
from App.invoicing.training_pairs import raw_predzakaz_items
from App.ocr.receipt_editing import apply_edit, parse_number


def check(receipt):
    snapshot = snapshot_from_receipt(receipt)
    rows = [row for row in receipt['rows'] if row['kind'] == 'product']
    items = raw_predzakaz_items(receipt)
    assert len(snapshot.lines) == len(rows) == len(items)
    for row, line, item in zip(rows, snapshot.lines, items):
        assert line.row_id == row['row_id']
        assert line.ocr_name == row['cells']['name']['text']
        for key in ('quantity','price'):
            assert key not in row
            assert getattr(line,key) == parse_number(row['cells'][key]['text'])
            assert item[key] == row['cells'][key]['text']
    return len(rows)


def main():
    count = products = 0
    for path in sorted((ROOT/'data/output').glob('*/receipt.json')):
        r = json.loads(path.read_bytes())
        if 'calculation' not in r or not r.get('math_match'):
            continue
        products += check(r)
        count += 1
        if count == 1:
            row = next(x for x in r['rows'] if x['kind']=='product')
            value = row['cells']['quantity']['text']
            changed = apply_edit(r,dict(row=row['row_id'],quantity=str(parse_number(value)+1),
                                        revision=r['revision']),None)
            assert not changed['math_match']
            check(changed)
            restored = apply_edit(changed,dict(row=row['row_id'],quantity=value,
                                               revision=changed['revision']),None)
            assert restored['math_match']
            assert row['cells']['quantity']['text'] == value
            check(restored)
    assert count > 0
    print(f'{count} receipts, {products} product rows. Numeric edits and invoice fields OK.')


if __name__ == '__main__':
    main()
