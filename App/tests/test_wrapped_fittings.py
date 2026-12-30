from App.ocr.catalog_retry import _resolved_thread
from App.ocr.receipt_editing import initialize_row


def test_thread_requires_matching_size_and_explicit_reading():
    name = 'PPR Американка Ø32/15 папа JAKKO'
    match = dict(gap=0, top_matches=[dict(name=name.replace('папа', 'мама')), dict(name=name)])
    candidate = dict(best=dict(name=name, score=94))
    original = 'PPR Американка 032/15 nana JAKKO'
    assert _resolved_thread(original, name, match, candidate)
    assert not _resolved_thread(original, name.replace('32', '25'), match, candidate)
    assert not _resolved_thread(original, name.replace('папа', 'мама'), match, candidate)


def test_tied_catalog_names_need_confirmation():
    row = dict(kind='product', cells={'name': {'text': 'nana'}},
               match=dict(status='review', gap=0, best=dict(name='мама', score=90, normalized='мама')))
    initialize_row(row)
    assert row['needs_name_review']
    assert row['name'] == 'nana'
