from types import SimpleNamespace

import pytest

from App.invoicing import analog_ranker as ranker, document_graph


@pytest.fixture
def search(monkeypatch):
    wide = []
    monkeypatch.setattr(document_graph, 'expand', lambda q, index, base, eligible: base)
    monkeypatch.setattr(ranker.knowledge, 'version', lambda: 1)
    monkeypatch.setattr(ranker.af, 'product_view', lambda name, snapshot: SimpleNamespace(
        type_id='adapter' if 'переход' in name else 'coupling',
        materials={'ппр'}, norm='муфта ппр', raw=name, roots={'муфт'}))
    monkeypatch.setattr(ranker.af, '_graph_pair', lambda *args: (False,))
    monkeypatch.setattr(ranker.af, '_type_relation', lambda *args: (1, 1, 0))
    monkeypatch.setattr(ranker, '_score_card', lambda q, c, *a, **kw:
                        (c.get('prob', .92), [], [0.] * len(ranker.af.FEATURES)))
    def pool(names, snapshot):
        types = ['adapter' if 'переход' in name else 'coupling' for name in names]
        return dict(types=types, norms=names, roots=[{'муфт'}]*len(names),
                    by_type={'coupling': [i for i,t in enumerate(types) if t == 'coupling']})
    monkeypatch.setattr(ranker, '_build_catalog_pool', pool)
    def wider(view, snapshot, pool):
        wide.append(True)
        return dict.fromkeys(range(len(pool['types'])), 'type')
    monkeypatch.setattr(ranker, '_wide_positions', wider)
    def run(cards):
        return ranker.rerank('муфта ппр', {'items': cards}, [],
                             eligible=lambda c: c.get('stock', 5) >= 2 and not c.get('occupied'))
    return run, wide


def cards():
    return [dict(id=str(i), name=f'муфта ппр {i}') for i in range(5)]


def test_same_material_sufficient(search):
    run, wide = search
    found = run(cards() + [dict(name='муфта переходная', id='other')])
    assert len(found) == 5 and not wide
    assert all(c['search_level'] == 1 and c['requires_review'] for c in found)


def test_same_type_before_related(search):
    run, wide = search
    found = run(cards()[:4] + [dict(name='муфта стальная', id='steel', prob=.99)])
    assert [c['search_level'] for c in found] == [1, 1, 1, 1, 2]
    assert not wide


@pytest.mark.parametrize('change', [dict(occupied=True), dict(stock=1), dict(service=True),
                                    dict(prob=.79), dict(name='муфта ппр 0')])
def test_only_accepted_distinct_available_options_stop_expansion(search, change):
    run, wide = search
    items = cards()
    items[-1].update(change)
    found = run(items + [dict(name='муфта переходная', id='other', prob=.99)])
    assert wide == [True]
    assert found[-1]['id'] == 'other' and found[-1]['search_level'] == 3
    assert found[-1]['requires_review']
    if 'name' not in change:
        assert all(c['id'] != '4' for c in found)
