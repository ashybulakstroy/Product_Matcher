import pytest
import torch
from App.train.critical_ctc import critical_ctc, critical_key

CHARS = ['', 'А', 'Б', 'Ø', '1', '2', '-', '3']


def loss(truth, predicted):
    scores = torch.zeros(len(predicted), 1, len(CHARS))
    for i, c in enumerate(predicted):
        scores[i, 0, CHARS.index(c)] = 5
    scores.requires_grad_()
    value = critical_ctc(scores, [[CHARS.index(c) for c in truth]], CHARS)
    value.backward()
    assert torch.isfinite(scores.grad).all()
    return value.item()


def test_critical_symbols_cost_more():
    assert loss('1', '2') > loss('А', 'Б')
    assert loss('Ø', 'А') > loss('А', 'Б')
    assert loss('А', '2') > loss('А', 'Б')
    assert loss('А-1', 'Б-1') > loss('А-Б', 'Б-Б')


@pytest.mark.parametrize('text,other', [('Ø15','15'), ('AB-12','AC-12'), ('A12','A13'),
                                        ('2,5','25'), ('130х480','130х450')])
def test_critical_changes(text,other):
    assert critical_key(text) != critical_key(other)


def test_missing_repeated_digit():
    assert loss('11', ['1','','1']) < loss('11', ['1','',''])


def test_new_error_in_already_incorrect_part_number():
    from App.train.critical_ctc import new_critical_errors
    assert new_critical_errors(['FR-0062/F2007'], ['FR-0062/F200 7'], ['FR-0062/FØ00 7']) == {0}
    assert new_critical_errors(['Ø185'], ['Ø195'], ['Ø186']) == {0}
    assert not new_critical_errors(['JET-8608'], ['JET-808'], ['JET-8608'])
    assert not new_critical_errors(['A-123'], ['A-124'], ['A-124'])
