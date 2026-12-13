"""Check integer verification and corrupted-machine rejection."""
import pytest
from tools.verify_finite_machine import verify


def test_toggle_and_reset():
    table = [[0, 1], [1, 0], [0, 0]]
    result = verify(table, [0, 1], 0, table, 0)
    assert result['proved'] and result['transitions_checked'] == 6


def test_corrupted_generator():
    task = [[0, 1], [1, 0]]
    assert not verify([[0, 1], [0, 1]], [0, 1], 0, task, 0)['proved']


def test_swapped_labels():
    task = [[0, 1], [1, 0]]
    assert not verify(task, [1, 0], 0, task, 0)['proved']


def test_invalid_target():
    with pytest.raises(ValueError):
        verify([[2, 0]], [0, 1], 0, [[0, 1]], 0)


def test_single_axis_has_finite_signed_margin():
    import torch
    from tools.permframe import axis_maps
    frame = torch.ones(1, 1, dtype=torch.float64)
    maps, report = axis_maps(torch.zeros(1, 1, 1, dtype=torch.float64), frame)
    assert maps is None
    assert report['half_axis_distance'] == 1.0
