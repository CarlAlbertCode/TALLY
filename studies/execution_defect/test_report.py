"""Reject corrupted released machine outputs independently of extraction."""
import copy
import json
import pytest
from report import HERE, verify_machine
from calibrate import calibrate


@pytest.mark.parametrize('name', ['canonical', 'labels', 'randomized'])
def test_released_machine_and_corruptions(name):
    machine = json.loads((HERE/f'generality/{name}-machine.json').read_text())
    task = json.loads((HERE/f'generality/{name}-task.json').read_text())
    verify_machine(machine, task)
    corrupted = copy.deepcopy(machine)
    corrupted['readout'][1], corrupted['readout'][2] = corrupted['readout'][2], corrupted['readout'][1]
    with pytest.raises(AssertionError):
        verify_machine(corrupted, task)
    corrupted = copy.deepcopy(machine)
    corrupted['start'] = 1
    with pytest.raises(AssertionError):
        verify_machine(corrupted, task)


def test_frozen_calibration():
    saved = json.loads((HERE/'results/frozen-threshold.json').read_text())
    assert calibrate(HERE/'results')['threshold'] == pytest.approx(saved['threshold'], abs=1e-14)
