"""CUDA evidence must keep the pinned selection separate from later runs."""
import json
from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools'))
from runtime import verify_sources
from support_matrix import render, state, validate


@pytest.fixture
def results():
    return json.loads((ROOT / 'support/results.json').read_bytes())


def test_only_pinned_run_controls_cuda_status(results):
    task = {'id': 'unit-tests'}
    data = results['cuda_units']
    assert state(task, 'CUDA', results) == 'blocked'
    for node in data['candidate']['outcomes']:
        data['candidate']['outcomes'][node] = 'passed'
    assert state(task, 'CUDA', results) == 'blocked'
    assert state({'id': 'example'}, 'CUDA', results) == 'unverified'


def test_cuda_totals_and_skips(results):
    _, page = render(verify_sources(), results, True)
    expected = {
        'Pinned Jittor': '20 passed, 1 failed, 2 skipped',
        'Native PyTorch': '21 passed, 0 failed, 2 skipped',
        'Previous Jittor pin': '14 passed, 7 failed, 2 skipped',
        'Jittor retest': '20 passed, 1 failed, 2 skipped',
        'Previous PyTorch run': '20 passed, 1 failed, 2 skipped',
    }
    for role, outcome in expected.items():
        row, = [line for line in page.splitlines() if line.startswith(f'| {role} |')]
        assert row.split('|')[3].strip() == outcome
    assert 'Failed: Timeout >180.0s' in page
    assert '30/30' in page


@pytest.mark.parametrize('field', ['core_commit', 'fallback_delta', 'raw_sha256',
                                   'outcomes', 'failures', 'sources', 'transfer', 'skip'])
def test_reject_invalid_cuda_evidence(results, field):
    data = results['cuda_units']
    run = data['pinned']
    if field == 'core_commit':
        run[field] = data['candidate'][field]
    elif field == 'fallback_delta':
        run[field] = 1
    elif field == 'raw_sha256':
        run[field].pop()
    elif field in ('outcomes', 'failures'):
        run[field].popitem()
    elif field == 'sources':
        data[field].popitem()
    elif field == 'transfer':
        data['transfer_check']['verified_outputs']['manual'] = 9
    elif field == 'skip':
        outcomes = data['candidate']['outcomes']
        outcomes[next(n for n in outcomes if outcomes[n] == 'skipped')] = 'passed'
    with pytest.raises(ValueError):
        validate(results, verify_sources())


@pytest.mark.parametrize('field', ['core_commit', 'timing_node', 'raw_sha256'])
def test_reject_stale_pin_transfer_report(results, field):
    cuda = results['cuda_units']
    cuda['pinned_transfer_check'][field] = 'invalid'
    with pytest.raises(ValueError):
        validate(results, verify_sources())


def test_previous_pin_cannot_duplicate_current_run(results):
    cuda = results['cuda_units']
    cuda['prior_pinned'] = cuda['pinned']
    with pytest.raises(ValueError):
        validate(results, verify_sources())
