"""Historical runs must never upgrade the locked support matrix."""
import csv
import json
from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools'))
import l1_baseline as baseline
import l1_retest
from runtime import verify_sources
from support_matrix import state, tasks


@pytest.fixture
def data():
    config = verify_sources()
    results = json.loads((ROOT / 'support/results.json').read_bytes())
    return config, results, tasks(config)[1:]


def test_example_totals_and_pages(data):
    config, results, examples = data
    meta = results['l1_baseline']
    table = baseline.load(meta, config, examples)
    assert len(table) == 142
    assert sum(baseline.passed(c, 'torch') for c in table.values()) == 120
    assert sum(baseline.passed(c, 'jittor') for c in table.values()) == 97
    assert sum(('hardware', 'both') in c for c in table.values()) == 2
    assert sum(any(r['external'] for r in c.values()) for c in table.values()) == 11
    for en in (True, False):
        name = 'l1-baseline.en.md' if en else 'l1-baseline.md'
        retests = l1_retest.index_revisions(results, config, table)
        progress = l1_retest.progress_section(retests, table, examples, en)
        _, added = l1_retest.coverage(retests, table)
        assert progress.count("#task-") == len(added)
        assert all(f"#{task})" in progress for task in added)
        page = baseline.render(meta, table, examples, en, progress)
        assert page.index("111/142") < page.index("97/142")
        assert page == (ROOT / 'docs' / name).read_text(encoding='utf-8')
        assert meta['upstream_merge'] in page and meta['source_tree'] in page
        assert meta['core_commit'] in page


@pytest.mark.parametrize('en', [False, True])
def test_external_tasks_are_counted_once_and_shown_separately(data, en):
    config, results, examples = data
    meta = results['l1_baseline']
    table = baseline.load(meta, config, examples)
    external = [c for c in table.values() if any(r['external'] for r in c.values())]
    assert all(baseline.passed(c, role) for c in external for role in baseline.BACKENDS)
    for page in (baseline.summary(table, en), baseline.render(meta, table, examples, en)):
        assert 'Jittor 97/142 · PyTorch 120/142' in page
        assert 'Jittor 86/131 · PyTorch 109/131' in page


def test_baseline_never_changes_pinned_support(data):
    _, results, examples = data
    without = results.copy()
    del without['l1_baseline']
    for example in examples:
        for device in ('CPU', 'CUDA', 'ROCm', 'Ascend'):
            assert state(example, device, results) == state(example, device, without)


def test_partial_task_and_missing_hardware_do_not_pass():
    cells = {('cpu', 'jittor'): {'status': 'passed'}, ('cuda', 'jittor'): {'status': 'failed'}}
    assert not baseline.passed(cells, 'jittor')
    assert not baseline.passed({('hardware', 'both'): {'status': 'unavailable'}}, 'torch')


@pytest.mark.parametrize('field', ['sha256', 'ray_commit', 'core_commit', 'upstream_merge', 'source_tree'])
def test_reject_wrong_identity(data, field):
    config, results, examples = data
    meta = results['l1_baseline']
    with pytest.raises(ValueError):
        baseline.load({**meta, field: 'invalid'}, config, examples)


@pytest.mark.parametrize('issue', ['missing', 'duplicate', 'wrong_source', 'wrong_digest', 'no_artifact'])
def test_reject_bad_run(data, issue):
    _, _, examples = data
    with (ROOT / 'support/l1_baseline.csv').open(encoding='utf-8') as stream:
        rows = list(csv.DictReader(stream))
    if issue == 'missing':
        rows.pop(0)
    elif issue == 'duplicate':
        rows.append(rows[0])
    elif issue == 'wrong_source':
        rows[0]['source'] = 'unknown.py'
    elif issue == 'wrong_digest':
        rows[0]['source_sha256'] = '0' * 64
    else:
        rows[0]['artifact_sha256'] = ''
    with pytest.raises(ValueError):
        baseline.index(rows, examples)


@pytest.mark.parametrize('en', [False, True])
def test_support_and_validation_show_each_record_on_its_device(data, en):
    from support_matrix import render
    config, results, examples = data
    table = baseline.load(results['l1_baseline'], config, examples)
    support, ledger = render(config, results, en)
    rows = [row for row in support.splitlines() if row.startswith('| [')][1:]
    assert len(rows) == len(examples)
    seen = 0
    for task, row in zip(examples, rows):
        cells = table[task['id']]
        section = ledger.split(f'<a id="{task["id"]}"></a>')[1].split('<a id=')[0]
        for device, column in zip(('cpu', 'cuda', 'rocm', 'ascend'), row.split('|')[2:6]):
            key = (device, 'jittor')
            prefix = 'L1 '
            if key not in cells:
                assert prefix not in column
                continue
            run = cells[key]
            label = prefix + baseline.LABELS[run['status']][en]
            assert label in column and label in section
            assert ('†' in column) == bool(run['external'])
            assert run['job'] in section and cells[device, 'torch']['job'] in section
            if state(task, device.upper(), results) != 'unverified':
                assert ('Pinned ' if en else '锁定版') in column
            seen += 1
    assert seen == 192


@pytest.mark.parametrize('en', [False, True])
def test_component_summary_and_readme_match_the_runs(data, en):
    config, results, examples = data
    table = baseline.load(results['l1_baseline'], config, examples)
    groups = baseline.by_component(table, en)
    rows = [line.split('|')[2:-1] for line in groups if line.startswith('| ')][1:]
    assert len(rows) == 7
    assert [sum(map(int, col)) for col in zip(*rows)] == [142, 97, 120, 23, 22]
    readme = (ROOT / ('README.en.md' if en else 'README.md')).read_text(encoding='utf-8')
    for role in baseline.BACKENDS:
        for device in baseline.DEVICES:
            statuses = [c[device, role]['status'] for c in table.values() if (device, role) in c]
            assert f"{statuses.count('passed')}/{len(statuses)}" in readme
        assert f"{sum(baseline.passed(c, role) for c in table.values())}/{len(table)}" in readme

    gaps = baseline.gaps(table, examples, en)
    expected = [task['id'] for task in examples if baseline.passed(table[task['id']], 'torch')
                and not baseline.passed(table[task['id']], 'jittor')]
    assert len(expected) == 23
    assert [row.split('#')[1].split(')')[0] for row in gaps if row.startswith('| [')] == expected
