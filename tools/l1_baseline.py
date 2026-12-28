"""Read the historical example runs without changing pinned support states."""
import csv
import hashlib
import re

from runtime import ROOT

BACKENDS = ('torch', 'jittor')
DEVICES = ('cpu', 'cuda')
LABELS = {
    'passed': ('通过', 'Pass'),
    'failed': ('失败', 'Fail'),
    'blocked': ('前置阻塞', 'Blocked'),
    'incomplete': ('证据不足', 'Incomplete'),
    'unavailable': ('缺硬件', 'No hardware'),
}


def load(meta, config, tasks):
    if meta['ray_commit'] != config['commit'] or any(
            not re.fullmatch('[a-f0-9]{40}', meta[key]) for key in ('core_commit', 'base_commit', 'upstream_merge', 'source_tree')):
        raise ValueError('Invalid experiment revision')
    text = (ROOT / 'support/l1_baseline.csv').read_text(encoding='utf-8')
    if hashlib.sha256(text.encode()).hexdigest() != meta['sha256']:
        raise ValueError('L1 evidence digest mismatch')
    return index(csv.DictReader(text.splitlines()), tasks)


def index(records, tasks):
    by_task = {task['id']: {} for task in tasks}
    paths = {task['id']: task['paths'] for task in tasks}
    for row in records:
        task, device, backend = row['task_id'], row['device'], row['backend']
        if row['source'] not in paths.get(task, []):
            raise ValueError('Unexpected source for ' + task)
        if not row['job'].isdigit() or any(not re.fullmatch('[a-f0-9]{64}', row[key])
                                           for key in ('source_sha256', 'artifact_sha256')):
            raise ValueError('Missing L1 evidence for ' + task)
        hardware = (device, backend) == ('hardware', 'both')
        if not hardware and (device not in DEVICES or backend not in BACKENDS):
            raise ValueError('Invalid execution role')
        if (row['status'] not in LABELS or (row['status'] == 'unavailable') != hardware
                or row['external'] not in ('', 'yes')):
            raise ValueError('Invalid execution status')
        cells = by_task[task]
        if (device, backend) in cells:
            raise ValueError('Duplicate observation for ' + task)
        cells[device, backend] = row
    for task, cells in by_task.items():
        if ('hardware', 'both') in cells:
            if len(cells) != 1:
                raise ValueError('Hardware check conflicts with execution')
            continue
        if not cells or any((device, peer) not in cells for device, _ in cells for peer in BACKENDS):
            raise ValueError('Missing task or reference for ' + task)
        if len({(r['source'], r['source_sha256']) for r in cells.values()}) != 1:
            raise ValueError('Mixed example sources for ' + task)
    return by_task


def passed(cells, backend):
    statuses = [r['status'] for (device, role), r in cells.items() if role == backend]
    return bool(statuses) and all(status == 'passed' for status in statuses)


def legend(meta, config, en):
    revision = meta['core_commit'][:8]
    pin = config['core_commit'][:8]
    merge = meta['upstream_merge']
    link = f"[`{merge[:8]}`](https://github.com/Jittor/jittor/commit/{merge})"
    if en:
        return (f'The historical L1 baseline uses `{revision}`, whose source tree matches upstream {link}. '
                f'A historical result alone does not verify the pinned build `{pin}`. '
                '† External framework, environment check only.')
    return (f'L1 历史基线来自实测提交 `{revision}`，源码与上游 {link} 一致。'
            f'仅列历史结果时，仓库锁定版 `{pin}` 在该设备上仍未验证。'
            '† 使用外部框架，仅验证环境。')


def device_result(cells, device, revision, en):
    """Return the integration label, scope and jobs for one selected device."""
    key = device.lower()
    run = cells.get((key, 'jittor'))
    if run is None:
        return None
    ref = cells[key, 'torch']
    result = LABELS[run['status']][en]
    label = f'L1 {result}'
    if run['external']:
        label += '†'
    filename = run['source'].rsplit('/', 1)[-1]
    scope = f'L1 · `{revision[:8]}` · `{filename}`'
    oracle = LABELS[ref['status']][en]
    evidence = f"Jittor {result} (`{run['job']}`) · PyTorch {oracle} (`{ref['job']}`)"
    return label, scope, evidence


def overall_counts(table):
    torch, jt = [sum(passed(cells, role) for cells in table.values()) for role in BACKENDS]
    return f'Jittor {jt}/{len(table)} · PyTorch {torch}/{len(table)}'


def external_counts(table, en):
    remaining = {task: cells for task, cells in table.items()
                 if not any(row['external'] for row in cells.values())}
    count = len(table) - len(remaining)
    if en:
        return (f'The totals include {count} tasks marked † for external frameworks. '
                f'Excluding these tasks, the counts are {overall_counts(remaining)}.')
    return (f'总数包含 {count} 项标有 † 的外部框架任务。'
            f'单独扣除这些任务后，结果为 {overall_counts(remaining)}。')


def summary(table, en):
    counts = overall_counts(table) + '\n\n' + external_counts(table, en)
    if en:
        return f'[Historical L1 baseline](l1-baseline.en.md) · {counts}'
    return f'[L1 历史基线](l1-baseline.md) · {counts}'


def by_component(table, en):
    """Group representative source paths without changing task order or IDs."""
    groups = {}
    for cells in table.values():
        source = next(iter(cells.values()))['source']
        component = 'rllib' if source.startswith('rllib/') else source.split('/')[2]
        groups.setdefault(component, []).append(cells)
    header = ('| Component | Tasks | Jittor passes | PyTorch passes | PyTorch only | Neither completed |'
              if en else '| 模块 | 任务数 | Jittor 通过 | PyTorch 通过 | 仅 PyTorch 通过 | 两端均未完整通过 |')
    lines = ['## Results by component' if en else '## 分模块结果', '',
             header, '|---|---:|---:|---:|---:|---:|']
    names = {'train': 'Train', 'tune': 'Tune', 'data': 'Data', 'serve': 'Serve',
             'rllib': 'RLlib', 'air': 'AIR', 'util': 'Util'}
    for component, entries in groups.items():
        pairs = [(passed(c, 'jittor'), passed(c, 'torch')) for c in entries]
        jt = sum(j for j, _ in pairs)
        torch = sum(t for _, t in pairs)
        lines.append(f'| {names[component]} | {len(entries)} | {jt} | {torch} | '
                     f'{pairs.count((False, True))} | {pairs.count((False, False))} |')
    lines += ['', ('The two Serve hardware checks count in the last column. A gap alone does not '
                   'identify which project needs a fix.' if en else
                   '最后一列含 Serve 的两项专用硬件检查。两端结果不同的任务仍需逐项定位原因。'), '']
    return lines


def gaps(table, tasks, en):
    """Show where the reference completed the entire selection and Jittor did not."""
    rows = []
    page = 'validation.en.md' if en else 'validation.md'
    for task in tasks:
        cells = table[task['id']]
        if not passed(cells, 'torch') or passed(cells, 'jittor'):
            continue
        title = task['en' if en else 'zh']
        issues = []
        for device in DEVICES:
            run = cells.get((device, 'jittor'))
            if run and run['status'] != 'passed':
                issues.append(f"{device.upper()} · {LABELS[run['status']][en]}")
        rows.append(f"| [{title}]({page}#{task['id']}) | {' / '.join(issues)} |")
    heading = ('Tasks passed only by PyTorch' if en else '仅 PyTorch 完整通过的任务')
    return [f'## {heading} ({len(rows)})', '',
            ('| Task and evidence | Jittor outcome by affected device |' if en else
             '| 任务与证据 | Jittor 未通过的设备及结果 |'), '|---|---|', *rows, '']


def render(meta, table, tasks, en, progress=''):
    header = '# L1 example baseline' if en else '# L1 示例对照表'
    lines = [header, '', '[中文](l1-baseline.md) · [English](l1-baseline.en.md)', '',
             *([progress, '', '## Historical baseline' if en else '## 历史基线', ''] if progress else []),
             overall_counts(table), '', external_counts(table, en), '',
             f"Ray `{meta['ray_commit']}` · Jittor `{meta['core_commit']}`", '',
             (f"The tested build includes the DDP placement, NCCL timeout and serialization fixes. "
              f"It matches the source tree of [upstream merge `{meta['upstream_merge'][:8]}`]"
              f"(https://github.com/Jittor/jittor/commit/{meta['upstream_merge']}). "
              "The [support matrix](support.en.md) keeps pinned results separate." if en else
              f"实测版本包含 DDP 设备分配、NCCL 超时和序列化修复，源码与"
              f"[上游合并提交 `{meta['upstream_merge'][:8]}`]"
              f"(https://github.com/Jittor/jittor/commit/{meta['upstream_merge']}) 一致。"
              "[支持表](support.md)单独标明仓库锁定版结果。"), '',
             f"Git tree · `{meta['source_tree']}`", '',
             ('A task counts once when its representative configuration passed on every selected '
              'device in that environment. A dash means unselected. Missing hardware stays in the '
              'denominator. Runs include reduced workloads and retries with different dependencies. '
              'They do not establish numerical parity, speed or coverage of every variant.' if en else
              '每个任务按环境分别计数，代表配置在所有选定设备上均通过才计 1 项。横线表示未选该设备。'
              '缺少硬件的任务保留在分母中。部分示例缩小了数据规模或更换依赖后复测。'
              '本表仅记录执行结果，数值一致性、性能及其余变体另行验收。'), '']
    lines += [("For Torch model export, the separate TensorFlow entry is excluded. The Lightning "
               "tuning example passed in the PyTorch environment with Lightning 1.9.5. "
               "The 2.2.5 retry failed in both environments." if en else
               "Torch 模型导出单独计分，TensorFlow 入口的结果不计入该项。Lightning 调参示例在原生环境"
               "配合 Lightning 1.9.5 通过，换用 2.2.5 后两端均失败。"), '']
    lines += [('| Environment | CPU | CUDA | All selected devices |' if en else
               '| 环境 | CPU | CUDA | 所选设备均通过 |'), '|---|---:|---:|---:|']
    for role, label in zip(BACKENDS, ('PyTorch', 'Jittor')):
        totals = []
        for device in DEVICES:
            values = [c[device, role]['status'] for c in table.values() if (device, role) in c]
            totals.append(f"{values.count('passed')}/{len(values)}")
        totals.append(f'{sum(passed(c, role) for c in table.values())}/{len(table)}')
        lines.append('| ' + ' | '.join([label, *totals]) + ' |')
    lines += [''] + by_component(table, en)
    lines += gaps(table, tasks, en)
    lines += ['## Task results' if en else '## 逐项结果']
    lines += ['', ('† The report flags an external framework. A pass covers the environment only. '
                   '[Jobs, sources and artifact digests](../support/l1_baseline.csv)' if en else
                   '† 表示报告明确标记为外部框架。这些任务仅证明对应环境能运行该路径。'
                   '[作业号、源文件和原始产物哈希](../support/l1_baseline.csv)'), '',
              ('| Task | PyTorch CPU | Jittor CPU | PyTorch CUDA | Jittor CUDA |' if en else
               '| 任务 | PyTorch CPU | Jittor CPU | PyTorch CUDA | Jittor CUDA |'),
              '|---|---|---|---|---|']
    for task in tasks:
        cells = table[task['id']]
        title = task['en' if en else 'zh']
        source = next(iter(cells.values()))['source']
        mark = ' †' if any(r['external'] for r in cells.values()) else ''
        values = [f"[{title}](https://github.com/ray-project/ray/blob/{meta['ray_commit']}/{source}){mark}"]
        for device in DEVICES:
            for role in BACKENDS:
                row = cells.get((device, role))
                values.append(LABELS[row['status']][en] if row else '—')
        if ('hardware', 'both') in cells:
            values[0] += ' (' + LABELS['unavailable'][en] + ')'
        lines.append('| ' + ' | '.join(values) + ' |')
    return '\n'.join(lines) + '\n'
