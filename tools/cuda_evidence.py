"""Validate and display selected CUDA pytest runs separately from CPU results."""
from collections import Counter
import re


ROLES = ('pinned', 'reference', 'prior_pinned', 'candidate', 'prior_reference')


def validate_cuda(data, config):
    selection = config['cuda_tests']
    nodes = selection['single'] + selection['dual']
    if (data['ray_commit'] != config['commit'] or data['sources'] != selection['sources']
            or {n.split('::')[0] for n in nodes} != set(data['sources'])):
        raise ValueError('CUDA test source mismatch')
    if len(set(nodes)) != len(nodes) or not nodes:
        raise ValueError('Invalid CUDA selection')
    if data['pinned']['core_commit'] != config['core_commit']:
        raise ValueError('Wrong pinned Jittor revision')
    if data['pinned']['core_commit'] == data['prior_pinned']['core_commit']:
        raise ValueError('Prior and current CUDA pins must differ')
    for role in ROLES:
        run = data[role]
        if role in ('reference', 'prior_reference'):
            if run['backend'] != 'torch' or run['core_commit'] is not None:
                raise ValueError('Expected native Torch reference')
        elif (run['backend'] != 'jittor' or run['fallback_delta'] != 0
              or not re.fullmatch('[0-9a-f]{40}', run['core_commit'])):
            raise ValueError('Invalid CUDA framework or fallback count')
        hashes = run['raw_sha256']
        if (len(hashes) != 1 + len(selection['dual']) or len(set(hashes)) != len(hashes)
                or not all(re.fullmatch('[0-9a-f]{64}', h) for h in hashes)):
            raise ValueError('Missing CUDA report digest')
        outcomes = run['outcomes']
        if set(outcomes) != set(nodes) or set(outcomes.values()) - {'passed', 'failed', 'skipped'}:
            raise ValueError('Incomplete CUDA outcomes')
        if {n for n in nodes if outcomes[n] == 'failed'} != set(run['failures']):
            raise ValueError('CUDA failure details do not match outcomes')
    skipped = set(data['skip_reasons'])
    for role in ROLES:
        if {n for n, v in data[role]['outcomes'].items() if v == 'skipped'} != skipped:
            raise ValueError('CUDA skips differ from reported Arrow cases')
    for role, key in (('pinned', 'pinned_transfer_check'), ('candidate', 'transfer_check')):
        validate_transfer(data[key], data[role], config)
    if data['transfer_check']['timing_node'] != data['pinned_transfer_check']['timing_node']:
        raise ValueError('Transfer checks refer to different tests')


def validate_transfer(check, run, config):
    if (check['timing_node'] not in run['failures']
            or check['shape'] != [4096, 4096] or check['dtype'] != 'float32'
            or check['backend'] != 'jittor' or check['device'] != 'cuda:0'
            or check['core_commit'] != run['core_commit']
            or check['ray_commit'] != config['commit'] or check['fallback_delta'] != 0
            or check['verified_outputs'] != {'manual': 10, 'loader-off': 10, 'loader-on': 10}
            or not re.fullmatch('[0-9a-f]{64}', check['raw_sha256'])):
        raise ValueError('Invalid supplemental transfer check')


def counts(run, en):
    tally = Counter(run['outcomes'].values())
    labels = ('passed', 'failed', 'skipped') if en else ('通过', '失败', '跳过')
    return (', ' if en else '，').join(f'{tally[key]} {label}' for key, label in
                     zip(('passed', 'failed', 'skipped'), labels))


def details(data, en):
    lines = ['### CUDA', '',
             ('Only the pinned run determines support. The follow-up runs use the same selection.'
              if en else '支持状态以锁定版为准。复测使用同一组选定节点。'), '',
             ('| Run | Version | Outcome | Slurm |' if en else '| 环境 | 版本 | 结果 | 作业 |'),
             '|---|---|---|---|']
    labels = (('Pinned Jittor', 'Native PyTorch', 'Previous Jittor pin', 'Jittor retest', 'Previous PyTorch run')
              if en else ('锁定版 Jittor', '原生 PyTorch', '旧锁定版 Jittor', 'Jittor 复测', '原 PyTorch 记录'))
    failures = []
    for role, label in zip(ROLES, labels):
        run = data[role]
        version = run['core_commit'] or run['torch_version']
        jobs = ', '.join(map(str, run['jobs']))
        lines.append(f'| {label} | `{version}` | {counts(run, en)} | {jobs} |')
        for node, error in run['failures'].items():
            failures.append(f'- {label} · `{node}` · `{error}`')
    lines += ['', ('**Failed calls**' if en else '**失败项**'), ''] + failures
    lines += ['', ('**Skipped nodes**' if en else '**跳过项**'), '']
    for node, reason in data['skip_reasons'].items():
        lines.append(f'- `{node}` · `{reason}`')
    lines += ['', data['pinned_hardware'], '', data['retest_hardware'], '', ('The pinned Jittor run and the retest failed the automatic transfer timing assertion. Each '
               'check validated device, dtype, shape and values for 30/30 outputs '
               '(10 manual, 10 with automatic transfer off, 10 on). Performance remains open.'
               if en else 'Jittor 锁定版与复测版均未通过自动搬运的耗时断言。各自的独立检查中，手动搬运、关闭自动搬运、'
               '开启自动搬运各 10 次，30/30 个输出的设备、类型、形状和数值均符合预期。性能优化待处理。'),
              '', ('[Node outcomes and report hashes](../support/results.json)' if en else
                   '[逐项结果和报告哈希](../support/results.json)'), '']
    return lines
