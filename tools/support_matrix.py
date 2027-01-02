#!/usr/bin/env python3
"""Generate task support and readable validation records in both languages."""
import argparse
import example_routes
import cuda_evidence
import hashlib
import json
import math
from pathlib import Path
import re

import l1_baseline
import l1_retest
import unit_retest
import training_evidence
from runtime import ROOT, verify_sources, measurement_hashes, payload_digest


TUNE_SMOKE = 'python/ray/tune/examples/tune_basic_example.py'
DATA_BASICS = 'doc/source/data/doc_code/key_concepts.py'
DATA_PREPROCESSORS = 'doc/source/data/doc_code/preprocessors.py'
PREPROCESS_CHECKS = {
    'split_first', 'split_second', 'fit_transform', 'transform', 'transform_batch',
    'chain', 'custom_stateful', 'simple_imputer', 'concatenate',
}


def tasks(config):
    from task_groups import GROUPS
    assigned = [path for paths in GROUPS.values() for path in paths]
    if len(assigned) != len(set(assigned)) or set(assigned) != set(config['examples']):
        raise ValueError('Official examples require complete, unique semantic task classification')
    groups = GROUPS
    names=json.loads((ROOT/'support/tasks.json').read_text(encoding='utf-8'))
    if set(names)!=set(groups):
        raise ValueError('Task names must exactly cover official example directories')
    result=[dict(id='unit-tests',en='Unit tests',zh='单测',paths=config['official_nodes'],url='testing')]
    for key in names:
        paths=groups[key]
        title=names[key]
        if not isinstance(title,dict) or set(title)!={'zh','en'} or any(not isinstance(v,str) or not v.strip() or len(v)>100 or any(c in v for c in '\n|[]<>') for v in title.values()):
            raise ValueError('Tasks require concise bilingual semantic names')
        result.append(dict(id='task-'+hashlib.sha256(key.encode()).hexdigest()[:12],en=title['en'],zh=title['zh'],paths=paths,directory=key,url=config['upstream']+('/blob/' if key in config['examples'] else '/tree/')+config['commit']+'/'+key))
    return result


def passed_nodes(run):
    if run.get('exit_code') not in (0,1) or run.get('collection_errors') or not run.get('collected'):return []
    return [n for n in run['collected'] if all(any(x['nodeid']==n and x['phase']==p and x['outcome']=='passed' and not x.get('xfail') for x in run['reports']) for p in ('setup','call','teardown'))]


def validate(results,config):
    if 'cuda_units' in results:
        cuda_evidence.validate_cuda(results['cuda_units'], config)
    if 'unit_retest' in results:
        unit_retest.validate(results['unit_retest'], config, results['cuda_units'])
    for run in results['runs']:
        if run['upstream_commit']!=config['commit'] or run['library_version']!=config['version']:raise ValueError('Stale runtime evidence')
        if run.get('measurement_sha256')!=measurement_hashes():raise ValueError('Stale measurement code')
        if run['runtime_payload_digest']!=payload_digest(config):raise ValueError('Runtime source mismatch')
        if run['device']!='cpu' or run['backend'] not in ['jittor','torch']:raise ValueError('Unknown runtime identity')
        if run['backend']=='jittor' and (run.get('fallback_delta')!=0 or run.get('core_commit')!=config['core_commit']):raise ValueError('Framework identity or fallback evidence missing')
        if run['selected']!=config['official_nodes']:raise ValueError('Official selection differs')
        if any(run['test_source_sha256'].get(n.split('::')[0])!=config['files'][n.split('::')[0]] for n in run['selected']):raise ValueError('Official test source differs')
        if len(run.get('raw_sha256',''))!=64:raise ValueError('Raw evidence hash missing')
    comp=results.get('comparison')
    if comp:
        if comp['status']!='passed' or comp['device']!='cpu' or comp['upstream_commit']!=config['commit'] or comp['level']!='L3':raise ValueError('Invalid comparison')
        if set(comp['input_sha256'])!={'candidate','oracle'} or comp['scalar_observations']<=0:raise ValueError('Incomplete comparison')
    for path, example in results.get('cpu_examples', {}).items():
        validate_cpu_example(path, example, config)


def example_source_digest(config, path):
    return (config['runtime_payload_sha256'].get(path.removeprefix('python/ray/'))
            or config.get('example_source_sha256', {}).get(path))


def validate_cpu_example(path, example, config):
    source = example_source_digest(config, path)
    if (path not in {TUNE_SMOKE, DATA_BASICS, DATA_PREPROCESSORS}
            or path not in config['examples'] or not source):
        raise ValueError('Unknown CPU example source')
    if set(example['runs']) != {'jittor', 'torch'}:
        raise ValueError('Missing independent CPU example runs')
    jobs = [run.get('job_id') for run in example['runs'].values()]
    if any(type(job) is not int or job <= 0 for job in jobs):
        raise ValueError('Expected a job ID for each CPU report')
    for backend, run in example['runs'].items():
        if (run['backend'], run['device'], run['level']) != (backend, 'cpu', 'L1'):
            raise ValueError('Invalid CPU example role')
        if run['upstream_commit'] != config['commit'] or run['source_sha256'] != source:
            raise ValueError('CPU example source differs from the lock')
        if backend == 'jittor' and (run['core_commit'] != config['core_commit']
                                    or run['fallback_delta'] != 0):
            raise ValueError('CPU example framework identity or fallback evidence differs')
        if not re.fullmatch(r'[0-9a-f]{64}', run['raw_sha256']):
            raise ValueError('Missing CPU example report digest')
        if 'error' in run or run.get('source_path', path) != path or run['ray_cpu'] != 4:
            raise ValueError('Invalid CPU example execution')
        if path == DATA_BASICS:
            rows = run['row_ids']
            # Worker logs can be interleaved. Each integer ID must occur exactly once.
            if (run['trials'] != 1 or not isinstance(rows, list)
                    or not all(type(row) is int for row in rows) or sorted(rows) != list(range(10))):
                raise ValueError('Incomplete Ray Data CPU row evidence')
        elif path == DATA_PREPROCESSORS:
            splits = run['split_ids']
            ids = [row for part in splits for row in part]
            if (sorted(run['checks_passed']) != sorted(PREPROCESS_CHECKS)
                    or run['split_row_count'] != 8 or run['excluded_section'] != 'trainer'
                    or len(splits) != 2 or not all(len(part) == 4 for part in splits)
                    or not all(type(row) is int for row in ids) or sorted(ids) != list(range(8))):
                raise ValueError('Incomplete CPU preprocessing evidence')
        elif (run['script_args'] != ['--smoke-test'] or run['trials'] != 10
                or run['reports_per_trial'] != [5] * 10
                or not math.isfinite(run['best_mean_loss'])):
            raise ValueError('Incomplete Tune CPU smoke evidence')


def state(task,device,results):
    if device == 'CUDA' and task['id'] == 'unit-tests' and 'cuda_units' in results:
        outcomes = results['cuda_units']['pinned']['outcomes'].values()
        return 'partial' if 'passed' in outcomes and 'failed' not in outcomes else 'blocked'
    if device!='CPU':return 'unverified'
    if task['id']=='unit-tests':
        candidates=[r for r in results['runs'] if r['backend']=='jittor' and r['kind']=='official-tests']
        if any(passed_nodes(r) for r in candidates):return 'partial'
        if candidates:return 'blocked'
    if task.get('directory') in results.get('cpu_examples', {}):
        return 'partial'
    return 'unverified'


def render(config,results,en):
    validate(results,config);items=tasks(config);suffix='.en' if en else '';states={'unverified':'Unverified' if en else '未验证','partial':'Partially verified' if en else '部分验证','blocked':'Blocked' if en else '阻塞'}
    support=[('# Function and device support' if en else '# 功能与芯片支持'),'','[中文](support.md) · [English](support.en.md)','',('Click a device status for tested configurations and results. Ordered by recommended implementation priority; complete the tasks above first.' if en else '点击芯片状态查看已测配置与结果。按建议实施优先级排序，优先完成上方任务。'),'',(f'[Testing](testing{suffix}.md) · [Validation](validation{suffix}.md) · [Official examples](upstream-guide{suffix}.md)' if en else '[测试验收](testing.md) · [验证记录](validation.md) · [官方示例](upstream-guide.md)'),'',('| Task | CPU | NVIDIA / CUDA | AMD / ROCm | Ascend |' if en else '| 任务 | CPU | NVIDIA / CUDA | AMD / ROCm | Ascend |'),'|---|---|---|---|---|']
    validation=[('# Validation records' if en else '# 验证记录'),'','[中文](validation.md) · [English](validation.en.md)','',('Ordered by recommended implementation priority; complete the tasks above first.' if en else '按建议实施优先级排序，优先完成上方任务。'),'',(f'[Support](support{suffix}.md) · [Acceptance criteria](testing{suffix}.md#acceptance-criteria)' if en else '[功能支持](support.md) · [验收标准](testing.md#acceptance-criteria)'),'']
    table = {}
    meta = results.get('l1_baseline')
    if meta:
        table = l1_baseline.load(meta, config, items[1:])
    retests = l1_retest.index_revisions(results, config, table)
    training = training_evidence.index(results, config, table)
    if meta:
        title = 'L1 example results' if en else 'L1 示例对照表'
        link = f'[{title}](l1-baseline{suffix}.md)'
        note = ('Cumulative totals include paired retests across revisions. The baseline is the original full run.'
                if en else '累计结果包含不同版本的配对复测。历史基线记录首次全量测试。')
        intro = [link + ' · ' + note, '', l1_retest.coverage_table(table, retests.values(), en), '',
                 l1_baseline.legend(meta, config, en), '']
        for revision, batch in retests.items():
            intro += [l1_retest.summary(batch, table, revision, en), '']
        support[4:4] = intro
        validation[4:4] = intro
    routes = example_routes.catalog(items, table)
    for task in items:
        cpu_example = results.get("cpu_examples", {}).get(task.get("directory"))
        title = task['en' if en else 'zh']
        url = f'testing{suffix}.md' if task['url'] == 'testing' else task['url']
        cells = table.get(task['id'], {})
        links = []
        validation += ['<a id="'+task['id']+'"></a>','',f'## {title}','',('| Device | Selected scope | Result | Evidence | Not covered |' if en else '| 芯片 | 选定范围 | 结果 | 证据 | 未覆盖 |'),'|---|---|---|---|---|']
        for d in ['CPU','CUDA','ROCm','Ascend']:
            status=state(task,d,results);scope='—';evidence='—';uncovered='Other configurations' if en else '其他配置'
            if d=='CPU' and task['id']=='unit-tests':
                runs=[r for r in results['runs'] if r['kind']=='official-tests'];scope=f"{len(config['official_nodes'])} selected official nodes" if en else f"{len(config['official_nodes'])} 个官方节点";evidence='; '.join(r['backend']+': '+str(len(passed_nodes(r)))+'/'+str(len(r['collected']))+(' passed' if en else ' 通过') for r in runs) or '—';uncovered='Remaining official tests and distributed workers' if en else '其余官方测试及分布式 worker'
            elif d == 'CPU' and cpu_example:
                runs = cpu_example['runs']
                digests = ' · '.join(f"{role} `{item['raw_sha256'][:12]}`"
                                     for role, item in runs.items())
                if task['directory'] == DATA_BASICS:
                    scope = '4 CPUs, 1 Tune trial over `ray.data.range(10)`' if en else '4 个 CPU 槽位，1 次 Tune 试验读取 `ray.data.range(10)`'
                    evidence = ('L1 · both environments read each row 0–9 exactly once' if en else 'L1 · 两套环境均完整读取 0–9 共 10 行，每行一次') + ' · ' + digests
                elif task['directory'] == DATA_PREPROCESSORS:
                    scope = ('Official split, scaling, imputation, custom transform and concatenation examples' if en else
                             '官方分片、缩放、缺失值填补、自定义变换和列拼接片段')
                    evidence = ('L1 · 9/9 checks in both environments' if en else 'L1 · 两套环境各通过 9/9 项检查') + ' · ' + digests
                    uncovered = 'XGBoost trainer section and other configurations' if en else 'XGBoost 训练段及其他配置'
                else:
                    scope = '`--smoke-test`, 10 trials, 5 reports each' if en else '`--smoke-test`，10 次试验，每次 5 条报告'
                    evidence = 'L1 · ' + ' · '.join(f"{name} best `mean_loss={item['best_mean_loss']:.8f}`" if en else
                                                    f"{name} 最优 `mean_loss={item['best_mean_loss']:.8f}`"
                                                    for name, item in runs.items()) + ' · ' + digests
                    uncovered = 'Model training and other configurations' if en else '模型训练及其他配置'
            elif d!='CPU':uncovered='Hardware execution pending' if en else '待目标硬件执行'
            if d == 'CUDA' and task['id'] == 'unit-tests' and 'cuda_units' in results:
                pinned = results['cuda_units']['pinned']
                single, dual = (len(config['cuda_tests'][k]) for k in ('single', 'dual'))
                scope = (f'{single} single-GPU and {dual} dual-GPU nodes' if en else
                         f'单卡 {single} 项、双卡 {dual} 项')
                evidence = ('Pinned Jittor · ' if en else '锁定版 Jittor · ') + cuda_evidence.counts(pinned, en)
                uncovered = 'Other configurations' if en else '其他配置'
            label = states[status]
            trial = l1_baseline.device_result(cells, d, meta['core_commit'], en) if cells else None
            if trial:
                trial_label, trial_scope, trial_evidence = trial
                if status == 'unverified':
                    label, scope, evidence = trial
                    uncovered = 'Pinned build and other configurations' if en else '锁定版及其他配置'
                else:
                    pin_label = 'Pinned ' if en else '锁定版'
                    label = f'{pin_label}{label}<br>{trial_label}'
                    scope += '<br>' + trial_scope
                    evidence += '<br>' + trial_evidence
            if task['id'] == 'unit-tests' and d in ('CPU', 'CUDA') and 'unit_retest' in results:
                data = results['unit_retest']
                groups = ('cpu',) if d == 'CPU' else ('single', 'dual')
                outcomes = [v for group in groups for v in data['runs'][group]['jittor']['outcomes'].values()]
                pin_label = 'Pinned ' if en else '锁定版'
                retest_label = 'retest' if en else '复测'
                label = f"{pin_label}{label}<br>{data['core_commit'][:8]} {retest_label} {outcomes.count('passed')}/{len(outcomes)}"
            reruns = [(revision, run) for revision, index in retests.items()
                      for run in index.get((task['id'], d.lower()), {}).values()]
            if reruns and trial:
                label = label.replace('L1 ', 'Baseline L1 ' if en else '基线 L1 ', 1)
            for revision, run in reruns:
                name, selection, result = l1_retest.details(run, revision, en)
                if revision == config['core_commit']:
                    name = ('Pinned ' if en else '锁定版 ') + name
                    if status == 'unverified':
                        uncovered = 'Other configurations' if en else '其他配置'
                label += '<br>' + name
                scope += '<br>' + selection
                evidence += '<br>' + result
            comparisons = training.get((task['id'], d.lower()), {})
            if comparisons:
                reference = comparisons.get("float32") or comparisons["float16"]
                revision = reference.get("core_commit", config["core_commit"])
                scope += f"<br>L2/L3 · `{revision[:8]}` · "
                scope += training_evidence.details(reference, en)[1]
                for row in comparisons.values():
                    name, _, summary = training_evidence.details(row, en)
                    label += '<br>' + name
                    evidence += '<br>' + summary
                caption = 'Three-step max abs. errors' if en else '三步最大绝对差'
                evidence += f'<br>[{caption}](testing{suffix}.md#training-comparisons)'
                uncovered = 'Other configurations' if en else '其他配置'
            links.append(f"[{label}](validation{suffix}.md#{task['id']})")
            validation.append(f'| {d} | {scope} | {label} | {evidence} | {uncovered} |')
        usage = ''
        if task['id'] in routes:
            route = routes[task['id']]
            target = example_routes.doc(route, en)
            caption = 'Run' if en else '运行'
            usage = f' · [{caption}]({target})'
            validation += ['', f'[{caption}]({target}) · `{route[4]}`', '']
        support.append(f'| [{title}]({url}){usage} | ' + ' | '.join(links) + ' |')
        if task['id']=='unit-tests':
            validation += ['',('Selected CPU nodes: ' if en else 'CPU 选定节点：')+', '.join('`'+p+'`' for p in task['paths']),'']
            if 'unit_retest' in results:
                validation += unit_retest.details(results['unit_retest'], en)
            if 'cuda_units' in results:
                validation += cuda_evidence.details(results['cuda_units'], en)
        else:
            validation += ['', '['+('Official example' if en else '官方示例')+']('+url+')', '']
        if task['id']=='unit-tests' and results.get('limitations'):
            for item in results['limitations']:
                validation += ['- `'+item['node']+'`: ['+item['en' if en else 'zh']+']('+item['url']+')']
            validation += ['']
    if results.get('comparison'):
        c=results['comparison']
        validation += ['<a id="offline-training"></a>', '', ('## Local training comparison' if en else '## 本地训练对拍'), '',
                       '[examples/offline_training.py](../examples/offline_training.py)', '',
                       ('| Device | Selected configuration | Result | Evidence | Not covered |' if en else '| 芯片 | 选定配置 | 结果 | 证据 | 未覆盖 |'), '|---|---|---|---|---|',
                       f"| CPU | float32, batch={c['batch']}, width={c['width']}, 3 steps | "+('Partially verified' if en else '部分验证')+f" | L3; max abs error={c['max_abs_error']:.3g}; atol={c['atol']}, rtol={c['rtol']} | "+('Distributed execution and other sizes/dtypes' if en else '分布式执行及其他规模/精度')+' |', '']
        if 'unit_retest' in results:
            retest = results['unit_retest']
            comp = retest['comparison']
            heading = 'CPU retest' if en else 'CPU 复测'
            validation += [f"{heading} · `{retest['core_commit'][:8]}` · Slurm {retest['job']} · "
                           f"L3 · n={comp['scalar_observations']} · max abs error={comp['max_abs_error']:.3g} · "
                           f"atol={comp['atol']}, rtol={comp['rtol']}", '']
    validation+=['<a id="execution-results"></a>','',('## Execution evidence' if en else '## 执行证据'),'']
    for r in results['runs']:
        validation += [f"- {r['backend']} CPU: {len(passed_nodes(r))}/{len(r['collected'])} "+('official nodes passed' if en else '官方节点通过')+f"; upstream {config['version']}; framework {r['torch_version']}; {r['hardware']}; SHA256 `{r['raw_sha256']}`."]
        for report in r['reports']:
            if report['outcome']=='failed' and report['nodeid'] not in {item['node'] for item in results.get('limitations',[])}:
                validation += ['  - `'+report['nodeid']+'`: '+report.get('error','Failed')]
    return '\n'.join(support)+'\n','\n'.join(validation)+'\n'


def readme_with_coverage(text, table, results, config, en):
    start, end = "<!-- l1-coverage:start -->", "<!-- l1-coverage:end -->"
    if text.count(start) != 1 or text.count(end) != 1 or text.index(start) >= text.index(end):
        raise ValueError("Expected one L1 coverage section in the README")
    revisions = l1_retest.index_revisions(results, config, table).values()
    block = l1_retest.coverage_table(table, revisions, en)
    return text.split(start)[0] + start + "\n\n" + block + "\n\n" + end + text.split(end)[1]


def render_l1_page(config, results, table, examples, en):
    revisions = l1_retest.index_revisions(results, config, table).values()
    completed, _ = l1_retest.paired_passes(table, revisions)
    coverage = l1_retest.coverage_table(table, revisions, en)
    return l1_baseline.render(results['l1_baseline'], table, examples, en, coverage, completed)


def main():
    p=argparse.ArgumentParser();p.add_argument('--update',action='store_true');a=p.parse_args();config=verify_sources();results=json.loads((ROOT/'support/results.json').read_text(encoding='utf-8'))
    for en in [False,True]:
        pages = dict(zip(['support','validation'],render(config,results,en)))
        if 'l1_baseline' in results:
            examples = tasks(config)[1:]
            meta = results['l1_baseline']
            table = l1_baseline.load(meta, config, examples)
            pages['l1-baseline'] = render_l1_page(config, results, table, examples, en)
            if not en:
                module = ROOT / 'jittor_ray/_examples.py'
                code = example_routes.generate(example_routes.catalog(examples, table), table)
                if a.update:
                    module.write_bytes(code.encode('utf8'))
                elif not module.exists() or module.read_text(encoding='utf8') != code:
                    raise ValueError('Stale jittor-ray find catalog')
            readme = ROOT / ('README.en.md' if en else 'README.md')
            original = readme.read_text(encoding='utf-8')
            updated = readme_with_coverage(original, table, results, config, en)
            if updated != original:
                if not a.update:
                    raise ValueError('Stale L1 coverage in ' + readme.name)
                readme.write_bytes(updated.encode('utf-8'))
        for kind,text in pages.items():
            path=ROOT/('docs/'+kind+('.en' if en else '')+'.md')
            if a.update:path.write_bytes(text.encode('utf-8'))
            elif not path.exists() or path.read_text(encoding='utf-8')!=text:raise ValueError('Generated document is stale: '+str(path))
    print('Official source hashes, evidence and bilingual pages verified')


if __name__=='__main__':main()
