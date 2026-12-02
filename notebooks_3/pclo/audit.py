"""Independent check of every code item: run the program text and compare what it prints.

The generator computes answers on Python values and is never imported here. Each program is taken from the
prompt the model sees and run in a separate interpreter under two fixed string-hash seeds, so an answer that
depends on set or dict ordering is caught. The training response must pass pcl's own grader.
"""

import json
import os
import re
import subprocess
import sys
from collections import Counter, defaultdict
from pathlib import Path

from pcl.data.grader import grade_answer
from pcl.data.splits import stratified_subset

SOURCE = re.compile(r'```python\n(.*?)```', re.S)
HASH_SEEDS = ('0', '1')
RUNNER = r'''
import contextlib, io, json, os, sys
results = []
for source in json.load(sys.stdin):
    buffer = io.StringIO()
    raised = None
    try:
        with contextlib.redirect_stdout(buffer):
            exec(compile(source, '<program>', 'exec'), {})
    except Exception as error:
        raised = type(error).__name__
    results.append({'stdout': buffer.getvalue(), 'raised': raised})
json.dump({'hash_seed': os.environ.get('PYTHONHASHSEED'), 'results': results}, sys.stdout)
'''


def program(record) -> str:
    match = SOURCE.search(record['prompt'])
    if not match:
        raise ValueError(f"{record['id']}: no python block in the prompt")
    return match.group(1)


def run_programs(sources: list[str], *, hash_seed: str, timeout: float = 600) -> list[dict]:
    # `-I` would ignore PYTHONHASHSEED; `-s -P` skip site packages and the script directory without that.
    env = {key: value for key, value in os.environ.items() if not key.startswith('PYTHON')}
    env['PYTHONHASHSEED'] = hash_seed
    completed = subprocess.run([sys.executable, '-s', '-P', '-c', RUNNER], input=json.dumps(sources), env=env,
                               capture_output=True, text=True, timeout=timeout, check=True)
    output = json.loads(completed.stdout)
    if output['hash_seed'] != hash_seed:
        raise RuntimeError(f'the runner did not get hash seed {hash_seed}')
    return output['results']


def check(records: list[dict]) -> list[str]:
    sources = [program(record) for record in records]
    first_run, second_run = (run_programs(sources, hash_seed=seed) for seed in HASH_SEEDS)
    problems = []
    for record, first, second in zip(records, first_run, second_run):
        expected = record['reference']['output']
        if first != second:
            problems.append(f"{record['id']}: output depends on the hash seed: {first} vs {second}")
        elif first['raised']:
            if first['stdout']:
                problems.append(f"{record['id']}: printed {first['stdout']!r} before raising {first['raised']}")
            elif expected != first['raised']:
                problems.append(f"{record['id']}: reference {expected!r}, the program raised {first['raised']}")
        elif first['stdout'] != f'{expected}\n':
            problems.append(f"{record['id']}: reference {expected!r}, the program printed {first['stdout']!r}")
        if not grade_answer(record['response'], record['reference']).correct:
            problems.append(f"{record['id']}: the training response does not pass its own grader")
    return problems


def audit(records: list[dict], *, sample: int = 100) -> tuple[dict, str]:
    problems = check(records) if records else []
    prompts = defaultdict(set)
    for record in records:
        prompts[record['prompt']].add(record['split'])
    problems += [f'identical prompt in splits {sorted(s)}' for s in prompts.values() if len(s) > 1]
    lengths = [r['token_length'] for r in records if r.get('token_length')]
    summary = {'records': len(records), 'problems': problems, 'passed': not problems,
               'by_skill_split': {f'{k[0]}/{k[1]}': v for k, v in Counter((r['skill'], r['split']) for r in records).items()},
               'by_family': dict(Counter(r['family'] for r in records)),
               'groups': len({r['group'] for r in records}),
               'token_length': {'max': max(lengths), 'mean': sum(lengths) / len(lengths)} if lengths else None,
               'method': 'each program run from the prompt text in a separate interpreter, under two hash seeds'}
    lines = ['# Review sheet: code-output items', '',
             'Every item below already matched the output of actually running its program. Skim for '
             'whether the question is fair and the trace is readable.', '']
    pool = [r for r in records if r['split'] in ('train', 'dev')]
    for i, record in enumerate(stratified_subset(pool, min(sample, len(pool)), seed=0), 1):
        lines += [f"### {i}. {record['family']} — `{record['id']}`", '', record['prompt'], '',
                  '```', record['response'], '```', '', '- [ ] looks right', '']
    return summary, '\n'.join(lines)


def audit_directories(directories, out, *, sample=100) -> dict:
    from pcl.io import read_jsonl, write_json
    records = [record for directory in directories for path in sorted(Path(directory).glob('*.jsonl'))
               if path.stem not in ('dev200', 'memory') for record in read_jsonl(path)]
    if len({r['id'] for r in records}) != len(records):
        raise ValueError('duplicate record IDs across the audited banks')
    summary, sheet = audit(records, sample=sample)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    write_json(out / 'audit.json', summary)
    (out / 'review_sheet.md').write_text(sheet, encoding='utf-8')
    return summary
