"""Discovery and work planning for the orthogonal-round notebooks (NB10-NB13).

The main study's outputs are found with pcl's own discovery. This round's
outputs are tied to one data root, and that root to the exact settings in
configs/code.yaml: a data root built from other settings, and every probe,
decision and Stage-B output made from it, is ignored. Stage-B outputs carry a
`pclo_stage.json` marker naming their data root, so the main study's NB4
outputs (the aerospace skill B) are never counted here.
"""

import os
from pathlib import Path

import yaml

from pcl import kaggle
from pcl.io import file_hash, read_json

from .bank import DATA_MARKER, TEST_MARKER

HERE = Path(__file__).resolve().parents[1]
STAGE_MARKER = 'pclo_stage.json'
PROBE_MARKER = 'probe_summary.json'
DECISION = 'probe_decision.json'
FREEZE_MARKER = 'pclo_freeze.json'


def config() -> dict:
    path = os.environ.get('PCLO_CONFIG') or HERE / 'configs' / 'code.yaml'
    return yaml.safe_load(Path(path).read_text(encoding='utf-8'))


def _dirs(roots, marker, exclude=None):
    exclude = Path(exclude) if exclude else None
    return sorted({p.parent for root in roots for p in Path(root).rglob(marker)
                   if not (exclude and p.is_relative_to(exclude))})


def discover(roots, *, exclude=None, settings=None) -> dict:
    settings = settings or config()
    roots = [Path(r) for r in roots if Path(r).exists()]
    main = {'models': [], 'data': [], 'tests': [], 'pilot': [], 'smoke': [], 'registries': [], 'stages': []}
    for root in roots:
        for key, value in kaggle.discover(root, exclude=exclude).items():
            main[key] += value
    all_data = _dirs(roots, DATA_MARKER, exclude)
    data = [d for d in all_data if read_json(d / DATA_MARKER)['config'] == settings]
    digests = {file_hash(d / DATA_MARKER) for d in data}
    found = {'main': main, 'data': data, 'other_data': [d for d in all_data if d not in data],
             'tests': [], 'gate_tests': [], 'probes': [], 'decisions': [], 'code_stages': [],
             'registries': {'main': [], 'gate': []}}
    for directory in _dirs(roots, TEST_MARKER, exclude):
        marker = read_json(directory / TEST_MARKER)
        if marker['data_marker'] in digests:
            found['gate_tests' if marker.get('role') == 'gate' else 'tests'].append(directory)
    for directory in _dirs(roots, PROBE_MARKER, exclude):
        if read_json(directory / PROBE_MARKER)['data_marker'] in digests:
            found['probes'].append(directory)
    for directory in _dirs(roots, DECISION, exclude):
        decision = read_json(directory / DECISION)
        if decision.get('data_marker') in digests:
            found['decisions'].append(decision)
    for stage in main['stages']:
        marker = stage['dir'] / STAGE_MARKER
        if stage.get('stage') == 'b' and marker.is_file() and read_json(marker)['data_marker'] in digests:
            found['code_stages'].append(stage)
    for directory in _dirs(roots, FREEZE_MARKER, exclude):
        marker = read_json(directory / FREEZE_MARKER)
        if marker['data_marker'] in digests and (directory / 'registry').is_dir():
            found['registries'][marker.get('role', 'main')].append(directory / 'registry')
    return found


def one(found, key, what):
    items = found[key]
    if len(items) != 1:
        hint = (f"; other data roots were built from different settings: {[str(d) for d in found['other_data']]}"
                if key == 'data' and found.get('other_data') else '')
        raise FileNotFoundError(f'expected exactly one {what} among the notebook inputs, found '
                                f'{[str(i) for i in items]}{hint}')
    return items[0]


def main_data(found) -> Path:
    """The main study's NB2 data root (not this round's, which has its own marker)."""
    return kaggle.one(found['main'], 'data', 'NB2 output (data)')


def round_settings(settings, out) -> Path:
    """The pilot's study.yaml, with this round's preregistered evaluation batch size if one is set."""
    batch = config().get('eval_batch_size')
    data = yaml.safe_load(Path(settings).read_text(encoding='utf-8'))
    if batch:
        data['eval_batch_size'] = int(batch)
        data.setdefault('amendments', []).append(f'orthogonal round: eval_batch_size {batch} (configs/code.yaml)')
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(yaml.safe_dump(data, sort_keys=False), encoding='utf-8')
    return out


def done(found, seed, method) -> bool:
    return any(s['seed'] == seed and s['methods'].get(method, {}).get('status') == 'complete'
               for s in found['code_stages'])


def previous(found, seed, method) -> list[Path]:
    """Every earlier output of this (seed, method): for resuming training or adopting a finished patch."""
    return [s['dir'] for s in found['code_stages'] if s['seed'] == seed and method in s['methods']]


def pending(found, settings=None) -> list[str]:
    """'seed:method' items still to train, seed by seed, in the configured order."""
    settings = settings or config()
    one(found, 'data', 'code data root built from configs/code.yaml')
    return [f'{seed}:{method}' for seed in settings['seeds'] for method in settings['methods']
            if not done(found, seed, method)]


def split(items: list[str]) -> list[list[str]]:
    """Alternate the items over two GPUs (every item costs about the same), dropping an empty queue."""
    return [queue for queue in (items[0::2], items[1::2]) if queue]


def stage_a_seeds(found) -> list[int]:
    return sorted({s['seed'] for s in found['main']['stages'] if s.get('stage') == 'a' and s.get('status') == 'complete'})


def probe_tasks(found, settings=None) -> list[int]:
    settings = settings or config()
    probed = {read_json(p / PROBE_MARKER)['seed'] for p in found['probes']}
    return [seed for seed in settings['seeds'] if seed not in probed]


def decision(found) -> dict | None:
    """The probe decision for this data root (the latest one written, if a probe was rerun)."""
    return max(found['decisions'], key=lambda d: d.get('written', 0), default=None)


def learnability_of(stage_dir, seed: int, settings=None) -> dict:
    """Evaluate the preregistered learnability rule on one finished sequential stage directory."""
    settings = settings or config()
    rule = settings['learnability']
    run = read_json(Path(stage_dir) / 'sequential' / 'merged' / 'run_manifest.json')
    scores = {e['update']: e['sets']['B']['accuracy'] for e in run['evaluations']}
    gain = 100 * (max(v for u, v in scores.items() if u > 0) - scores[0])
    return {'seed': seed, 'best_dev_gain_pp': gain, 'min_gain_pp': rule['min_dev_gain_pp'],
            'learnable': gain >= rule['min_dev_gain_pp'], 'scores': scores}


def learnability(found, settings=None) -> dict | None:
    """The preregistered stop: once the first seed's sequential run is selected, is the skill learnable at all?"""
    settings = settings or config()
    seed = settings['seeds'][0]
    stage = next((s for s in found['code_stages'] if s['seed'] == seed
                  and s['methods'].get('sequential', {}).get('status') == 'complete'), None)
    if stage is None:
        return None
    return learnability_of(stage['dir'], seed, settings)


def progress(registry) -> tuple[int, int]:
    """(finished, recorded) locked evaluations of a registry copy."""
    records = [read_json(p) for p in (Path(registry) / 'locked').glob('*.json')]
    return sum(r['status'] == 'completed' for r in records), len(records)


def latest_registry(registries) -> Path:
    """The copy with the most finished locked scores, then the most reserved ones (never a less advanced copy)."""
    if not registries:
        raise FileNotFoundError('attach the NB12 output (and every earlier NB13 output)')
    return max(registries, key=progress)


def working_registry(found, role, out) -> Path:
    """A writable copy (with its freeze marker) of the most advanced registry of this role."""
    import shutil
    target = Path(out) / role / 'registry'
    if not target.exists():
        source = latest_registry(found['registries'][role])
        shutil.copytree(source, target)
        shutil.copyfile(source.parent / FREEZE_MARKER, target.parent / FREEZE_MARKER)
    return target
