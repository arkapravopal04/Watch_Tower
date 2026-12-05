"""Command-line entry points: `python -m pclo <command> --help`.

Training, selection, merging, registration, locked scoring, the gates and the
report are pcl's own commands; this package only adds the code skill's data,
the probe, the work queue, the freeze that ties them together and a summary.
"""

import argparse
import gc
import json
import time
from pathlib import Path

import yaml

from pcl.io import file_hash, read_json, write_json

from . import plan
from .bank import DATA_MARKER

SELECTION_RULE = ('Dev-only (pcl.study.select_checkpoint), as in the main study: Stage B maximizes B (code output) '
                  'dev200 subject to A >= -2 pp vs M_A and general >= -2 pp vs M0; ties to the earliest update. '
                  'Primary candidate fixed in notebooks_3/configs/code.yaml before any test access.')


def _found(args):
    return plan.discover(args.search, exclude=args.exclude)


def _data_root(found):
    return plan.one(found, 'data', 'code data root (NB10 output) built from configs/code.yaml')


def build_data(args):
    from .bank import build_data as run
    return run(args.main_data, args.out, tokenizer_path=args.tokenizer, config=plan.config(),
               audit_sample=args.audit_sample)


def _stage_a(found, seed):
    """The one finished Stage-A output for this seed (two different ones would make M_A ambiguous)."""
    from pcl.kaggle import stage_a_for
    patches = {file_hash(s['dir'] / 'merged_a' / 'patch_manifest.json') for s in found['main']['stages']
               if s['stage'] == 'a' and s['seed'] == seed and s['status'] == 'complete'}
    if len(patches) > 1:
        raise ValueError(f'seed {seed} has {len(patches)} different finished Stage-A outputs attached; attach one')
    return stage_a_for(found['main'], seed)


def probe(args):
    from .probe import probe_seed
    found = _found(args)
    return {seed: probe_seed(seed=seed, model_config=args.model_config, stage_a=_stage_a(found, seed),
                             data_root=_data_root(found), main_data=plan.main_data(found), train_config=args.train_config,
                             settings=args.settings, out=Path(args.out) / f'seed{seed}',
                             batch_items=plan.config()['probe']['batch_check_items'])
            for seed in args.seeds}


def probe_report(args):
    from .probe import report
    found = _found(args)
    missing = plan.probe_tasks(found)
    if missing:
        raise RuntimeError(f'seeds {missing} have no probe for this data root yet')
    nb7 = {}
    search_roots = [Path(r) for r in args.search if Path(r).exists()]
    for directory in plan._dirs(search_roots, 'spectrum.json', args.exclude):
        data = read_json(directory / 'spectrum.json')
        if 'seed' in data and 'summary' in data:
            nb7[data['seed']] = data['summary']['median_in_q']
    return report(found['probes'], args.out, rule=plan.config()['probe'],
                  data_marker=file_hash(_data_root(found) / DATA_MARKER), nb7_medians=nb7)


def queue(args):
    """Train 'seed:method' items in order with pcl's Stage B, until the session deadline.

    The queue searches only the notebook's inputs, which do not change during a session, so it discovers once.
    """
    from pcl.pipeline import stage_b
    found = _found(args)
    data_root = _data_root(found)
    results = []
    for item in args.items:
        seed, method = item.split(':')
        seed = int(seed)
        if plan.done(found, seed, method):
            results.append({'item': item, 'status': 'complete', 'from_earlier_output': True})
            continue
        out = Path(args.out) / f'seed{seed}' / method
        out.mkdir(parents=True, exist_ok=True)
        write_json(out / plan.STAGE_MARKER, {'data_marker': file_hash(data_root / DATA_MARKER), 'seed': seed,
                                              'method': method})
        earlier = plan.previous(found, seed, method)
        print(f'{item}: earlier outputs {[str(p) for p in earlier]}', flush=True)
        # An absolute deadline: time spent on discovery and model loading counts against the session.
        result = stage_b(model_config=args.model_config, settings=args.settings, train_config=args.train_config,
                         data_root=data_root, stage_a_dir=_stage_a(found, seed), seed=seed, methods=[method],
                         out=out, previous=earlier, session_seconds=max(1.0, args.deadline - time.time()))
        status = result['methods'].get(method, {}).get('status', 'incomplete')
        entry = {'item': item, 'status': status}
        results.append(entry)
        gc.collect()
        if status != 'complete':
            break  # the session clock is spent; the next session resumes this item
        settings = plan.config()
        if seed == settings['seeds'][0] and method == 'sequential':
            check = plan.learnability_of(out, seed, settings)
            entry['learnable'] = check['learnable']
            if not check['learnable']:
                print(f'preregistered learnability stop: {check}', flush=True)
                break
    return results


def freeze(args):
    """Seal the locked tests and register two studies: every model (main) and the gate's three (gate)."""
    from pcl import kaggle
    from pcl.cli import invoke
    from .bank import seal
    settings = plan.config()
    found = _found(args)
    left = plan.pending(found, settings)
    if left:
        raise RuntimeError(f'Stage B is unfinished for {left}; attach every NB11 output')
    data_root = _data_root(found)
    out = Path(args.out)
    if not (out / 'tests' / 'gate' / 'pclo_test_root.json').exists():
        sealed = seal(data_root, out / 'tests', tokenizer_path=args.tokenizer, main_data=plan.main_data(found))
        if not sealed['audit_passed']:
            raise RuntimeError(f"the locked tests failed their audit: {sealed['main']['problems'] + sealed['gate']['problems']}")
    for seed in settings['seeds']:
        _stage_a(found, seed)  # exactly one finished Stage-A output per seed
    stages = [s for s in found['main']['stages']
              if s['stage'] == 'a' and s['status'] == 'complete' and s['seed'] in settings['seeds']]
    pilot = kaggle.one(found['main'], 'pilot', 'NB2 output (pilot)')
    primary = settings['primary']
    results = {}
    for role in ('main', 'gate'):
        directory = out / role
        if (directory / 'registry' / 'study.json').exists():
            continue
        spec_path = directory / 'study_spec.yaml'
        spec = kaggle.study_spec({'pilot': [pilot], 'tests': [out / 'tests' / role], 'stages': stages + found['code_stages']},
                                 spec_path, primary=primary, selection_rule=SELECTION_RULE)
        if role == 'gate':  # decided on the larger A test, for its three models only
            keep = {'M0', f"MA_s{primary.rsplit('_s', 1)[1]}", primary}
            spec['artifacts'] = {k: v for k, v in spec['artifacts'].items() if k in keep}
        spec['notes'] = f'Orthogonal round (skill B = Python program output), {role} registry; notebooks_3/configs/code.yaml.'
        spec_path.write_text(yaml.safe_dump(spec, sort_keys=False), encoding='utf-8')
        results[role] = invoke(['register', '--spec', spec_path, '--registry', directory / 'registry'])
        write_json(directory / plan.FREEZE_MARKER, {'data_marker': file_hash(data_root / DATA_MARKER), 'role': role})
    return results


def summary(args):
    from .summary import summarize
    settings = plan.config()
    found = _found(args)
    return summarize(main_registry=args.main_registry, gate_registry=args.gate_registry,
                     code_stages=found['code_stages'], probe_dirs=found['probes'], out=args.out, settings=settings)


def parser():
    root = argparse.ArgumentParser(description='Orthogonal round: the code-output skill')
    commands = root.add_subparsers(dest='command', required=True)
    train_default = str(Path(__file__).resolve().parents[2] / 'configs' / 'train.yaml')

    def search(p):
        p.add_argument('--search', nargs='+', default=['/kaggle/input'], help='where to discover outputs')
        p.add_argument('--exclude', help='the code dataset (never searched)')

    p = commands.add_parser('build-data', help='copy A/general from NB2, generate and audit the code bank')
    p.add_argument('--main-data', required=True, help='the main study data root (NB2 output)')
    p.add_argument('--tokenizer', required=True, help='the pinned model directory')
    p.add_argument('--out', required=True)
    p.add_argument('--audit-sample', type=int, default=100)
    p.set_defaults(func=build_data)
    p = commands.add_parser('probe', help='M_A on code dev200, the batch-1 check and the gradient overlap')
    search(p)
    p.add_argument('--seeds', type=int, nargs='+', required=True)
    p.add_argument('--model-config', required=True, help='M0 model config')
    p.add_argument('--settings', required=True, help="the round's study.yaml (plan.round_settings)")
    p.add_argument('--train-config', default=train_default)
    p.add_argument('--out', required=True)
    p.set_defaults(func=probe)
    p = commands.add_parser('probe-report', help='combine the seeds and apply the probe rule')
    search(p)
    p.add_argument('--out', required=True)
    p.set_defaults(func=probe_report)
    p = commands.add_parser('queue', help="train 'seed:method' items with pcl's Stage B until the deadline")
    search(p)
    p.add_argument('--items', nargs='+', required=True)
    p.add_argument('--model-config', required=True, help='M0 model config')
    p.add_argument('--settings', required=True)
    p.add_argument('--train-config', default=train_default)
    p.add_argument('--deadline', type=float, required=True, help='session end, in seconds since the epoch')
    p.add_argument('--out', required=True)
    p.set_defaults(func=queue)
    p = commands.add_parser('freeze', help='seal the fresh tests and register the main and gate studies')
    search(p)
    p.add_argument('--tokenizer', required=True, help='the pinned model directory')
    p.add_argument('--out', required=True)
    p.set_defaults(func=freeze)
    p = commands.add_parser('summary', help="the round's summary next to pcl's report")
    search(p)
    p.add_argument('--main-registry', required=True)
    p.add_argument('--gate-registry', required=True)
    p.add_argument('--out', required=True, help="the directory holding pcl's report.json")
    p.set_defaults(func=summary)
    return root


def invoke(argv):
    args = parser().parse_args([str(a) for a in argv])
    try:
        return args.func(args)
    finally:
        gc.collect()
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except ImportError:
            pass


def main(argv=None):
    args = parser().parse_args(argv)
    print(json.dumps(args.func(args), indent=2, allow_nan=False, default=str))
