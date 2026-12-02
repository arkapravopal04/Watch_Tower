"""The orthogonal round in miniature, on CPU, on top of a miniature main study.

A tiny random Qwen3 stands in for the 4B model, so scores mean nothing; the point is that every step runs
end to end against the artifacts the notebooks produce: the data (A/general byte-identical, a tampered copy
refused, a root built from other settings set aside), the probe and its rule, a session too short to train,
every Stage-B method through pcl's own pipeline, the learnability rule, the fresh sealed tests (main and
gate), both registries, locked scoring, the gate, pcl's report and the round summary.
"""

import importlib.util
import shutil
import time
from pathlib import Path

import pytest
import yaml

pytest.importorskip('transformers')

from pcl import kaggle  # noqa: E402
from pcl.cli import invoke  # noqa: E402
from pcl.io import file_hash, read_json, read_jsonl  # noqa: E402
from pcl.pipeline import stage_a  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
_spec = importlib.util.spec_from_file_location('main_e2e', REPO / 'tests' / 'test_end_to_end.py')
_main_e2e = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_main_e2e)
tiny_snapshot = _main_e2e.tiny_snapshot


@pytest.mark.slow
def test_orthogonal_round_in_miniature(tmp_path, monkeypatch):
    from pclo import plan
    from pclo.cli import invoke as pclo

    # A miniature main study: data (NB2), pilot (NB2) and Stage A for seed 0 (NB3).
    model = tiny_snapshot(tmp_path)
    config = yaml.safe_load((REPO / 'configs/model.yaml').read_text())
    config.update(path=str(model), snapshot_manifest=str(model / 'snapshot_manifest.json'), precision='fp32',
                  device='cpu', backend='eager', max_context=600, max_new_tokens=4)
    m0 = tmp_path / 'm0.yaml'
    m0.write_text(yaml.safe_dump(config))
    train = yaml.safe_load((REPO / 'configs/train.yaml').read_text())
    train.update(fp16=False, epochs=1, accumulation=4, learning_rate=0.01, token_budget=6250)
    train_config = tmp_path / 'train.yaml'
    train_config.write_text(yaml.safe_dump(train))
    data_config = tmp_path / 'data.yaml'
    data_config.write_text(yaml.safe_dump({'seed': 0, 'skills': {
        'A': {'train': 24, 'dev': 12, 'memory': 12, 'dev_subset': 6, 'test': 6, 'test_hard': 4},
        'B': {'train': 24, 'dev': 12, 'memory': 12, 'dev_subset': 6, 'test': 6, 'test_hard': 4},
        'general': {'train': 0, 'dev': 9, 'memory': 0, 'dev_subset': 6, 'test': 6, 'test_hard': 0}}}))
    inputs, working = tmp_path / 'input', tmp_path / 'working'
    main_data = inputs / 'nb2' / 'data'
    assert kaggle.make_banks(main_data, tokenizer=model, data_config=data_config, audit_sample=5)['audit_passed']
    invoke(['pilot', '--model-config', m0, '--data-root', main_data, '--out', inputs / 'nb2' / 'pilot', '--train-config',
            train_config, '--probes', 3, '--train-updates', 2, '--eval-items', 6, '--batch-sizes', 1, 2,
            '--merge-items', 6, '--capture-tokens', 256])
    settings = kaggle.study_settings(inputs / 'nb2' / 'pilot', tmp_path / 'study.yaml')
    assert stage_a(model_config=m0, settings=settings, train_config=train_config, data_root=main_data, seed=0,
                   out=inputs / 'nb3' / 'stage_a' / 'seed0')['status'] == 'complete'
    invoke(['smoke', '--out', inputs / 'nb0' / 'smoke'])

    # This round's settings, shrunk to the miniature (configs/code.yaml has the real ones).
    code = yaml.safe_load((REPO / 'notebooks_3/configs/code.yaml').read_text())
    code.update(sizes={'train': 24, 'dev': 12, 'memory': 12, 'dev_subset': 6, 'test': 6, 'test_hard': 4},
                fresh_tests={'A': {'test': 6, 'test_hard': 4}, 'general': {'test': 6, 'test_hard': 0}},
                gate_tests={'A': 8}, seeds=[0])
    code['probe']['batch_check_items'] = 4
    code['learnability']['min_dev_gain_pp'] = -100.0  # the tiny random model learns nothing; tested separately below
    path = tmp_path / 'code.yaml'
    path.write_text(yaml.safe_dump(code))
    monkeypatch.setenv('PCLO_CONFIG', str(path))
    settings = plan.round_settings(settings, tmp_path / 'study_code.yaml')

    # NB10: the data root. A and general are the main study's files, byte for byte; B is the code bank.
    data = working / 'nb10' / 'code_data'
    built = pclo(['build-data', '--main-data', main_data, '--tokenizer', model, '--out', data, '--audit-sample', 5])
    assert built['audit_passed'], built['problems']
    for skill in ('A', 'general'):
        for name in ('train', 'dev', 'dev200', 'memory'):
            if (main_data / skill / f'{name}.jsonl').exists():
                assert file_hash(data / skill / f'{name}.jsonl') == file_hash(main_data / skill / f'{name}.jsonl')
    assert {r['family'] for r in read_jsonl(data / 'B' / 'train.jsonl')} == {
        'loop', 'string', 'list', 'dict_set', 'recursion', 'exception'}
    tampered = tmp_path / 'tampered'
    shutil.copytree(main_data, tampered)
    (tampered / 'A' / 'memory.jsonl').write_text((tampered / 'A' / 'memory.jsonl').read_text() + '\n')
    with pytest.raises(ValueError, match='differs from its manifest'):
        pclo(['build-data', '--main-data', tampered, '--tokenizer', model, '--out', tmp_path / 'bad'])
    # Outputs built from other settings are never used: a root made with an edited config is set aside.
    edited = {**code, 'seed': 7}
    assert plan.discover([inputs, working], settings=edited)['data'] == []
    assert plan.discover([inputs, working], settings=edited)['other_data'] == [data]

    # NB10: the probe at M_A, then the rule. Gradients are taken on exactly a first update (4 examples).
    search = ['--search', inputs, working]
    found = plan.discover([inputs, working])
    assert plan.probe_tasks(found) == [0] and plan.one(found, 'data', 'code data') == data
    pclo(['probe', *search, '--seeds', 0, '--model-config', m0, '--settings', settings,
          '--train-config', train_config, '--out', working / 'nb10' / 'probe'])
    probe = read_json(working / 'nb10' / 'probe' / 'seed0' / 'probe.json')
    for label in ('code', 'aerospace_b', 'a_memory'):
        assert 0 <= probe['overlap'][label]['median_in_q'] <= 1 and probe['overlap'][label]['examples'] == 4
    assert all(i.startswith('B-train-') for i in probe['overlap']['code']['example_ids'])
    decision = pclo(['probe-report', *search, '--out', working / 'nb10'])
    assert not decision['per_seed'][0]['batch_informative']  # nothing correct: the check cannot block
    found = plan.discover([inputs, working])
    assert plan.probe_tasks(found) == [] and plan.decision(found)['go']

    # NB11: a session too short to train stops the queue ...
    items = plan.pending(plan.discover([inputs, working]))
    assert items == [f'0:{m}' for m in code['methods']] and items[0] == '0:sequential'
    common = ['--model-config', m0, '--settings', settings, '--train-config', train_config]
    short = pclo(['queue', *search, '--items', *items, *common, '--deadline', time.time() + 60,
                  '--out', working / 'nb11_short'])
    assert short == [{'item': items[0], 'status': 'incomplete'}]
    # ... and the next sessions train every method from M_A, each dev-selected and merged into a verified patch.
    for gpu, queue in enumerate(plan.split(items)):
        results = pclo(['queue', *search, '--items', *queue, *common, '--deadline', time.time() + 10 ** 6,
                        '--out', working / 'nb11' / f'gpu{gpu}'])
        assert all(r['status'] == 'complete' for r in results), results
    found = plan.discover([inputs, working])
    assert plan.pending(found) == []
    for method in code['methods']:
        stage = next(s for s in found['code_stages'] if s['methods'].get(method, {}).get('status') == 'complete')
        patch = read_json(stage['dir'] / method / 'merged' / 'patch_manifest.json')
        assert patch['merge_status'] == 'verified'
        run = read_json(stage['dir'] / method / 'train' / 'run_manifest.json')
        assert run['complete'] and run['provenance']['data_hash'] == file_hash(data / 'B' / 'train.jsonl')
    # A finished item is never trained twice.
    again = pclo(['queue', *search, '--items', items[0], *common, '--deadline', time.time() + 10 ** 6,
                  '--out', working / 'nb11_again'])
    assert again == [{'item': items[0], 'status': 'complete', 'from_earlier_output': True}]
    # The preregistered learnability stop reads the first seed's sequential run (here: no gain, so it would stop).
    strict = {**code, 'learnability': {'min_dev_gain_pp': 5.0}}
    check = plan.learnability(found, settings=strict)
    assert check['seed'] == 0 and not check['learnable'] and 0 in check['scores']

    # NB12: fresh sealed tests, the gate's larger A test, and two registries.
    frozen = pclo(['freeze', *search, '--tokenizer', model, '--out', working / 'nb12'])
    assert frozen['main']['primary_candidate'] == frozen['gate']['primary_candidate'] == code['primary']
    assert sorted(frozen['main']['artifacts']) == sorted(['M0', 'MA_s0', *[f'{m}_s0' for m in code['methods']]])
    assert sorted(frozen['gate']['artifacts']) == sorted(['M0', 'MA_s0', code['primary']])
    tests, gate_tests = working / 'nb12' / 'tests' / 'main', working / 'nb12' / 'tests' / 'gate'
    seen = {r['prompt'] for s in ('A', 'general') for name in ('train', 'dev')
            if (main_data / s / f'{name}.jsonl').exists() for r in read_jsonl(main_data / s / f'{name}.jsonl')}
    old_tests = tmp_path / 'old_tests'
    kaggle.seal_banks(main_data, old_tests, tokenizer=model)  # the main study's own locked tests (NB5)
    seen |= {r['prompt'] for s in ('A', 'general') for r in read_jsonl(old_tests / s / 'test.jsonl')}
    for skill in ('A', 'general'):
        fresh = read_jsonl(tests / skill / 'test.jsonl')
        assert fresh and not {r['prompt'] for r in fresh} & seen and all('-fresh-' in r['id'] for r in fresh)
    gate_a = read_jsonl(gate_tests / 'A' / 'test.jsonl')
    main_a = {r['prompt'] for r in read_jsonl(tests / 'A' / 'test.jsonl')}
    assert len(gate_a) == 8 and not {r['prompt'] for r in gate_a} & (seen | main_a)
    assert file_hash(gate_tests / 'B' / 'test.jsonl') == file_hash(tests / 'B' / 'test.jsonl')
    # Freezing again changes nothing.
    assert pclo(['freeze', *search, '--tokenizer', model, '--out', working / 'nb12']) == {}

    # NB13: pcl's locked scoring, the gate on the gate registry, pcl's report and the round summary.
    found = plan.discover([inputs, working])
    assert plan.one(found, 'tests', 'tests') == tests and plan.one(found, 'gate_tests', 'gate tests') == gate_tests
    registries = {role: plan.latest_registry(found['registries'][role]) for role in ('main', 'gate')}
    for role, root in (('gate', gate_tests), ('main', tests)):
        study = read_json(registries[role] / 'study.json')
        invoke(['evaluate-locked', '--registry', registries[role], '--artifact-id', *sorted(study['artifacts']),
                '--model-config', m0, '--test-root', root, '--search', inputs, working, '--batch-size', 2])
    decision = invoke(['decide', '--registry', registries['gate'], '--smoke-report',
                       inputs / 'nb0' / 'smoke' / 'smoke_report.json', '--search', inputs, working])
    assert decision['candidate'] == code['primary'] and isinstance(decision['accepted'], bool)
    report = working / 'nb13' / 'report'
    invoke(['report', '--registry', registries['main'], '--out', report])
    result = pclo(['summary', *search, '--main-registry', registries['main'], '--gate-registry', registries['gate'],
                   '--out', report])
    summary = read_json(report / 'summary.json')
    assert isinstance(result['accepted'], bool) and result['forgetting']
    assert sorted(r['method'] for r in summary['runs']) == sorted(code['methods'])
