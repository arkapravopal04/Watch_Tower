import copy

import pytest
import torch

from pcl.checkpoints import load_checkpoint, restore_adapters
from pcl.protected_dora import attach_adapters, adapter_modules
from pcl.toy import TinyCausalLM, toy_records
from pcl.train import Trainer, TrainConfig


def test_restore_rejects_wrong_base_and_invalid_shapes_before_attachment(tmp_path):
    base = TinyCausalLM()
    model = copy.deepcopy(base)
    attach_adapters(model, rank=2)
    trainer = Trainer(model, toy_records(), TrainConfig(), pad_id=0, provenance={'test': 'restore'})
    trainer.save(tmp_path / 'cp.pt')
    cp = load_checkpoint(tmp_path / 'cp.pt')
    wrong = TinyCausalLM()
    with pytest.raises(ValueError, match='base hash'):
        restore_adapters(wrong, cp)
    assert not adapter_modules(wrong)
    cp['layers']['v_proj']['magnitude'] = torch.ones(1)
    with pytest.raises(ValueError, match='shape'):
        restore_adapters(base, cp)
    assert not adapter_modules(base)


def test_select_checkpoint_handles_exact_minus_2pp_float_boundary(tmp_path):
    from pcl.io import file_hash, write_json, write_jsonl
    from pcl.study import select_checkpoint

    def rows(correct_count, total=200):
        return [{'id': f'A-{i}', 'correct': i < correct_count} for i in range(total)]

    # Cases like 10 -> 6 on n=200 give 100 * (6/200 - 10/200) == -2.0000000000000004 in IEEE 754.
    for a0 in (7, 10, 58, 60, 120):
        run = tmp_path / f'run_{a0}'
        (run / 'checkpoints').mkdir(parents=True)
        (run / 'checkpoints' / 'update-00000001.pt').write_bytes(b'cp1')
        (run / 'checkpoints' / 'update-00000002.pt').write_bytes(b'cp2')
        files = {
            (0, 'A'): rows(a0), (0, 'B'): rows(20),
            (1, 'A'): rows(a0 - 4), (1, 'B'): rows(100),  # exact -2.0 pp: must be eligible
            (2, 'A'): rows(a0 - 5), (2, 'B'): rows(120),  # -2.5 pp: must be ineligible
        }
        evals = []
        for update in (0, 1, 2):
            sets = {}
            for name in ('A', 'B'):
                rel = f'dev/update-{update:08d}/{name}.jsonl'
                write_jsonl(run / rel, files[(update, name)])
                sets[name] = {'accuracy': sum(r['correct'] for r in files[(update, name)]) / 200,
                              'predictions': rel, 'predictions_hash': file_hash(run / rel)}
            evals.append({'update': update, 'sets': sets})
        write_json(run / 'run_manifest.json', {'complete': True, 'state': {'attempted_updates': 2},
                                               'evaluations': evals, 'provenance': {'seed': 0}})
        selected = select_checkpoint([run], primary=['B'], constraints=[('A', -2.0, None)])
        assert selected['eligible'] is True and selected['update'] == 1
        assert selected['table'][0]['constraints']['A']['met'] is True
        assert selected['table'][1]['constraints']['A']['met'] is False


def test_time_guard_handles_exhausted_session_and_rejects_invalid():
    from pcl.kaggle import TimeGuard
    assert TimeGuard(0, 600).should_stop() is True
    assert TimeGuard(100, 600).should_stop() is True
    assert TimeGuard(3600, 600).should_stop() is False
    with pytest.raises(ValueError):
        TimeGuard(-1, 600)
    with pytest.raises(ValueError):
        TimeGuard(3600, 0)


def test_evaluate_locked_respects_zero_session_and_ignores_other_artifact_reservations(tmp_path, monkeypatch):
    import yaml
    from pcl.io import file_hash, write_jsonl
    from pcl.registry import Registry
    from pcl.study import evaluate_locked

    test_file = tmp_path / 'tests' / 'A' / 'test.jsonl'
    write_jsonl(test_file, [{'id': 'A-1', 'split': 'test', 'skill': 'A', 'group': 'g1', 'family': 'mach'}])
    registry = Registry(tmp_path / 'registry')
    registry.register({'artifacts': {'M0': {'w': 'h0'}, 'MA_s0': {'w': 'h1'}}, 'primary_candidate': 'MA_s0',
                       'roles': {'M0': {'role': 'base'}, 'MA_s0': {'role': 'stage_a', 'seed': 0}},
                       'test_files': {'A': file_hash(test_file)}, 'gates': {}, 'selection_rule': 'dev'})
    # Simulate another GPU currently writing a partial reservation for a different artifact.
    (registry.root / 'locked').mkdir(exist_ok=True)
    (registry.root / 'locked' / 'MA_s0__0000000000000000.json').write_text('{partial', encoding='utf-8')
    model_cfg = tmp_path / 'm0.yaml'
    model_cfg.write_text(yaml.safe_dump({'path': str(tmp_path), 'snapshot_manifest': str(tmp_path / 'm.json'),
                                         'precision': 'fp32', 'device': 'cpu', 'backend': 'eager',
                                         'max_new_tokens': 4, 'max_context': 128}), encoding='utf-8')

    def fail_load(*args, **kwargs):
        raise AssertionError('load_model must not be called when session_seconds=0 defers all files')

    import pcl.model_setup as model_setup
    monkeypatch.setattr(model_setup, 'load_model', fail_load)
    result = evaluate_locked(registry.root, ['M0'], model_cfg, test_root=tmp_path / 'tests', session_seconds=0)
    assert result['complete'] is False
    assert 'deferred' in result['results']['M0']['A']
