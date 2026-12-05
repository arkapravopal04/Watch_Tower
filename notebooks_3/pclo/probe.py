"""NB10's probe at each seed's M_A, before any code training (rule: configs/code.yaml, probe).

1. Room to learn: M_A on code dev200 at the study's batch size, also among well-formatted answers.
2. Batch check: the first items again at batch 1 (the main pilot's rule), uninformative near 0% correct.
3. Overlap: the share of a loss gradient's energy inside A's protected subspace Q, ‖G Q‖² / ‖G‖² (NB7's
   in_q, median over adapted layers), on the first update of a code run, of the aerospace skill B (NB7's
   figure) and of A's own memory (the upper anchor); a random subspace of Q's size holds k / d_in.
"""

import gc
import math
from pathlib import Path
from types import SimpleNamespace

from pcl.io import file_hash, read_json, read_jsonl, write_json, write_jsonl


def _median(values):
    values = sorted(values)
    n = len(values)
    return float((values[(n - 1) // 2] + values[n // 2]) / 2) if n else math.nan


def overlap(model, gradients: dict) -> dict:
    """NB7's in_q per adapted layer, and its median over layers."""
    from pcl.protected_dora import adapter_modules
    layers = {}
    for name, layer in adapter_modules(model).items():
        g, q = gradients[name].float(), layer.Q.to(gradients[name].device).float()
        total = float(g.pow(2).sum())
        layers[name] = {'in_q': float((g @ q).pow(2).sum()) / total if total > 0 and q.shape[1] else 0.0,
                        'random_baseline': q.shape[1] / g.shape[1]}
    return {'median_in_q': _median([d['in_q'] for d in layers.values()]),
            'median_random_baseline': _median([d['random_baseline'] for d in layers.values()]), 'layers': layers}


def _scores(rows) -> dict:
    from pcl.evaluate import summarize
    formatted = [r for r in rows if r['format_ok']]
    families = {}
    for row in rows:
        families.setdefault(row['family'], []).append(row['correct'])
    return {**summarize(rows), 'format_ok_items': len(formatted),
            'accuracy_among_format_ok': sum(r['correct'] for r in formatted) / len(formatted) if formatted else None,
            'by_family': {f: sum(v) / len(v) for f, v in sorted(families.items())}}


def probe_seed(*, seed: int, model_config, stage_a, data_root, main_data, train_config, settings, out,
               batch_items: int = 64) -> dict:
    import torch
    import yaml
    from pcl.cli import _load
    from pcl.evaluate import evaluate
    from pcl.hashing import model_hashes
    from pcl.kaggle import write_model_config
    from pcl.protected_dora import attach_adapters
    from pcl.tokenization import encode_record
    from pcl.train import TrainConfig, seed_everything
    from pclx.gradients import capture_gradients
    from pclx.spectrum import first_update
    from .bank import DATA_MARKER
    from .plan import PROBE_MARKER

    out, stage_a, data_root, main_data = Path(out), Path(stage_a), Path(data_root), Path(main_data)
    out.mkdir(parents=True, exist_ok=True)
    study = yaml.safe_load(Path(settings).read_text(encoding='utf-8'))
    model_a = write_model_config(model_config, out / 'model_a.yaml', patch=stage_a / 'merged_a')
    model, tokenizer, _, config = _load(SimpleNamespace(model_config=model_a))
    hashes = model_hashes(model)
    dev = read_jsonl(data_root / 'B' / 'dev200.jsonl')
    common = dict(max_new_tokens=config['max_new_tokens'], max_context=config['max_context'])

    scored = evaluate(model, tokenizer, dev, batch_size=study['eval_batch_size'], label=f'code dev200 seed {seed}',
                      **common)
    single = evaluate(model, tokenizer, dev[:batch_items], batch_size=1, label=f'batch-1 check seed {seed}', **common)
    by_id = {row['id']: row for row in scored}
    pairs = [(by_id[row['id']], row) for row in single]
    batch_check = {'items': len(pairs),
                   'agreement': sum(a['correct'] == b['correct'] for a, b in pairs) / len(pairs),
                   'correct_in_either': sum(a['correct'] or b['correct'] for a, b in pairs)}

    # Gradients at the identity adapters, with the seed's own Kaiming draw (as every run of this seed starts).
    raw = yaml.safe_load(Path(train_config).read_text(encoding='utf-8'))
    raw.pop('adapter')
    rank, alpha = raw.pop('rank'), raw.pop('alpha')
    train = TrainConfig(**{**raw, 'seed': seed})
    protection = torch.load(stage_a / 'protection_a.pt', map_location='cpu', weights_only=True)
    if protection['model_hashes'] != hashes:
        raise ValueError('the protection basis belongs to a different model')
    seed_everything(train.seed)
    attach_adapters(model, rank=rank, alpha=alpha, bases=protection['bases'])
    if next(model.parameters()).device.type == 'cuda':
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})

    def encode(path):
        return [encode_record(tokenizer, r, config['max_length']) for r in read_jsonl(path)]
    memory = encode(data_root / 'A' / 'memory.jsonl')
    samples = {'code': first_update(encode(data_root / 'B' / 'train.jsonl'), memory, train, 'b'),
               'aerospace_b': first_update(encode(main_data / 'B' / 'train.jsonl'), memory, train, 'b'),
               'a_memory': memory[:train.microbatch * train.accumulation]}
    overlaps = {}
    for label, sample in samples.items():
        gradients, info = capture_gradients(model, sample, pad_id=tokenizer.pad_token_id)
        overlaps[label] = {**overlap(model, gradients), 'examples': info['examples'],
                           'example_ids': [r['id'] for r in sample]}
        del gradients
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    result = {'seed': seed, 'data_marker': file_hash(data_root / DATA_MARKER), 'eval_batch_size': study['eval_batch_size'],
              'code_dev200': _scores(scored), 'batch_check': batch_check,
              'overlap': {label: {k: v for k, v in o.items() if k != 'layers'} for label, o in overlaps.items()}}
    write_json(out / 'probe.json', {**result, 'overlap_layers': {l: o['layers'] for l, o in overlaps.items()}})
    write_jsonl(out / 'code_dev200_predictions.jsonl', scored)
    write_json(out / PROBE_MARKER, result)
    return result


def evaluate_rule(r: dict, rule: dict) -> dict:
    """The probe rule fixed in configs/code.yaml, for one seed."""
    scores, batch = r['code_dev200'], r['batch_check']
    formatted = scores['accuracy_among_format_ok']
    room = scores['accuracy'] <= rule['max_start_accuracy'] and (
        scores['format_ok_items'] < rule['min_format_ok_items'] or formatted <= rule['max_start_accuracy'])
    # Near 0% correct, correctness agrees trivially; dev passes are paired across models anyway (same batches).
    informative = batch['correct_in_either'] >= rule['min_correct_for_batch_check']
    return {'start_accuracy': scores['accuracy'], 'accuracy_among_format_ok': formatted,
            'batch_agreement': batch['agreement'], 'batch_informative': informative, 'room_to_learn': room,
            'batch_ok': batch['agreement'] >= rule['min_batch_agreement'] or not informative}


def report(probe_dirs, out, *, rule: dict, data_marker: str, nb7_medians: dict | None = None) -> dict:
    """Combine the seeds, compare with NB7 where attached, and apply the probe rule."""
    import time
    results = sorted((read_json(Path(d) / 'probe.json') for d in probe_dirs), key=lambda r: r['seed'])
    checks = {r['seed']: evaluate_rule(r, rule) for r in results}
    go = bool(checks) and all(c['room_to_learn'] and c['batch_ok'] for c in checks.values())
    pct = lambda v: 'n/a' if v is None else f'{100 * v:.1f}%'  # noqa: E731
    nb7 = nb7_medians or {}
    lines = ['# Probe at M_A: code skill (before any code training)', '',
             f"Rule (configs/code.yaml): in every seed, M_A at most {pct(rule['max_start_accuracy'])} on code dev200, "
             f"overall and among well-formatted answers; batch-1 agreement at least {pct(rule['min_batch_agreement'])} "
             f"when at least {rule['min_correct_for_batch_check']} items are correct in either run.", '',
             '| seed | code dev200 | well-formatted: accuracy (items) | batch-1 agreement (correct in either) '
             '| code gradient in Q | aerospace B (NB7) | A memory | random |', '|---|---|---|---|---|---|---|---|']
    for r in results:
        s, b, o = r['code_dev200'], r['batch_check'], r['overlap']
        lines.append(f"| {r['seed']} | {pct(s['accuracy'])} | {pct(s['accuracy_among_format_ok'])} ({s['format_ok_items']}) "
                     f"| {pct(b['agreement'])} ({b['correct_in_either']} of {b['items']}) | {pct(o['code']['median_in_q'])} "
                     f"| {pct(o['aerospace_b']['median_in_q'])} ({pct(nb7.get(r['seed']))}) "
                     f"| {pct(o['a_memory']['median_in_q'])} | {pct(o['code']['median_random_baseline'])} |")
    lines += ['', 'Gradient shares are medians over adapted layers (NB7\'s statistic); per-layer values are in each '
              'probe.json. The aerospace-B share should match NB7 (in brackets) up to GPU nondeterminism.', '',
              '**Go: train the code skill (NB11).**' if go else
              '**Stop: the probe rule is not met.** Only the changes in `probe.allowed_changes` of configs/code.yaml '
              'are allowed, at most `probe.max_reruns` times; keep this report.']
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    (out / 'probe_report.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    decision = {'go': go, 'per_seed': checks, 'rule': rule, 'nb7_medians': nb7, 'data_marker': data_marker,
                'seeds': [r['seed'] for r in results], 'written': time.time()}
    write_json(out / 'probe_decision.json', decision)
    return decision
