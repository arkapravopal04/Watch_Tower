"""NB13's round summary, next to pcl's report: the gate decision and the preregistered reading of the results.

It adds what pcl's report lacks for this round: the reading fixed in configs/code.yaml (`interpretation`),
per-run training facts, the change in A among well-formatted answers, and overlap next to forgetting.
"""

from pathlib import Path

from pcl.io import read_json, write_json


def _interval(contrast):
    if not contrast:
        return 'n/a'
    return f"{contrast['estimate_pp']:+.1f} [{contrast['lower_pp']:+.1f}, {contrast['upper_pp']:+.1f}]"


def reading(pooled: dict, rule: dict) -> dict:
    """The preregistered interpretation, on pcl's pooled-seed intervals."""
    sequential, primary = pooled.get('sequential/A'), pooled.get(f"{rule['primary_method']}/A")
    margin = rule['margin_pp']
    if sequential is None:
        forgetting = 'not available'
    elif sequential['upper_pp'] < margin:
        forgetting = 'present: sequential training forgets A beyond the margin, so protection is judged against it'
    elif sequential['lower_pp'] > margin:
        forgetting = ('absent: sequential training stays within the margin; with this skill, protection has nothing '
                      'to prevent and its benefit cannot be assessed')
    else:
        forgetting = 'inconclusive: the sequential interval crosses the margin'
    return {'forgetting': forgetting, 'method_level_kept_A': None if primary is None else primary['lower_pp'] >= margin,
            'sequential_A': sequential, 'primary_A': primary}


def well_formatted_change(candidate_rows, reference_rows):
    """Change in A (pp) among items both models answer in the right format (the FINAL line is shared)."""
    reference = {r['id']: r for r in reference_rows}
    both = [(r, reference[r['id']]) for r in candidate_rows if r['format_ok'] and reference[r['id']]['format_ok']]
    return (100 * sum(a['correct'] - b['correct'] for a, b in both) / len(both) if both else None), len(both)


def run_rows(code_stages) -> list[dict]:
    rows, seen = [], set()
    for stage in code_stages:
        for method, info in stage['methods'].items():
            if info.get('status') != 'complete' or info.get('from_previous_session'):
                continue
            key = (stage['seed'], method)
            if key in seen:
                continue
            seen.add(key)
            selection = read_json(stage['dir'] / method / 'selection.json')
            state = read_json(stage['dir'] / method / 'merged' / 'run_manifest.json')['state']
            tokens = state['nonpadding_tokens']
            rows.append({'seed': stage['seed'], 'method': method, 'updates': state['attempted_updates'],
                         'tokens': tokens, 'replay_share': state['tokens_by_skill'].get('A', 0) / tokens,
                         'selected_update': selection['update'], 'eligible': selection['eligible'],
                         'early_stopped': selection['update'] < max(row['update'] for row in selection['table'])})
    return sorted(rows, key=lambda r: (r['seed'], r['method']))


def summarize(*, main_registry, gate_registry, code_stages, probe_dirs, out, settings) -> dict:
    from pcl.registry import Registry
    from pcl.study import _locked_predictions, _references
    out = Path(out)
    contrasts = read_json(out / 'report.json')['contrasts_vs_reference']
    pooled = read_json(out / 'report.json')['pooled_seed_contrasts']
    decision = read_json(next(Path(gate_registry).glob('decision-*.json')))
    rule = {**settings['interpretation'], 'primary_method': settings['primary'].rsplit('_s', 1)[0]}
    verdict = reading(pooled, rule)
    registry = Registry(main_registry)
    study = read_json(registry.root / 'study.json')
    predictions = _locked_predictions(registry, study)
    runs = run_rows(code_stages)
    probes = {r['seed']: r for r in (read_json(Path(d) / 'probe.json') for d in probe_dirs)}

    lines = [f"# Orthogonal round: summary", '',
             f"**Gate decision on `{decision['artifact_id']}` (larger A test): "
             f"{'ACCEPTED' if decision['accepted'] else 'REJECTED (keep M_A)'}**", '',
             '| Gate | Passed | Interval (pp) |', '|---|---|---|']
    for name, passed in decision['gates'].items():
        key = {'kept_A': 'A', 'learned_B': 'B', 'general': 'general'}.get(name)
        lines.append(f"| {name} | {passed} | {_interval(decision['contrasts'][key]) if key else ''} |")
    lines += ['', '## Preregistered reading', '', f"- Forgetting under sequential training: {verdict['forgetting']}.",
              f"- Sequential, pooled over seeds, change in A: {_interval(verdict['sequential_A'])}",
              f"- {rule['primary_method']}, pooled over seeds, change in A: {_interval(verdict['primary_A'])}; "
              f"method-level criterion (lower bound >= {rule['margin_pp']}): {verdict['method_level_kept_A']}", '',
              '## Runs', '', '| seed | method | updates | tokens | replay share | selected update | eligible | early-stopped '
              '| change in A, all / well-formatted in both (pp) |', '|---|---|---|---|---|---|---|---|---|']
    for r in runs:
        artifact = f"{r['method']}_s{r['seed']}"
        stage_a = _references(study, artifact)[1]
        change, items = well_formatted_change(predictions[(artifact, 'A')], predictions[(stage_a, 'A')])
        lines.append(f"| {r['seed']} | {r['method']} | {r['updates']} | {r['tokens']} | {100 * r['replay_share']:.1f}% "
                     f"| {r['selected_update']} | {r['eligible']} | {r['early_stopped']} "
                     f"| {_interval(contrasts[artifact]['A'])} / {'n/a' if change is None else f'{change:+.1f}'} ({items}) |")
    lines += ['', '## Overlap and forgetting, per seed', '',
              '| seed | code gradient in Q | aerospace-B gradient in Q | sequential change in A |', '|---|---|---|---|']
    for seed, probe in sorted(probes.items()):
        lines.append(f"| {seed} | {100 * probe['overlap']['code']['median_in_q']:.1f}% "
                     f"| {100 * probe['overlap']['aerospace_b']['median_in_q']:.1f}% "
                     f"| {_interval(contrasts.get(f'sequential_s{seed}', {}).get('A'))} |")
    lines += ['', 'For comparison, the aerospace round (main README): sequential -7.7 pp, protected -2.2 pp, replay '
              '-1.3 pp (pooled point estimates), with about 83% of the aerospace-B gradient inside Q. Every method\'s '
              'pooled intervals are in report.md.']
    write_json(out / 'summary.json', {'decision': decision, 'reading': verdict, 'runs': runs})
    (out / 'summary.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    return {'summary': str(out / 'summary.md'), 'accepted': decision['accepted'], 'forgetting': verdict['forgetting']}
