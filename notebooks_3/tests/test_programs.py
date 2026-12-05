"""The code-output skill: generation, grammar, the run-the-program audit, and the round's rules."""

import copy

import pytest

from pcl.data.generator import PREFIXES as MAIN_PREFIXES
from pcl.data.generator import generate as generate_main
from pcl.data.grader import grade_answer
from pclo import programs
from pclo.audit import audit, check
from pclo.bank import fresh_tests

SIZES = {'train': 120, 'dev': 60, 'test': 60, 'test_hard': 60}


@pytest.fixture(scope='module')
def bank():
    return programs.generate(SIZES, seed=0, allow_test=True)


def test_generation_is_deterministic_and_sealing_keeps_development_files(bank):
    assert programs.generate(SIZES, seed=0, allow_test=True) == bank
    development = programs.generate({'train': 120, 'dev': 60}, seed=0)
    assert development == [r for r in bank if r['split'] in ('train', 'dev')]
    assert programs.generate(SIZES, seed=1, allow_test=True) != bank
    with pytest.raises(ValueError, match='opt-in'):
        programs.generate(SIZES, seed=0)
    with pytest.raises(ValueError, match='difficulty'):
        programs.generate({'train': 12}, seed=0, difficulty='easy')


def test_answers_pass_the_grader_exactly(bank):
    assert {r['family'] for r in bank} == set(programs.FAMILIES)
    assert all(grade_answer(r['response'], r['reference']).correct for r in bank)
    # String fields are exact matches: a reformatted answer is wrong.
    record = next(r for r in bank if r['reference']['output'].startswith('['))
    assert not grade_answer('FINAL: output=' + record['reference']['output'].replace(', ', ','), record['reference']).correct


def test_groups_never_cross_splits_and_exceptions_are_balanced(bank):
    splits = {}
    for record in bank:
        splits.setdefault(record['group'], set()).add(record['split'])
    assert all(len(s) == 1 for s in splits.values())
    exceptions = [r for r in programs.generate({'train': 1200}, seed=3) if r['family'] == 'exception']
    raised = sum(r['reference']['output'].endswith('Error') for r in exceptions) / len(exceptions)
    assert 0.35 < raised < 0.65


def test_constant_guesses_stay_weak():
    bank = programs.generate({'train': 2000}, seed=0)
    answers = {}
    for record in bank:
        answers.setdefault(record['family'], []).append(record['reference']['output'])
    for family, outputs in answers.items():  # no single answer covers a large share of any family
        assert max(outputs.count(o) for o in set(outputs)) / len(outputs) < 0.20, family
    names = {o for o in answers['exception'] if o.endswith('Error')}
    assert names == {'ZeroDivisionError', 'TypeError', 'IndexError', 'KeyError', 'ValueError'}


def test_the_audit_runs_every_program_and_agrees(bank):
    summary, _ = audit(bank, sample=6)
    assert summary['passed'], summary['problems'][:5]


def test_the_audit_catches_wrong_answers_and_hash_order(bank):
    wrong = copy.deepcopy(bank[0])
    wrong['reference']['output'] += '0'
    wrong['response'] = wrong['response'].rsplit('\n', 1)[0] + '\nFINAL: output=' + wrong['reference']['output']
    letters = ', '.join(f'"{c}"' for c in 'abcdefghijklmnop')
    ordered = copy.deepcopy(bank[2])
    ordered['prompt'] = f'```python\nprint("".join(set([{letters}])))\n```'
    ordered['reference'] = {'output': 'abcdefghijklmnop'}
    ordered['response'] = 'FINAL: output=abcdefghijklmnop'
    problems = check([wrong, ordered])
    assert any(wrong['id'] in p and 'printed' in p for p in problems)
    assert any(ordered['id'] in p and 'hash seed' in p for p in problems)


def test_fresh_tests_drop_every_known_scenario():
    def body(record):
        prefix = next(p for p in MAIN_PREFIXES if record['prompt'].startswith(p))
        return record['prompt'][len(prefix):]
    known = {body(r) for r in generate_main('A', {'test': 40}, seed=5, allow_test=True)}
    with pytest.raises(ValueError, match='repeat known scenarios'):
        fresh_tests('A', sizes={'test': 40}, seed=5, known=known, tag='fresh')
    fresh = fresh_tests('A', sizes={'test': 40, 'test_hard': 10}, seed=6, known=known, tag='fresh')
    assert len(fresh) == 50 and not {body(r) for r in fresh} & known
    assert all(r['id'].startswith('A-fresh-') for r in fresh)


def test_preregistered_reading():
    from pclo.summary import reading
    rule = {'margin_pp': -2.0, 'primary_method': 'protected_replay'}
    interval = lambda e, lo, hi: {'estimate_pp': e, 'lower_pp': lo, 'upper_pp': hi}  # noqa: E731
    assert reading({'sequential/A': interval(-7, -9, -5)}, rule)['forgetting'].startswith('present')
    assert reading({'sequential/A': interval(-0.5, -1.5, 0.5)}, rule)['forgetting'].startswith('absent')
    assert reading({'sequential/A': interval(-2, -3, -1)}, rule)['forgetting'].startswith('inconclusive')
    assert reading({'protected_replay/A': interval(-1, -1.9, 0)}, rule)['method_level_kept_A'] is True


def test_registry_choice_never_forgets_a_reservation(tmp_path):
    from pcl.io import write_json
    from pclo import plan
    for name, statuses in (('clean', []), ('reserved', ['reserved']), ('done', ['completed', 'reserved'])):
        (tmp_path / name / 'locked').mkdir(parents=True)
        for index, status in enumerate(statuses):
            write_json(tmp_path / name / 'locked' / f'{index}.json', {'status': status})
    assert plan.latest_registry([tmp_path / 'clean', tmp_path / 'reserved']) == tmp_path / 'reserved'
    assert plan.latest_registry([tmp_path / 'reserved', tmp_path / 'done', tmp_path / 'clean']) == tmp_path / 'done'


def test_hard_difficulty_respects_token_cap_audit_and_answer_diversity():
    hard_bank = programs.generate({'train': 600, 'dev': 120}, seed=0, difficulty='hard')
    assert all(programs.estimated_tokens(r['prompt'] + r['response']) <= programs.MAX_ESTIMATED_TOKENS for r in hard_bank)
    summary, _ = audit(hard_bank, sample=6)
    assert summary['passed'], summary['problems'][:5]
    answers = {}
    for record in hard_bank:
        if record['split'] == 'train':
            answers.setdefault(record['family'], []).append(record['reference']['output'])
    for family, outputs in answers.items():
        assert max(outputs.count(o) for o in set(outputs)) / len(outputs) < 0.20, family


def test_stage_a_seeds_deduplicates_and_run_rows_tracks_early_stopping(tmp_path):
    from pcl.io import write_json
    from pclo import plan, summary

    found = {'main': {'stages': [
        {'stage': 'a', 'seed': 0, 'status': 'complete'},
        {'stage': 'a', 'seed': 0, 'status': 'complete'},
        {'stage': 'a', 'seed': 2, 'status': 'complete'},
        {'stage': 'a', 'seed': 1, 'status': 'incomplete'},
    ]}}
    assert plan.stage_a_seeds(found) == [0, 2]

    for idx, (method, sel_update, updates) in enumerate([
        ('sequential', 35, [35, 70]),
        ('protected', 70, [35, 70]),
        ('replay', 35, [35]),
    ]):
        stage_dir = tmp_path / f'stage_{idx}'
        write_json(stage_dir / method / 'selection.json', {
            'update': sel_update, 'eligible': True, 'table': [{'update': u} for u in updates]})
        write_json(stage_dir / method / 'merged' / 'run_manifest.json', {
            'state': {'attempted_updates': updates[-1], 'nonpadding_tokens': 1000, 'tokens_by_skill': {'B': 1000}}})
    stages = [
        {'seed': 0, 'dir': tmp_path / 'stage_0', 'methods': {'sequential': {'status': 'complete'}}},
        {'seed': 0, 'dir': tmp_path / 'stage_0', 'methods': {'sequential': {'status': 'complete'}}},  # duplicate
        {'seed': 0, 'dir': tmp_path / 'stage_1', 'methods': {'protected': {'status': 'complete'}}},
        {'seed': 0, 'dir': tmp_path / 'stage_2', 'methods': {'replay': {'status': 'complete'}}},
    ]
    rows = {r['method']: r for r in summary.run_rows(stages)}
    assert len(summary.run_rows(stages)) == 3
    assert rows['sequential']['early_stopped'] is True
    assert rows['protected']['early_stopped'] is False
    assert rows['replay']['early_stopped'] is False
