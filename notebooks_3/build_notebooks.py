"""Generate the orthogonal-round notebooks (NB10-NB13) from one source.

    python notebooks_3/build_notebooks.py

The setup cell is the main study's own (imported from scripts/build_notebooks.py,
read-only), plus a few lines that make `pclo` (this round) and `pclx` (its
gradient capture) importable. Notebook logic stays thin: planning lives in
pclo.plan and is exercised by notebooks_3/tests/test_code_miniature.py.
Edit this script, not the .ipynb.
"""

import importlib.util
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location('main_builder', HERE.parent / 'scripts' / 'build_notebooks.py')
main_builder = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(main_builder)
SETUP, MODEL, DATA_AND_PILOT, GPU_HOURS = (main_builder.SETUP, main_builder.MODEL, main_builder.DATA_AND_PILOT,
                                           main_builder.GPU_HOURS)
code, header = main_builder.code, main_builder.header

ROUND_SETUP = '''# --- Orthogonal round add-on (pclo in notebooks_3/, pclx in notebooks_2/ of the same code dataset) ---
ROUND = WORK / 'notebooks_3'
assert (ROUND / 'pclo' / 'cli.py').is_file(), 'attach the pcl-orthogonal code dataset (it contains notebooks_3/)'
EXTRA = [str(WORK / 'notebooks_2'), str(ROUND)]
sys.path[:0] = EXTRA
os.environ['PYTHONPATH'] = os.pathsep.join(p for p in (str(WORK), *EXTRA, os.environ.get('PYTHONPATH', '')) if p)
from pclo import plan as code_plan

def pclo(*args):
    print('$ pclo', ' '.join(map(str, args)), flush=True)
    subprocess.run([sys.executable, '-m', 'pclo', *map(str, args)], check=True, cwd=WORK)

def pclo_on_gpus(commands, log_dir):
    """One pclo command per T4 (at most two), logs streamed live."""
    commands = [json.dumps([sys.executable, '-m', 'pclo', *map(str, c)]) for c in commands]
    subprocess.run([sys.executable, str(WORK / 'scripts' / 'run_pair.py'), '--out', str(log_dir), *commands],
                   check=True, cwd=WORK)

SEARCH = ['--search', INPUT, WORKING, '--exclude', code_roots[0]]
INPUTS_ONLY = ['--search', INPUT, '--exclude', code_roots[0]]
found_code = code_plan.discover([INPUT, WORKING], exclude=code_roots[0])
print({'code_data': [str(p) for p in found_code['data']], 'other_code_data': [str(p) for p in found_code['other_data']],
       'probed_seeds': len(found_code['probes']), 'code_stage_b_outputs': len(found_code['code_stages']),
       'stage_a_seeds': code_plan.stage_a_seeds(found_code)})'''

ROUND_SETTINGS = '''SETTINGS = code_plan.round_settings(SETTINGS, WORKING / 'study_code.yaml')   # + this round's batch override, if any
settings = yaml.safe_load(SETTINGS.read_text(encoding='utf-8'))
print('evaluation batch size:', settings['eval_batch_size'])'''

NOTEBOOKS = {
    'NB10_code_data_and_probe': [
        header('NB10 — code-output skill: data and probe at M_A',
               'Builds this round\'s data: the main study\'s A and general banks copied byte for byte (checked '
               'against their manifests) and the new skill B, predicting what a short generated Python program '
               'prints, with every answer checked by actually running its program. Then, for each seed\'s M_A: '
               'its code dev200 score (is there room to learn beyond the answer format?), the batch-size check on '
               'code items, and how much of the code gradient lies inside A\'s protected subspace, next to the '
               'aerospace skill B, A\'s own memory and a random subspace. The add-on\'s quick tests run first '
               'and the full suite on the CPU meanwhile. About 45 minutes.',
               'GPU T4 x2', 'OFF', 'pcl-orthogonal code, model, NB2, all NB3 outputs (+ NB7 to cross-check the '
               'aerospace-B overlap)',
               'read `probe/probe_report.md`. Go on to NB11 only if its last line says **Go**. If it says Stop, '
               'make only a change listed in `probe.allowed_changes` of configs/code.yaml, rebuild the code '
               'Dataset and rerun NB10 (at most `probe.max_reruns` times).'),
        code(GPU_HOURS + SETUP + '\n' + ROUND_SETUP),
        code(MODEL + '\n' + DATA_AND_PILOT + '\n' + ROUND_SETTINGS),
        code('''# The add-on's quick tests first: a broken image fails here, before any GPU time is spent.
cpu_env = {**os.environ, 'CUDA_VISIBLE_DEVICES': ''}   # CPU tests must never claim VRAM while both T4s work
quick = subprocess.run([sys.executable, '-m', 'pytest', '-q', '-p', 'no:cacheprovider', '-m', 'not slow',
                        '--basetemp', '/tmp/pytest-code-quick', str(ROUND / 'tests')],
                       cwd=WORK, env=cpu_env, capture_output=True, text=True)
print((quick.stdout + quick.stderr)[-1500:])
assert quick.returncode == 0, 'the orthogonal-round add-on failed its quick tests on this image'
if found_code['data']:
    CODE_DATA = code_plan.one(found_code, 'data', 'code data root')
    print('reusing the attached code data root built from these settings:', CODE_DATA)
else:
    CODE_DATA = WORKING / 'code_data'
    pclo('build-data', '--main-data', DATA, '--tokenizer', MODEL, '--out', CODE_DATA)
assert (CODE_DATA / 'pclo_data_root.json').is_file(), 'the code bank failed its audit; see code_data/audit/'
print('code items per family:', read_json(CODE_DATA / 'audit' / 'code' / 'audit.json')['by_family'])
# The full suite (with this round in miniature, a few minutes of CPU) runs while the GPUs work.
(WORKING / 'logs').mkdir(parents=True, exist_ok=True)
test_log = WORKING / 'logs' / 'pytest-code.log'
with test_log.open('w', encoding='utf-8') as log_handle:
    tests = subprocess.Popen([sys.executable, '-m', 'pytest', '-q', '-p', 'no:cacheprovider', '--basetemp', '/tmp/pytest-code',
                              str(ROUND / 'tests')], cwd=WORK, env=cpu_env, stdout=log_handle, stderr=subprocess.STDOUT, text=True)
    try:
        found_code = code_plan.discover([INPUT, WORKING], exclude=code_roots[0])
        seeds = code_plan.probe_tasks(found_code)
        commands = [['probe', *SEARCH, '--seeds', *queue, '--model-config', M0_CONFIG, '--settings', SETTINGS,
                     '--out', WORKING / 'probe'] for queue in (seeds[0::2], seeds[1::2]) if queue]
        if commands:
            pclo_on_gpus(commands, WORKING / 'logs')
        tests.wait()
    finally:
        if tests.poll() is None:
            tests.kill()
            tests.wait()
log = test_log.read_text(encoding='utf-8', errors='replace')
print(log[-2000:])
if tests.returncode != 0:
    for marker in [*WORKING.rglob('probe_summary.json'), *WORKING.rglob('pclo_data_root.json')]:
        marker.unlink()   # outputs from an image that fails the tests must not be used later
    raise AssertionError('the orthogonal-round add-on failed its tests on this image; outputs were invalidated')
pclo('probe-report', *SEARCH, '--out', WORKING / 'probe')
show(WORKING / 'probe' / 'probe_report.md')'''),
    ],
    'NB11_code_stage_b': [
        header('NB11 — Stage B on the code skill, five ways',
               'From each seed\'s verified M_A: sequential (first, for the learnability stop), protection + replay '
               '(the primary candidate), protected, replay and random-Q DoRA on the code skill, with the main '
               'study\'s training settings, dev schedule, selection rule and verified merge (pcl\'s own Stage B). '
               'Items are spread over both GPUs; a session that runs out resumes exactly in the next one. About 5 '
               'GPU-hours per method and seed.',
               'GPU T4 x2', 'OFF', 'pcl-orthogonal code, model, NB2, all NB3, NB10 (+ every earlier NB11 output, '
               'each under its own name)',
               'if it says items are left, run it again with this output attached too. Then run NB12.'),
        code(GPU_HOURS + SETUP + '\n' + ROUND_SETUP),
        code(MODEL + '\n' + DATA_AND_PILOT + '\n' + ROUND_SETTINGS),
        code('''SAFETY_HOURS = 0.5   # stop this long before SESSION_HOURS: kernel start-up and the last merge must fit
decision = code_plan.decision(found_code)
assert decision, 'attach the NB10 output built from these settings (probe/probe_decision.json)'
assert decision['go'], 'the NB10 probe rule is not met; read probe/probe_report.md first'
assert set(decision['seeds']) == set(code_plan.config()['seeds']), 'the probe decision does not cover every seed'
CODE_DATA = code_plan.one(found_code, 'data', 'NB10 output (code data)')
check = code_plan.learnability(found_code)
assert not check or check['learnable'], f'preregistered stop: the code skill is not learnable at this budget {check}'
items = code_plan.pending(found_code)
print('pending:', items)
deadline = NOTEBOOK_STARTED + (SESSION_HOURS - SAFETY_HOURS) * 3600   # absolute: discovery and loading count too
# Each GPU's queue searches only the inputs: the other GPU's half-written outputs are never read.
commands = [['queue', *INPUTS_ONLY, '--items', *queue, '--model-config', M0_CONFIG, '--settings', SETTINGS,
             '--deadline', deadline, '--out', WORKING / 'code_b' / f'gpu{gpu}']
            for gpu, queue in enumerate(code_plan.split(items))]
if commands:
    pclo_on_gpus(commands, WORKING / 'logs')
after = code_plan.discover([INPUT, WORKING], exclude=code_roots[0])
check = code_plan.learnability(after)
if check:
    print(f"learnability (seed {check['seed']} sequential): best dev gain {check['best_dev_gain_pp']:+.1f} pp; "
          f"{'learnable' if check['learnable'] else 'NOT learnable at this budget: the round stops here'}")
left = code_plan.pending(after)
print('Code Stage B finished for every seed and method. Next: NB12.' if not left else
      f'Items left {left}: run NB11 again with this output attached.')'''),
    ],
    'NB12_code_freeze': [
        header('NB12 — freeze and register the code round',
               'Creates the locked tests (fresh A and general tests from a new seed, with any scenario seen before '
               'removed; a larger fresh A test for the gate; and the code tests, whose training and dev files must '
               'reproduce exactly) and registers two studies: every finished model (main) and the gate\'s three '
               'models (M0, the primary candidate and its M_A), with the main study\'s gates and the primary '
               'candidate from `notebooks_3/configs/code.yaml`. After this, nothing may be changed.',
               'None', 'OFF', 'pcl-orthogonal code, model, NB2, all NB3, NB10, all NB11 outputs',
               'go straight to NB13. Do not open the test files.'),
        code(SETUP + '\n' + ROUND_SETUP),
        code('''MODEL = kaggle.one(found, 'models', 'pinned model Dataset')
print('primary candidate:', code_plan.config()['primary'])
pclo('freeze', *SEARCH, '--tokenizer', MODEL, '--out', WORKING / 'freeze')
print('NB12 done. Next: NB13.')'''),
    ],
    'NB13_code_test_and_decide': [
        header('NB13 — locked test, decision and report for the code round',
               'Scores the gate\'s three models on the gate\'s test files first, then every registered model '
               'exactly once on every main test file (both GPUs). When everything is scored, applies the gates to '
               'the primary candidate on the gate registry (accept, or keep M_A), writes pcl\'s report on the main '
               'registry and the round summary with the preregistered reading.',
               'GPU T4 x2', 'OFF', 'pcl-orthogonal code, model, NB0, NB2, all NB3, NB10, all NB11, NB12 outputs '
               '(+ any earlier NB13 output)',
               'if it says "Not finished", run it again with this output attached too. Otherwise read '
               '`report/summary.md` and `report/report.md`.'),
        code(GPU_HOURS + SETUP + '\n' + ROUND_SETUP),
        code(MODEL + '\n' + DATA_AND_PILOT + '\n' + ROUND_SETTINGS + '''
TESTS = {'main': code_plan.one(found_code, 'tests', 'NB12 output (tests)'),
         'gate': code_plan.one(found_code, 'gate_tests', 'NB12 output (gate tests)')}
# A writable copy of the most advanced registry of each role (sessions build on each other).
REGISTRY = {role: code_plan.working_registry(found_code, role, WORKING / 'registry_copy') for role in ('gate', 'main')}
scored, total = 0, 0
for role in ('gate', 'main'):   # the gate first: its decision is the round's outcome
    study = read_json(REGISTRY[role] / 'study.json')
    artifacts = sorted(study['artifacts'])
    role_total = len(artifacts) * len(study['test_files'])
    if code_plan.progress(REGISTRY[role])[0] < role_total and remaining_seconds() > 1800:
        commands = [['evaluate-locked', '--registry', REGISTRY[role], '--artifact-id', *half, '--model-config', M0_CONFIG,
                     '--test-root', TESTS[role], '--search', INPUT, '--batch-size', settings['eval_batch_size'],
                     '--session-seconds', remaining_seconds()]
                    for half in (artifacts[0::2], artifacts[1::2]) if half]
        on_gpus(commands, WORKING / 'logs' / role)
    scored += code_plan.progress(REGISTRY[role])[0]
    total += role_total
print(scored, 'of', total, 'scored')'''),
        code('''if scored < total:
    print('Not finished: run NB13 again with this output attached as an extra input.')
else:
    if not list(REGISTRY['gate'].glob('decision-*.json')):
        pcl('decide', '--registry', REGISTRY['gate'], '--smoke-report', kaggle.one(found, 'smoke', 'NB0 output'),
            '--search', INPUT)
    pcl('report', '--registry', REGISTRY['main'], '--out', WORKING / 'report')
    pclo('summary', *SEARCH, '--main-registry', REGISTRY['main'], '--gate-registry', REGISTRY['gate'],
         '--out', WORKING / 'report')
    show(WORKING / 'report' / 'summary.md')
    show(WORKING / 'report' / 'report.md')'''),
    ],
}



def main():
    for stale in HERE.glob('*.ipynb'):
        if stale.stem not in NOTEBOOKS:
            stale.unlink()
    for name, cells in NOTEBOOKS.items():
        notebook = {'cells': cells, 'metadata': {
            'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'},
            'language_info': {'name': 'python', 'version': '3.11'}}, 'nbformat': 4, 'nbformat_minor': 4}
        (HERE / f'{name}.ipynb').write_text(json.dumps(notebook, indent=1, ensure_ascii=False) + '\n', encoding='utf-8')
    print('wrote', ', '.join(NOTEBOOKS))


if __name__ == '__main__':
    main()
