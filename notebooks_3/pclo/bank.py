"""The orthogonal round's data: the main study's A and general banks, copied byte for byte, plus the code bank.

Stage B starts from each seed's M_A and protection basis (NB3), so A's memory, dev sets and the general
controls must be exactly the files those came from. Locked tests are all fresh: the main study's A and general
tests were scored in NB6, so new ones come from new seeds, minus every scenario used before.
"""

import shutil
from pathlib import Path

from pcl.io import file_hash, read_json, read_jsonl, write_json, write_jsonl

from . import programs

DATA_MARKER = 'pclo_data_root.json'
TEST_MARKER = 'pclo_test_root.json'
PCL_DATA_MARKER = 'pcl_data_root.json'
PCL_TEST_MARKER = 'pcl_test_root.json'  # pcl.kaggle.study_spec reads the test files from this marker
COPIED = ('A', 'general')
DEVELOPMENT = ('train', 'dev', 'dev200', 'memory')


def _tokenizer(path):
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(str(path), local_files_only=True, trust_remote_code=False)


def _measure(records, tokenizer, max_length):
    from pcl.tokenization import encode_record
    for record in records:  # raises on any over-length item; nothing is truncated
        record['token_length'] = len(encode_record(tokenizer, record, max_length)['input_ids'])


def write_code_bank(out, *, sizes: dict, seed: int, tokenizer, max_length: int, with_tests=False,
                    difficulty: str = 'normal') -> dict:
    """pcl's bank layout (train/dev/dev200/memory/split_manifest) for the code skill."""
    from pcl.data.grader import VERSION
    from pcl.data.splits import stratified_subset
    out = Path(out)
    if out.exists() and any(out.iterdir()):
        raise FileExistsError('bank output must be empty; never replace a frozen bank')
    splits = {key: sizes[key] for key in ('train', 'dev')}
    if with_tests:
        splits.update(test=sizes['test'], test_hard=sizes['test_hard'])
    records = programs.generate(splits, seed, allow_test=with_tests, difficulty=difficulty)
    _measure(records, tokenizer, max_length)
    files = {}
    for split in splits:
        write_jsonl(out / f'{split}.jsonl', [r for r in records if r['split'] == split])
        files[split] = file_hash(out / f'{split}.jsonl')
    for source, name, count in (('train', 'memory', sizes['memory']), ('dev', 'dev200', sizes['dev_subset'])):
        pool = [r for r in records if r['split'] == source]
        write_jsonl(out / f'{name}.jsonl', stratified_subset(pool, min(count, len(pool)), seed + 1))
        files[name] = file_hash(out / f'{name}.jsonl')
    manifest = {'skill': 'B', 'task': 'code_output', 'seed': seed, 'difficulty': difficulty, 'files': files,
                'grader_version': VERSION, 'families': programs.FAMILIES,
                'groups': {s: len({r['group'] for r in records if r['split'] == s}) for s in splits},
                'max_length': max_length}
    write_json(out / 'split_manifest.json', manifest)
    return manifest


def build_data(main_data, out, *, tokenizer_path, config: dict, max_length: int = 512, audit_sample: int = 100) -> dict:
    """The development data root for the orthogonal round (no locked tests)."""
    from pcl.data.audit import audit_directories as audit_main
    from .audit import audit_directories as audit_code
    main_data, out = Path(main_data), Path(out)
    if not (main_data / PCL_DATA_MARKER).is_file():
        raise FileNotFoundError(f'{main_data} is not the main study data root (NB2 output)')
    for skill in COPIED:
        shutil.copytree(main_data / skill, out / skill, copy_function=shutil.copyfile)  # no read-only bits
        expected = read_json(main_data / skill / 'split_manifest.json')['files']
        changed = [name for name, digest in expected.items() if file_hash(out / skill / f'{name}.jsonl') != digest]
        if changed:
            raise ValueError(f'copied {skill} bank differs from its manifest: {changed}')
    write_code_bank(out / 'B', sizes=config['sizes'], seed=config['seed'], tokenizer=_tokenizer(tokenizer_path),
                    max_length=max_length, difficulty=config['difficulty'])
    main_audit = audit_main([out / s for s in COPIED], out / 'audit' / 'aerospace_general', sample=0)
    code_audit = audit_code([out / 'B'], out / 'audit' / 'code', sample=audit_sample)
    passed = main_audit['passed'] and code_audit['passed']
    if passed:
        write_json(out / DATA_MARKER, {'study': 'orthogonal_code', 'config': config,
                                       'main_data_marker': file_hash(main_data / PCL_DATA_MARKER),
                                       'manifests': {s: file_hash(out / s / 'split_manifest.json') for s in (*COPIED, 'B')}})
    return {'out': str(out), 'audit_passed': passed, 'code_by_family': code_audit['by_family'],
            'problems': (main_audit['problems'] + code_audit['problems'])[:20]}


def _body(record) -> str:
    """The scenario text without its wording prefix (both wordings of a group share it)."""
    from pcl.data.generator import PREFIXES
    prefix = next(p for p in PREFIXES if record['prompt'].startswith(p))
    return record['prompt'][len(prefix):]


def _bodies(*paths) -> set:
    return {_body(r) for path in paths for r in read_jsonl(path)}


def _known_bodies(skill, data_root, main_data_config) -> set:
    """Every scenario of this skill used so far: training, dev, and the main study's (scored) tests."""
    from pcl.data.generator import generate
    old = main_data_config['skills'][skill]
    old_sizes = {k: old[k] for k in ('train', 'dev', 'test', 'test_hard')}
    known = _bodies(*(p for p in (data_root / skill / 'train.jsonl', data_root / skill / 'dev.jsonl') if p.is_file()))
    return known | {_body(r) for r in generate(skill, old_sizes, main_data_config['seed'], allow_test=True)}


def fresh_tests(skill: str, *, sizes: dict, seed: int, known: set, tag: str, max_dropped_share: float = 0.01) -> list:
    """Locked A or general tests from a new seed, minus every group repeating a known scenario.

    IDs and groups are tagged, so they can never be joined with the main study's old tests by ID.
    """
    from pcl.data.generator import generate
    records = generate(skill, sizes, seed, allow_test=True)
    repeated = {r['group'] for r in records if _body(r) in known}
    if len(repeated) > max_dropped_share * len({r['group'] for r in records}):
        raise ValueError(f'{len(repeated)} new {skill} groups repeat known scenarios; choose another seed')
    kept = [r for r in records if r['group'] not in repeated]
    for record in kept:
        record['id'] = record['id'].replace(f'{skill}-', f'{skill}-{tag}-', 1)
        record['group'] = record['group'].replace(f'{skill}-', f'{skill}-{tag}-', 1)
    return kept


def _without_lengths(path) -> list:
    return [{k: v for k, v in r.items() if k != 'token_length'} for r in read_jsonl(path)]


def _finish(out, *, role, data_root, audits) -> dict:
    """Audit outcome, test-file hashes and sizes, and both markers (pcl's and this round's)."""
    files, sizes = {}, {}
    for path in sorted(out.glob('*/test*.jsonl')):
        name = path.parent.name + ('_hard' if path.stem == 'test_hard' else '')
        files[name] = file_hash(path)
        rows = read_jsonl(path)
        sizes[name] = {'items': len(rows), 'groups': len({r['group'] for r in rows})}
    problems = [p for a in audits for p in a['problems']]
    if not problems:
        write_json(out / PCL_TEST_MARKER, {'files': files})
        write_json(out / TEST_MARKER, {'study': 'orthogonal_code', 'role': role, 'sizes': sizes, 'files': files,
                                       'data_marker': file_hash(data_root / DATA_MARKER)})
    return {'out': str(out), 'audit_passed': not problems, 'sizes': sizes, 'problems': problems[:20]}


def seal(data_root, out, *, tokenizer_path, main_data, max_length: int = 512) -> dict:
    """Two locked test roots, both from configs/code.yaml as recorded in the data root's marker.

    out/main: fresh A and general tests, and the code tests (B train/dev must regenerate identically).
    out/gate: the gate's larger fresh A test (avoiding the main fresh tests too), with the main B and general
    tests; only M0, the primary candidate and its M_A are scored on it.
    """
    import tempfile
    from pcl.data.audit import audit_directories as audit_main
    from .audit import audit_directories as audit_code
    data_root, out, main_data = Path(data_root), Path(out), Path(main_data)
    marker = read_json(data_root / DATA_MARKER)
    if file_hash(main_data / PCL_DATA_MARKER) != marker['main_data_marker']:
        raise ValueError('the attached NB2 data is not the one this round was built from')
    config, main_config = marker['config'], read_json(main_data / PCL_DATA_MARKER)['data_config']
    tokenizer = _tokenizer(tokenizer_path)
    main, gate = out / 'main', out / 'gate'

    with tempfile.TemporaryDirectory() as scratch:
        scratch = Path(scratch) / 'B'
        write_code_bank(scratch, sizes=config['sizes'], seed=config['seed'], tokenizer=tokenizer,
                        max_length=max_length, with_tests=True, difficulty=config['difficulty'])
        # Compared without token counts: a newer tokenizer stack on the image may change only those.
        changed = [n for n in DEVELOPMENT if _without_lengths(scratch / f'{n}.jsonl')
                   != _without_lengths(data_root / 'B' / f'{n}.jsonl')]
        if changed:
            raise ValueError(f'the sealed code bank does not reproduce the development files {changed}')
        (main / 'B').mkdir(parents=True, exist_ok=True)
        for split in ('test', 'test_hard'):
            shutil.copyfile(scratch / f'{split}.jsonl', main / 'B' / f'{split}.jsonl')

    for skill in COPIED:
        wanted = {k: v for k, v in config['fresh_tests'][skill].items() if v}
        records = fresh_tests(skill, sizes=wanted, seed=config['fresh_test_seed'], tag='fresh',
                              known=_known_bodies(skill, data_root, main_config))
        _measure(records, tokenizer, max_length)
        for split in wanted:
            write_jsonl(main / skill / f'{split}.jsonl', [r for r in records if r['split'] == split])
    main_result = _finish(main, role='main', data_root=data_root, audits=[
        audit_main([main / s for s in COPIED], main / 'audit' / 'aerospace_general', sample=0),
        audit_code([main / 'B'], main / 'audit' / 'code', sample=0)])

    known = _known_bodies('A', data_root, main_config) | _bodies(*main.glob('A/test*.jsonl'))
    records = fresh_tests('A', sizes={'test': config['gate_tests']['A']}, seed=config['fresh_test_seed'] + 1,
                          known=known, tag='gate')
    _measure(records, tokenizer, max_length)
    write_jsonl(gate / 'A' / 'test.jsonl', records)
    for skill in ('B', 'general'):  # the gate reads A, B and general; hard splits are only reported (main)
        (gate / skill).mkdir(parents=True, exist_ok=True)
        shutil.copyfile(main / skill / 'test.jsonl', gate / skill / 'test.jsonl')
    gate_result = _finish(gate, role='gate', data_root=data_root,
                          audits=[audit_main([gate / 'A'], gate / 'audit', sample=0)])
    return {'main': main_result, 'gate': gate_result,
            'audit_passed': main_result['audit_passed'] and gate_result['audit_passed']}
