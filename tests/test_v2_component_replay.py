import json
from copy import deepcopy

import pytest

from research.hybrid_v2.adaptive_replay import evaluate
from research.hybrid_v2.robust_replay import write_component_pairs
from research.hybrid_v2.robust_turns import COMPONENT_SYSTEMS


def scored():
    rows = []
    ref = [(0., 2., 'a'), (1., 3., 'b')]
    for i in range(2):
        item = dict(key=f'clip{i}', dataset='synthetic_clean', group=f'g{i}', split='test', duration=3.)
        for collar in (0., .25):
            for name in COMPONENT_SYSTEMS:
                hyp = ref if '_o1_' in name else [(0., 3., 'x')]
                rows.append(dict(evaluate(item, ref, hyp, collar, name),
                                 audio_sha256=str(i)*64, reference_sha256='a'*64))
    return rows


def test_component_pairs_cover_twelve_single_bit_edges(tmp_path):
    write_component_pairs(scored(), tmp_path)
    rows = json.loads((tmp_path / 'component_pairs.json').read_text())
    assert len(rows) == 12 * 4 * 2
    for scope, corpus in {(r['scope'], r['corpus']) for r in rows}:
        for collar in (0., .25):
            group = [r for r in rows if (r['scope'], r['corpus'], r['collar']) == (scope, corpus, collar)]
            assert len(group) == 12
            assert all(r['n_shared'] == 2 and r['ci_low'] is None for r in group)
            assert all(r['n_groups'] == (1 if scope == 'collapse_clean_donors' else 2) for r in group)
            for r in group:
                a = r['baseline'].split('_')[1:]
                b = r['system'].split('_')[1:]
                assert sum(x != y for x, y in zip(a, b)) == 1
                assert r['delta_micro_der'] == pytest.approx(r['delta'])
                assert r['delta_micro_der'] < 0 if r['factor'] == 'o' else r['delta_micro_der'] == 0
    details = json.loads((tmp_path / 'component_paired_deltas.json').read_text())
    assert len(details) == 12 * 2 * 2


@pytest.mark.parametrize('bad', ['missing', 'duplicate', 'audio_sha256', 'reference_sha256', 'group', 'duration'])
def test_component_pairs_reject_mismatched_inputs(tmp_path, bad):
    rows = deepcopy(scored())
    if bad == 'missing':
        rows.pop()
    elif bad == 'duplicate':
        rows.append(rows[0])
    elif bad == 'duration':
        rows[-1][bad] = 4.
    else:
        rows[-1][bad] = 'different'
    with pytest.raises(ValueError):
        write_component_pairs(rows, tmp_path)


@pytest.mark.parametrize('enabled', [False, True])
def test_run_writes_complete_real_scored_reports_from_fixed_predictions(tmp_path, monkeypatch, enabled):
    from hashlib import sha256
    from types import SimpleNamespace
    from research.hybrid_v2 import robust_replay as replay
    from research.hybrid_v2.assets import rttm

    root = tmp_path / 'root'
    prior_dir = root / 'interaction' / 'ft10'
    prior_dir.mkdir(parents=True)
    output = tmp_path / 'out'
    output.mkdir()
    reference = [(0., 2., 'a'), (1., 3., 'b')]
    path = tmp_path / 'clip.rttm'
    text = rttm(reference, 'clip')
    path.write_bytes(text.encode('utf-8'))
    item = dict(key='clip', dataset='synthetic_clean', group='group', split='test', duration=3.,
                audio_sha256='0'*64, reference_sha256=sha256(text.encode()).hexdigest(),
                reference=str(path))
    priors = [evaluate(item, reference, reference, c, 'refine_agreement') for c in (0., .25)]
    (prior_dir / 'per_recording.json').write_text(json.dumps(priors))
    monkeypatch.setattr(replay, 'inputs', lambda args, label: ({'config': {'collars': [0., .25]}}, [item], {}))

    def fixed(root, rows, locations, label, *, component_ablation=False):
        assert component_ablation is enabled
        systems = replay.SYSTEMS + COMPONENT_SYSTEMS if enabled else replay.SYSTEMS
        yield 'clip', {s: list(reference) for s in systems}, {'fixture_only': True}

    monkeypatch.setattr(replay, 'replay', fixed)
    replay.run(SimpleNamespace(root=root, output=output, component_ablation=enabled), 'ft10')
    result = output / 'ft10'
    rows = json.loads((result / 'aggregate.json').read_text())
    assert {r['system'] for r in rows} == set(replay.SYSTEMS + COMPONENT_SYSTEMS if enabled else replay.SYSTEMS)
    assert all(r['micro_der'] == 0 for r in rows)
    assert (result / 'component_pairs.json').exists() is enabled
    assert list(result.glob('*.html'))
    assert (result / 'der.png').exists()
