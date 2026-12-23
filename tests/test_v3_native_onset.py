"""Native count masks are window-local. The fixtures model timing, not audio."""
import json
from types import SimpleNamespace

import numpy as np

from research.hybrid_v2.overlap_gating import ONSET_MODE, ONSET_SYSTEM, recover

BASE = [(0., 2., "A"), (2., 4., "B")]
STEP = .016875


def fixture(votes, start=116):
    # Two distinct local slot permutations with sufficient solo anchors.
    edges = np.r_[np.arange(0., 4., STEP), 4.]
    n = len(edges) - 1
    end = start + len(votes)
    a, b = round(edges[start], 9), round(edges[end], 9)
    local = [(0., max(2., b), "x"), (2., 4., "y"), (a, min(2., b), "y")]
    chunks = []
    for k in range(2):
        masks = np.zeros((n, 2), bool)
        masks[:, k] = True
        masks[start:end, 1-k] = [row[k] for row in votes]
        chunks.append(SimpleNamespace(offset=0, masks=masks, weights=np.full(n, 2. if not k else 1.)))
    posterior = np.zeros(n)
    posterior[start:end] = .7
    return local, SimpleNamespace(edges=edges, overlap=posterior, chunks=chunks), a, b


def test_sequential_ab_no_overlap_with_conflicting_single_masks():
    local, act, _, _ = fixture([(0, 0)] * 6)
    # A and B have consecutive turns. Neither window sees simultaneous voices.
    hyp, trace = recover(BASE, local, 4., act, mode=ONSET_MODE)
    assert hyp == BASE and trace["added_s"] == 0.


def test_native_onset_across_primary_change_clips_prefix_only():
    local, act, a, b = fixture([(1, 0)] * 3 + [(1, 1), (1, 0), (1, 0)])
    original, _ = recover(BASE, local, 4., act, mode="joint")
    hyp, trace = recover(BASE, local, 4., act, mode=ONSET_MODE)
    cut = round(act.edges[119], 9)
    assert a < 2. < cut
    assert original == [(0., b, "A"), (a, 4., "B")]
    assert hyp == BASE + [(cut, b, "A")]
    assert trace["onset_runs"] == [dict(start=a, end=b, primary_change=True,
                                        pair=["A", "B"], first_unanimous=cut, refined_start=cut)]
    assert np.isclose(trace["rejected_s"]["disputed_onset"], 3 * STEP)


def test_one_native_frame_interjection_is_preserved():
    local, act, a, b = fixture([(1, 1)], start=64)
    hyp, trace = recover(BASE, local, 4., act, mode=ONSET_MODE)
    assert hyp == sorted(BASE + [(a, b, "B")])
    assert np.isclose(trace["added_s"], STEP)
    assert not trace["onset_runs"][0]["primary_change"]


def test_no_unanimous_anchor_does_not_delete_a_short_reply():
    local, act, a, b = fixture([(1, 0)] * 2, start=64)
    hyp, trace = recover(BASE, local, 4., act, mode=ONSET_MODE)
    assert hyp == sorted(BASE + [(a, b, "B")])
    assert trace["onset_runs"][0]["first_unanimous"] is None


def test_cannot_borrow_anchor_across_quiet_interval():
    local, act, a, b = fixture([(1, 0), (1, 0), (1, 1), (1, 1)], start=64)
    x, y = round(act.edges[65], 9), round(act.edges[67], 9)
    _, trace = recover(BASE, local, 4., act, mode=ONSET_MODE, quiet=[(x, y, "floor")])
    assert trace["added"] == [dict(start=a, end=x, speaker="B"),
                              dict(start=y, end=b, speaker="B")]
    assert [r["first_unanimous"] for r in trace["onset_runs"]] == [None, y]


def test_end_of_a_dissenting_window_leaves_only_one_vote():
    local, act, _, b = fixture([(1, 0)] * 4, start=64)
    act.chunks[1].masks = act.chunks[1].masks[:66]
    act.chunks[1].weights = act.chunks[1].weights[:66]
    cut = round(act.edges[66], 9)
    hyp, trace = recover(BASE, local, 4., act, mode=ONSET_MODE)
    # Agreement here is caused only by the change in coverage.
    assert hyp == sorted(BASE + [(cut, b, "B")])
    assert trace["onset_runs"][0]["first_unanimous"] == cut


def test_pairs_include_joint_and_manual_subset(tmp_path):
    from research.hybrid_v2.metrics import score
    from research.hybrid_v2.robust_replay import write_v3_pairs

    systems = ("v3_joint", ONSET_SYSTEM)
    rows = []
    for corpus in ("ViYT-Diar", "ELAN_review_rev2", "ViMD_noise"):
        for name in ("ablation_s1_o0_f1", "ablation_s1_o1_f1", *systems):
            hyp = BASE + [(1., 1.5, "B")] if name == "v3_joint" else BASE
            rows.append(dict(corpus=corpus, group=corpus, recording=corpus, collar=0.,
                             duration=4., system=name, audio_sha256=corpus,
                             reference_sha256=corpus, **score(BASE, hyp, 4., 0.)))
    write_v3_pairs(rows, systems, tmp_path)
    pairs = json.loads((tmp_path / "v3_paired.json").read_text())
    checks = {r["scope"]: r for r in pairs if r["baseline"] == "v3_joint"}
    assert checks["full"]["n_shared"] == 3 and checks["human"]["n_shared"] == 2
    assert all(r["system"] == ONSET_SYSTEM and r["delta"] == -.125 for r in checks.values())
