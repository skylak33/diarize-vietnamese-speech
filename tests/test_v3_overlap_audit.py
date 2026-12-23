from research.hybrid_v2.v3_overlap_audit import overlap_changes


def test_equal_net_changes_can_hide_lost_and_new_overlap():
    ref = [(0., 4., "a"), (0., 2., "b")]
    before = [(0., 4., "x"), (0., 1., "y"), (2., 3., "y")]
    after = [(0., 4., "x"), (1., 2., "y"), (3., 4., "y")]
    assert overlap_changes(ref, before, after, 4.) == {
        "tp_lost_s": 1., "tp_gained_s": 1., "fp_removed_s": 1., "fp_added_s": 1.}


def test_only_count_distinct_speakers_and_clip_to_uem():
    ref = [(0., 4., "a"), (0., 2., "b"), (0., 2., "c")]
    before = [(0., 4., "x"), (0., 4., "x")]
    after = before + [(0., 4., "y"), (0., 4., "z")]
    assert overlap_changes(ref, before, after, 4., [(.25, .75), (3., 3.25)]) == {
        "tp_lost_s": 0., "tp_gained_s": .5, "fp_removed_s": 0., "fp_added_s": .25}
