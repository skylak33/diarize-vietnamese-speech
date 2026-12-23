"""Check paired archive controls without accessing private manifests."""
import pytest

from research.hybrid_v2.tables import ARCHIVE, compare


def test_pooled_speaker_seconds_and_archive_intersection():
    saved = {}
    rows = []
    for mode, candidate in ARCHIVE.values():
        for key, seconds in [("one", 10), ("two", 90), ("unmatched", 30)]:
            if key != "unmatched":
                saved[mode, key] = dict(duration=seconds, dataset="sample", DER="20")
            der = 0.1 if key == "one" else 0.3
            rows.append(dict(corpus="sample", group=key, recording=key, collar=.25,
                             system=candidate, der=der, der_s=der * seconds, ref_s=seconds))
    paired, deltas = compare(rows, saved)
    assert len(deltas) == 2 * len(ARCHIVE)
    for result in paired:
        assert result["n"] == 2 and result["ci_low"] is None
        assert result["v1_der"] == pytest.approx(.2)
        assert result["delta"] == pytest.approx(.08)
    saved["frozen", "two"]["duration"] = 80
    with pytest.raises(ValueError, match="support"):
        compare(rows, saved)
