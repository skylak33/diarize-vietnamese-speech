"""Synthetic dashboard fixtures. No audio, browser or model dependencies."""
from base64 import b64encode
from hashlib import sha256
import re

import pytest

from research.hybrid_v2.comparison_report import write_report


def _sample(corpus="ALL", collar=.25):
    fields = dict(corpus=corpus, collar=collar, n=5, n_groups=5, ref_s=100.,
                  duration=110., scored_s=98., uem_s=102., overlap_ref_s=18.,
                  speaker_error=.02, fa=.03, jer=.17, count_accuracy=.8, count_mae=.2)
    rows = [dict(fields, system="ref", micro_der=.1, miss=.05),
            dict(fields, system="alt", micro_der=.12, miss=.07)]
    pair = dict(corpus=corpus, collar=collar, baseline="ref", system="alt", delta=.02,
                n_baseline=5, n_candidate=5, n_shared=5, n_groups=5, ci_low=None, ci_high=None,
                improved=1, degraded=4, tied=0, worst_recording="private-name")
    return rows, pair


def _read(folder):
    return (folder / "report.html").read_text(encoding="utf-8")


def test_report_contains_both_collars_and_sources(tmp_path):
    aggregate, paired = [], []
    for c in ("ViNatural", "ALL"):
        for t in (0., .25):
            rows, pair = _sample(c, t)
            if c == "ALL":
                pair.update(n_groups=8, n_baseline=8, n_candidate=8, n_shared=8,
                            ci_low=-.01, ci_high=.04, tied=3)
                for row in rows:
                    row.update(n=8, n_groups=8)
            aggregate.extend(rows)
            paired.append(pair)
    write_report(tmp_path, aggregate, paired, {"ref": "Наша система", "alt": "Гость"}, "Быстрый")
    page = _read(tmp_path)
    assert page.count("<article ") == 4
    assert page.index("Все корпуса · collar 0,25 с") < page.index("ViNatural · collar 0 с")
    assert "Опорная система" in page and "Наша система" in page and "Быстрый" in page
    assert "12,000%" in page and ">+2,000<" in page and "[−1,000 … +4,000]" in page
    assert ">—<" in page and "private-name" not in page
    script = re.search(r"<script>(.*?)</script>", page, re.S).group(1)
    assert "'sha256-" + b64encode(sha256(script.encode()).digest()).decode() + "'" in page


def test_no_executable_labels_or_external_dependencies(tmp_path):
    bad = '</script><img src=x onerror="oops()">'
    rows, pair = _sample(bad)
    write_report(tmp_path, rows, [pair], {"alt": bad}, bad)
    text = _read(tmp_path)
    assert bad not in text and "&lt;/script&gt;" in text
    assert text.count("<script") == 1 and "default-src 'none'" in text
    assert "http:" not in text and "https:" not in text


@pytest.mark.parametrize("change", ["missing", "partial", "reference", "count"])
def test_unpaired_results_cannot_appear_on_shared_chart(tmp_path, change):
    rows, pair = _sample()
    if change == "partial":
        pair["n_shared"] -= 1
    if change == "reference":
        rows[0]["ref_s"] += 1
    if change == "count":
        rows[0]["n"] -= 1
    write_report(tmp_path, rows, [] if change == "missing" else [pair], {}, "Проверка")
    text = _read(tmp_path)
    assert "сравнение для этого набора скрыто" in text
    assert "<table>" not in text and 'class="chart"' not in text


def test_single_system_with_zero_or_missing_der(tmp_path):
    rows, _ = _sample()
    for value in (0., None):
        rows[0].update(micro_der=value, miss=value, speaker_error=value, fa=value)
        write_report(tmp_path, rows[:1], [], {}, "Проверка")
        text = _read(tmp_path)
        assert "Парное сравнение" not in text
        assert ('class="value">0,000%<' if value == 0 else 'class="value">—<') in text


def test_empty_and_duplicate_rows_fail_closed(tmp_path):
    rows, _ = _sample()
    with pytest.raises(ValueError):
        write_report(tmp_path, [], [], {}, "Проверка")
    with pytest.raises(ValueError):
        write_report(tmp_path, [rows[0], rows[0]], [], {}, "Проверка")
    assert not (tmp_path / "report.html").exists()
