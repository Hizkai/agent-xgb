"""Tests for the compact semantic block ``sem_`` (C3 Round 2) — synthetic frames only."""

from __future__ import annotations

import datetime as dt
import sys
from pathlib import Path

import numpy as np
import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from experiments.campaign import semantics_v2 as sv  # noqa: E402
from experiments.campaign import semantics_v2_block as SB  # noqa: E402

T0 = dt.datetime(2010, 1, 1, 9, 0, 0)


def _ev(rows):
    """rows: (user, day_offset, hour, host, path)."""
    return pl.DataFrame({
        "sample_id": [r[0] for r in rows],
        "ts": [T0 + dt.timedelta(days=r[1], hours=r[2] - 9) for r in rows],
        "host": [r[3] for r in rows],
        "path": [r[4] for r in rows],
    })


FILLER = "/King_Arthur/arthurian/fpvraprsvpgvbagrknfubyqrzpneqtnzr1213765539.htm"


def test_columns_and_groups():
    assert len(SB.SEM_COLUMNS) == 15
    assert set(SB.SEM_COLUMNS) == {*SB.G_SCEN, *SB.G_JOB, *SB.G_REMOTE}
    assert all(c.startswith("sem_") for c in SB.SEM_COLUMNS)


def test_no_hit_encoding_and_positions():
    ev = _ev([
        ("U0", 0, 9, "example.com", FILLER),
        ("U0", 10, 9, "example.com", FILLER),
        ("U0", 20, 9, "example.com", FILLER),
        # job page only in the last quarter of the window, at night, on an employer host
        ("U0", 18, 2, "lockheedmartin.com", "/WboUhagvat1636367808.htm"),
        ("U1", 0, 9, "example.com", FILLER),
        ("U1", 5, 9, "gotomeeting.com", FILLER),
    ])
    df = SB.sem_features(ev)
    assert df.loc["U1", "sem_leak_hit"] == 0 and df.loc["U1", "sem_job_hit"] == 0
    for c in [*SB.G_SCEN, *SB.G_JOB]:                    # U1 has no scenario / job hit
        assert df.loc["U1", c] == 0 if c.endswith("_hit") else np.isnan(df.loc["U1", c]), c
    for c in SB.G_REMOTE:                                # U0 has no remote hit
        assert np.isnan(df.loc["U0", c]), c
    assert df.loc["U0", "sem_job_hit"] == 1 and df.loc["U0", "sem_scenario_hit"] == 1
    assert df.loc["U0", "sem_leak_hit"] == 0
    # window = day 0 09:00 .. day 20 09:00 (20 days); the job hit is at day 18 02:00 = 17 d 17 h in
    pos = (17 + 17 / 24) / 20
    assert abs(df.loc["U0", "sem_job_first_pos"] - pos) < 1e-6
    assert abs(df.loc["U0", "sem_job_last_pos"] - pos) < 1e-6
    assert df.loc["U0", "sem_job_span_frac"] == 0
    assert df.loc["U0", "sem_job_lastq_share"] == 1.0
    assert df.loc["U0", "sem_scenario_night_frac"] == 1.0
    assert df.loc["U0", "sem_job_employer_share"] == 0.25 and df.loc["U0", "sem_job_board_share"] == 0.0
    assert abs(df.loc["U0", "sem_job_per_active_day"] - 0.25) < 1e-6     # 1 job event / 4 active days
    assert df.loc["U1", "sem_remote_share"] == 0.5
    assert df.loc["U1", "sem_remote_per_active_day"] == 0.5


def test_scenario_pages_are_host_agnostic():
    ev = _ev([
        ("U0", 0, 9, "www.wellresearchedreviews.com", "/x/y/NNXrlybttre316167347.html"),
        ("U0", 1, 9, "mirror.example", "/Julian_Assange/assange/The_Real_Story_About_DTAA/Gur_Erny_Fgbel_Nobhg_QGNN1.php"),
        ("U1", 0, 9, "www.refog.com", "/free-keylogger/Climate_of_Utah/dryest/NNXrlybttre757488686.php"),
        ("U2", 0, 9, "monster.com", "/hotjobs/WboUhagvat752138490.php"),
        ("U3", 0, 9, "example.com", FILLER),
    ])
    df = SB.sem_features(ev)
    assert df.loc["U0", "sem_keylogger_hit"] == 1 and df.loc["U0", "sem_leak_hit"] == 1
    assert df.loc["U1", "sem_keylogger_hit"] == 1
    assert df.loc["U2", "sem_job_hit"] == 1 and df.loc["U2", "sem_job_board_share"] == 1.0
    assert df.loc["U3", "sem_scenario_hit"] == 0


def test_no_oot_derived_keywords_in_matchers():
    """PROTOCOL_V2 §3.5.4: no rule element may come from oot URLs (Round-2 correction)."""
    for p in sv.PATH_PREDICATES:
        for m in p.matchers:
            assert "computer-monitoring" not in str(m["expr"]) and "employee-monitoring" not in str(m["expr"])
    assert "/computer-monitoring/" not in "".join(
        a for p in sv.PATH_PREDICATES for a in p.anchors.get("pos", []))


def test_single_event_user_is_safe():
    df = SB.sem_features(_ev([("U0", 0, 9, "example.com", FILLER)]))
    assert df.shape == (1, 15)
