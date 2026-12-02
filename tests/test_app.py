"""Headless test of the Streamlit page on synthetic data."""

from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

from fake_data import write_dataset  # noqa: E402
from flatten import flatten  # noqa: E402

streamlit_testing = pytest.importorskip("streamlit.testing.v1")


@pytest.fixture(scope="module")
def app_data(tmp_path_factory):
    d = tmp_path_factory.mktemp("appdata")
    write_dataset(d, n_matches=8_000, seed=5)
    flatten(d)
    return d


def run_app(app_data):
    os.environ["LOL_DRAFT_DATA"] = str(app_data)
    os.chdir(ROOT)
    at = streamlit_testing.AppTest.from_file(str(ROOT / "app.py"), default_timeout=120)
    at.run()
    return at


def test_blind_pick(app_data):
    at = run_app(app_data)
    assert not at.exception, at.exception
    assert len(at.dataframe) == 1
    df = at.dataframe[0].value
    assert len(df) >= 5 and "Champion" in df.columns


def test_draft_with_ally_and_enemy(app_data):
    at = run_app(app_data)
    at.multiselect(key="patches").set_value(["26.23", "26.22"])  # all 8,000 matches
    at.radio(key="role").set_value("MID")
    at.selectbox(key="ally_JUNGLE").set_value("JarvanIV")
    at.selectbox(key="enemy_0").set_value("Yasuo")
    at.selectbox(key="enemy_role_0").set_value("MID")
    at.run()
    assert not at.exception, at.exception
    top2 = set(at.dataframe[0].value["Champion"].head(2))
    assert top2 == {"Ahri", "Orianna"}


def test_pool_and_bans(app_data):
    at = run_app(app_data)
    at.multiselect(key="pool").set_value(["Orianna", "Ahri", "Syndra"])
    at.multiselect(key="bans").set_value(["Ahri"])
    at.run()
    assert not at.exception, at.exception
    assert set(at.dataframe[0].value["Champion"]) == {"Orianna", "Syndra"}


def test_duplicate_pick_is_rejected(app_data):
    at = run_app(app_data)
    at.selectbox(key="ally_JUNGLE").set_value("JarvanIV")
    at.selectbox(key="enemy_0").set_value("JarvanIV")
    at.run()
    assert any("twice" in e.value for e in at.error)


def test_both_ranks_shown(app_data):
    at = run_app(app_data)
    at.multiselect(key="patches").set_value(["26.23", "26.22"])
    at.run()
    df = at.dataframe[0].value
    assert {"#", "Safe #"} <= set(df.columns)
    assert list(df["#"]) == sorted(df["#"])  # default sort: best guess
    at.radio(key="sort_by").set_value("Safe")
    at.run()
    df = at.dataframe[0].value
    assert list(df["Safe #"]) == sorted(df["Safe #"])


def test_my_pool_filters_and_columns(app_data):
    import json
    me = app_data / "me"
    me.mkdir(exist_ok=True)
    (me / "profile_euw1.json").write_text(json.dumps({
        "riot_id": "Me#EUW", "puuid": "x", "platform": "euw1", "fetched_at": "2026-11-30T00:00:00+00:00",
        "games_read": 20,
        "champions": [{"champion": "Orianna", "role": "MID", "games": 12, "wins": 7, "last_played": 0},
                      {"champion": "Syndra", "role": "MID", "games": 3, "wins": 1, "last_played": 0},
                      {"champion": "Jinx", "role": "BOT", "games": 5, "wins": 2, "last_played": 0}],
        "mastery": {"Orianna": 152000},
    }))
    try:
        at = run_app(app_data)
        at.radio(key="role").set_value("MID")
        at.run()
        assert not at.exception, at.exception
        df = at.dataframe[0].value
        assert set(df["Champion"]) == {"Orianna", "Syndra"}
        assert {"You", "Mastery"} <= set(df.columns)
        assert int(df.loc[df["Champion"] == "Orianna", "You"].iloc[0]) == 12
        at.toggle(key="only_mine").set_value(False)
        at.run()
        assert len(at.dataframe[0].value) > 2
    finally:
        (me / "profile_euw1.json").unlink()


def test_page_uses_v2_when_tuning_says_so(app_data):
    import json
    models = app_data / "models"
    models.mkdir(exist_ok=True)
    (models / "v2.json").write_text(json.dumps({"use_v2": True, "params": {
        "penalty": "l2", "C": 0.003, "scale_synergy": 2.0, "scale_matchup": 2.0}}))
    try:
        at = run_app(app_data)
        at.run()
        assert not at.exception, at.exception
        assert any("v2 (joint model)" in c.value for c in at.sidebar.caption)
        assert len(at.dataframe[0].value) >= 5
    finally:
        (models / "v2.json").unlink()
