"""The generated aggregation SQL on a tiny synthetic Vektis file."""

from __future__ import annotations

import duckdb
import pytest

import preprocessing
import vektis_schema

RAW = (
    "geslacht;leeftijdsklasse;postcode_3;aantal_bsn;aantal_verzekerdejaren;"
    "kosten_farmacie;kosten_consulten_ggz;kosten_innovatiegelden_ggz;kosten_jeugdzorg\n"
    ";;;448141;255464.26;999;999;999;999\n"           # unknown-person row: dropped
    "V; 12;901;15;15;100;10;1;7\n"
    "V; 13;901;5;5;50;0;0;3\n"
    "M;90+;901;2;1.5;20;5;0;0\n"
)


@pytest.fixture
def con(tmp_path, monkeypatch):
    monkeypatch.setattr(vektis_schema, "TRANSLATIONS_PATH", tmp_path / "decisions.json")
    vektis_schema.save_decision("kosten_jeugdzorg", {
        "action": "new_category", "english": "costs_youth_care", "label": "Youth care"})
    raw = tmp_path / "2024_postcode3.csv"
    raw.write_text(RAW)
    preprocessing.translate_headers(str(raw))
    c = duckdb.connect(str(tmp_path / "t.db"))
    preprocessing._load_claims(c, str(tmp_path / "2024_postcode3_en.csv"))
    yield c
    c.close()


def _cpi(con, years):
    con.execute("CREATE OR REPLACE TABLE cpi (year INTEGER, cpi_2020_base DOUBLE)")
    for y in years:
        con.execute("INSERT INTO cpi VALUES (?, 200.0)", [y])   # halves every cost


def test_aggregate_with_new_category(con):
    _cpi(con, [2024])
    preprocessing._clean_claims(con)
    preprocessing._aggregate_claims(con)
    rows = con.execute("""
        SELECT age_group, number_of_insured, costs_pharmacy_real, costs_youth_care_real,
               costs_mental_health_total_real, costs_mental_health_consultations_real,
               costs_dental_care_real
        FROM claims ORDER BY age_group""").fetchall()
    assert rows == [
        ("10-14", 20, 75.0, 5.0, 5.5, 5.0, None),   # 12 and 13 pool; absent column -> NULL
        ("90+", 2, 10.0, 0.0, 2.5, 2.5, None),
    ]
    cols = {r[0] for r in con.execute("DESCRIBE claims").fetchall()}
    assert set(vektis_schema.COST_COLUMNS) - {"costs_youth_care_real"} <= cols


def test_missing_cpi_year_fails_loudly(con):
    _cpi(con, [2023])
    with pytest.raises(SystemExit, match="2024"):
        preprocessing._aggregate_claims(con)
