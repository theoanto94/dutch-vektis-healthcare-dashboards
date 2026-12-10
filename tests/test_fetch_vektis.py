"""Vektis discovery, download bookkeeping and the unknown-column flow (no network)."""

from __future__ import annotations

import json

import pytest

import fetch_vektis
import vektis_schema

BASE = "/vektisnl-assets/prd/storage/uploads/Docs%20per%20pagina/Open%20Data%20Bestanden"
HTML = f"""
<a href="https://www.vektis.nl{BASE}/Oud/Vektis%20Open%20Databestand%20Zorgverzekeringswet%202011%20-%20postcode3.csv">2011</a>
<a href="https://www.vektis.nl{BASE}/2020/Vektis%20Open%20Databestand%20Zorgverzekeringswet%202020%20-%20postcode3_versie2.csv">2020 v2</a>
<a href="https://www.vektis.nl{BASE}/2020/Vektis%20Open%20Databestand%20Zorgverzekeringswet%202020%20-%20postcode3.csv">2020</a>
<a href="{BASE}/2024/Vektis%20Open%20Databestand%20Zorgverzekeringswet%202024%20-%20postcode3.csv">2024</a>
<a href="{BASE}/2024/Vektis%20Open%20Databestand%20Zorgverzekeringswet%202024%20-%20gemeente.csv">gemeente</a>
"""

HEADER = "geslacht;leeftijdsklasse;postcode_3;aantal_bsn;aantal_verzekerdejaren;kosten_farmacie\n"


def _fake_downloader(body: str):
    calls = []

    def download(url, dest):
        calls.append(url)
        dest.write_text(body)
    download.calls = calls
    return download


class TestDiscovery:
    def test_years_versions_and_absolute_urls(self):
        links = fetch_vektis.parse_links(HTML)
        assert sorted(links) == [2011, 2020, 2024]
        assert links[2020].endswith("postcode3_versie2.csv")      # newest version wins
        assert links[2024].startswith("https://www.vektis.nl/")   # relative link resolved
        assert all("gemeente" not in u for u in links.values())


class TestSync:
    def test_downloads_missing_then_nothing(self, tmp_path):
        links = fetch_vektis.parse_links(HTML)
        dl = _fake_downloader(HEADER + "V;1;101;1;1;1\n")
        assert fetch_vektis.sync(tmp_path, links, dl, min_bytes=1) == [2011, 2020, 2024]
        assert (tmp_path / "2024_postcode3.csv").exists()
        manifest = fetch_vektis.load_manifest(tmp_path)
        assert manifest["2020"]["url"] == links[2020]
        assert fetch_vektis.sync(tmp_path, links, dl, min_bytes=1) == []
        assert len(dl.calls) == 3

    def test_new_version_replaces_file_and_stale_translation(self, tmp_path):
        links = {2020: "https://x/2020 - postcode3.csv"}
        dl = _fake_downloader(HEADER + "V;1;101;1;1;1\n")
        fetch_vektis.sync(tmp_path, links, dl, min_bytes=1)
        (tmp_path / "2020_postcode3_en.csv").write_text("old")
        links = {2020: "https://x/2020 - postcode3_versie2.csv"}
        assert fetch_vektis.sync(tmp_path, links, dl, min_bytes=1) == [2020]
        assert not (tmp_path / "2020_postcode3_en.csv").exists()

    def test_hand_placed_file_is_adopted(self, tmp_path):
        (tmp_path / "2011_postcode3.csv").write_text(HEADER)
        dl = _fake_downloader("unused")
        assert fetch_vektis.sync(tmp_path, {2011: "https://x/a.csv"}, dl, min_bytes=1) == []
        assert fetch_vektis.load_manifest(tmp_path)["2011"]["adopted"] is True
        assert dl.calls == []

    def test_invalid_download_is_rejected_and_cleaned(self, tmp_path):
        dl = _fake_downloader("<html>error page</html>")
        with pytest.raises(ValueError, match="unexpected header"):
            fetch_vektis.sync(tmp_path, {2024: "https://x/a.csv"}, dl, min_bytes=1)
        assert not (tmp_path / "2024_postcode3.csv").exists()
        assert not list((tmp_path / ".download").glob("*"))


class TestUnknownColumns:
    @pytest.fixture
    def decisions(self, tmp_path, monkeypatch):
        path = tmp_path / "column_translations.json"
        monkeypatch.setattr(vektis_schema, "TRANSLATIONS_PATH", path)
        return path

    def test_detects_new_header(self, tmp_path, decisions):
        f = tmp_path / "2025_postcode3.csv"
        f.write_text(HEADER.strip() + ";kosten_jeugdzorg\nV;1;101;1;1;1;5\n")
        assert list(fetch_vektis.check_headers([f])) == ["kosten_jeugdzorg"]

    def test_non_interactive_run_stops_with_list(self, tmp_path, decisions):
        f = tmp_path / "2025_postcode3.csv"
        with pytest.raises(SystemExit, match="kosten_jeugdzorg"):
            fetch_vektis.resolve_unknown({"kosten_jeugdzorg": [f]}, interactive=False)

    def test_decisions_flow_into_schema(self, tmp_path, decisions):
        vektis_schema.save_decision("kosten_jeugdzorg", {
            "action": "new_category", "english": "costs_youth_care", "label": "Youth care"})
        vektis_schema.save_decision("kosten_ggz_nieuw", {
            "action": "mental_health_component", "english": "costs_new_mental_health"})
        vektis_schema.save_decision("kosten_farmacie_x", {
            "action": "map", "english": "costs_pharmacy"})
        vektis_schema.save_decision("kosten_onbekend", {"action": "drop"})

        assert json.loads(decisions.read_text())["kosten_onbekend"] == {"action": "drop"}
        tmap = vektis_schema.translation_map()
        assert tmap["kosten_farmacie_x"] == "costs_pharmacy"
        assert "kosten_onbekend" not in tmap and "kosten_onbekend" in vektis_schema.known_keys()
        cats = vektis_schema.cost_categories()
        assert cats[-2] == ("costs_youth_care", "Youth care") and cats[-1][0] == "costs_other"
        assert "costs_new_mental_health" in vektis_schema.mental_health_components()
        assert "costs_new_mental_health" in vektis_schema.stored_raw_columns()

        f = tmp_path / "2025_postcode3.csv"
        f.write_text(HEADER.strip() + ";kosten_jeugdzorg;kosten_onbekend\n")
        assert fetch_vektis.check_headers([f]) == {}

    def test_invalid_decision_rejected(self, decisions):
        with pytest.raises(ValueError):
            vektis_schema.save_decision("x", {"action": "new_category", "english": "youth"})


class TestCpi:
    def test_existing_coverage_needs_no_fetch(self, tmp_path, monkeypatch):
        path = tmp_path / "cpi.csv"
        path.write_text('"h"\n"060000 Health";"2020";104,51;107,99;1,9;1,9\n'
                        '"060000 Health";"2021";105,4;108,9;0,9;0,8\n', encoding="utf-8-sig")
        monkeypatch.setattr(fetch_vektis, "fetch_cbs_cpi", lambda: pytest.fail("fetched"))
        assert fetch_vektis.ensure_cpi([2020, 2021], path) is False

    def test_missing_year_is_fetched_and_written(self, tmp_path, monkeypatch):
        path = tmp_path / "cpi.csv"
        rows = [{"Periods": f"{y}JJ00", "CPI_1": 100.0 + y - 2020, "DerivedCPI_2": 101.0,
                 "YearOnYearChangeCPI_5": 1.0, "YearOnYearChangeDerivedCPI_6": 1.0}
                for y in (2020, 2021, 2022)]
        monkeypatch.setattr(fetch_vektis, "fetch_cbs_cpi", lambda: rows)
        assert fetch_vektis.ensure_cpi([2021, 2022], path) is True
        assert fetch_vektis._read_cpi(path)[2022] == (102.0, 101.0)
