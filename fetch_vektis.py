"""Find, download and check the yearly Vektis postcode3 files.

The Vektis open-data page links one postcode3 CSV per year. ``sync`` downloads
every year that is missing from ``data/`` (all of them on a fresh clone) and
re-downloads a year when Vektis publishes a corrected version (``_versieN``).
What was fetched is recorded in ``data/vektis_manifest.json``.

``check_headers`` compares every raw header with ``vektis_schema``; columns it
does not know are put to the user by ``resolve_unknown`` and the answer is
stored in ``data/column_translations.json``. ``ensure_cpi`` extends the CBS
health CPI when a Vektis year is not covered yet.

    uv run python fetch_vektis.py               # download new years, check headers
    uv run python fetch_vektis.py --dry-run     # list what the site offers
    uv run python fetch_vektis.py --cpi         # only refresh the CPI file
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import difflib
import hashlib
import json
import os
import re
import sys
import urllib.parse
import urllib.request
from collections.abc import Callable, Iterable
from pathlib import Path

import vektis_schema

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
MANIFEST_NAME = "vektis_manifest.json"
CPI_PATH = DATA_DIR / "cpi_price_index_health_cbs.csv"

OPEN_DATA_URL = "https://www.vektis.nl/open-data"
USER_AGENT = "Mozilla/5.0 (compatible; vektis-open-data-updater)"

EXPECTED_HEADER_START = "geslacht;leeftijdsklasse;postcode_3"
MIN_BYTES = 1_000_000

# Year, and the optional corrected-version number, from a decoded file name
# such as "Vektis Open Databestand Zorgverzekeringswet 2020 - postcode3_versie2.csv".
_FILE_RE = re.compile(
    r"(?P<year>(?:19|20)\d{2})\s*-\s*postcode3(?:[ _-]*versie[ _-]*(?P<ver>\d+))?\.csv$",
    re.IGNORECASE,
)
_HREF_RE = re.compile(r"""href\s*=\s*["']([^"']+\.csv)["']""", re.IGNORECASE)

# CBS StatLine "Consumer prices; price index 2015=100" by expenditure category.
CBS_CPI_URL = "https://opendata.cbs.nl/ODataApi/odata/83131ENG/TypedDataSet"
CBS_HEALTH_KEY = "CPI060000"
CPI_HEADER = ['Expenditure categories', 'Periods', 'CPI', 'Derived CPI',
              'Year-on-year change CPI (%)', 'Year-on-year change Derived CPI (%)']


# Discovery

def _rel(path: Path) -> str:
    try:
        return str(path.relative_to(ROOT))
    except ValueError:
        return str(path)


def _get(url: str, timeout: int = 60) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read()


def parse_links(html: str, base_url: str = OPEN_DATA_URL) -> dict[int, str]:
    """Year -> absolute URL of its postcode3 CSV, newest version per year."""
    best: dict[int, tuple[int, str]] = {}
    for href in _HREF_RE.findall(html):
        name = urllib.parse.unquote(href).rsplit("/", 1)[-1]
        m = _FILE_RE.search(name)
        if not m:
            continue
        year, ver = int(m.group("year")), int(m.group("ver") or 1)
        url = urllib.parse.urljoin(base_url, href)
        if year not in best or ver > best[year][0]:
            best[year] = (ver, url)
    return {y: u for y, (_, u) in sorted(best.items())}


def discover(page_url: str = OPEN_DATA_URL) -> dict[int, str]:
    """Scrape the Vektis open-data page for the yearly postcode3 files."""
    links = parse_links(_get(page_url).decode("utf-8", errors="replace"), page_url)
    if not links:
        raise SystemExit(
            f"Found no postcode3 files on {page_url}; the page layout may have changed.")
    return links


# Download

def raw_path(year: int, data_dir: Path = DATA_DIR) -> Path:
    """Where the raw Dutch-header file of *year* lives."""
    return data_dir / f"{year}_postcode3.csv"


def load_manifest(data_dir: Path = DATA_DIR) -> dict[str, dict]:
    """Year (as a string) -> record of the file downloaded for it."""
    path = data_dir / MANIFEST_NAME
    return json.loads(path.read_text()) if path.exists() else {}


def _save_manifest(manifest: dict, data_dir: Path) -> None:
    path = data_dir / MANIFEST_NAME
    path.write_text(json.dumps(dict(sorted(manifest.items())), indent=2) + "\n")


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def validate_file(path: Path, min_bytes: int = MIN_BYTES) -> None:
    """Raise if *path* does not look like a Vektis postcode3 CSV."""
    size = path.stat().st_size
    if size < min_bytes:
        raise ValueError(f"{path.name}: only {size:,} bytes, expected a full Vektis file")
    with path.open("r", encoding="utf-8", errors="replace") as f:
        header = f.readline().lstrip("﻿").strip().lower()
    if not header.startswith(EXPECTED_HEADER_START):
        raise ValueError(f"{path.name}: unexpected header {header[:80]!r}")


def _download(url: str, dest: Path) -> None:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=300) as resp, dest.open("wb") as out:
        for chunk in iter(lambda: resp.read(1 << 20), b""):
            out.write(chunk)


def sync(
    data_dir: Path = DATA_DIR,
    links: dict[int, str] | None = None,
    downloader: Callable[[str, Path], None] = _download,
    min_bytes: int = MIN_BYTES,
) -> list[int]:
    """Download every year that is missing or has a newer version online.

    A file already in ``data/`` that the manifest does not know (placed there
    by hand) is adopted as-is rather than downloaded again. Returns the years
    that were (re)downloaded.
    """
    links = discover() if links is None else links
    manifest = load_manifest(data_dir)
    tmp_dir = data_dir / ".download"
    changed: list[int] = []

    for year, url in links.items():
        dest = raw_path(year, data_dir)
        rec = manifest.get(str(year))
        if dest.exists() and rec is None:
            manifest[str(year)] = {"url": None, "sha256": _sha256(dest),
                                   "bytes": dest.stat().st_size, "adopted": True}
            print(f"  {year}: using the existing {dest.name}")
            continue
        if dest.exists() and (rec.get("url") == url or rec.get("adopted")):
            continue

        reason = "new version" if dest.exists() else "new year"
        print(f"  {year}: downloading ({reason}) ...", flush=True)
        tmp_dir.mkdir(parents=True, exist_ok=True)
        part = tmp_dir / f"{year}_postcode3.csv.part"
        try:
            downloader(url, part)
            validate_file(part, min_bytes)
        except Exception:
            part.unlink(missing_ok=True)
            raise
        os.replace(part, dest)
        # A translated copy of the old file would otherwise be built from.
        (data_dir / f"{year}_postcode3_en.csv").unlink(missing_ok=True)
        manifest[str(year)] = {
            "url": url, "sha256": _sha256(dest), "bytes": dest.stat().st_size,
            "downloaded_at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        }
        _save_manifest(manifest, data_dir)
        changed.append(year)

    _save_manifest(manifest, data_dir)
    if tmp_dir.exists() and not any(tmp_dir.iterdir()):
        tmp_dir.rmdir()
    return changed


# Header check

def raw_files(data_dir: Path = DATA_DIR) -> list[Path]:
    """All raw yearly files, oldest first."""
    return sorted(p for p in data_dir.glob("*_postcode3.csv")
                  if re.fullmatch(r"\d{4}_postcode3\.csv", p.name))


def _header(path: Path) -> list[str]:
    with path.open("r", encoding="utf-8", errors="replace") as f:
        return f.readline().lstrip("﻿").rstrip("\r\n").split(";")


def check_headers(paths: Iterable[Path]) -> dict[str, list[Path]]:
    """Unknown Dutch header (lower case) -> files it appears in."""
    known = vektis_schema.known_keys()
    unknown: dict[str, list[Path]] = {}
    for path in paths:
        for field in _header(path):
            key = field.strip().lower()
            if key and key not in known:
                unknown.setdefault(key, []).append(path)
    return unknown


def _column_total(path: Path, key: str) -> float | None:
    """National sum of one raw column over rows that carry a postcode."""
    total = 0.0
    with path.open("r", encoding="utf-8", errors="replace", newline="") as f:
        reader = csv.reader(f, delimiter=";")
        head = [h.lstrip("﻿").strip().lower() for h in next(reader)]
        if key not in head:
            return None
        i, pc = head.index(key), head.index("postcode_3")
        for row in reader:
            if len(row) > i and row[pc].strip():
                try:
                    total += float(row[i] or 0)
                except ValueError:
                    return None
    return total


def _ask(prompt: str, valid: Iterable[str] | None = None) -> str:
    valid = list(valid) if valid is not None else None
    while True:
        ans = input(prompt).strip()
        if ans and (valid is None or ans in valid):
            return ans
        print(f"  please answer {'/'.join(valid)}" if valid else "  an answer is required")


def _ask_decision(key: str, files: list[Path]) -> dict:
    years = ", ".join(p.name[:4] for p in files)
    total = _column_total(files[-1], key)
    english = vektis_schema.known_english()
    similar = difflib.get_close_matches(key, sorted(vektis_schema.known_keys()), n=3, cutoff=0.6)
    tmap = vektis_schema.translation_map()

    print(f"\nNew Vektis column {key!r}")
    print(f"  appears in: {years}")
    if total is not None:
        print(f"  national total in {files[-1].name[:4]}: EUR {total:,.0f}")
    for s in similar:
        print(f"  looks like known column {s!r} -> {tmap.get(s, 'dropped')}")
    print("  1) same as an existing English column (renamed or truncated header)")
    print("  2) a new cost category (gets its own dashboard category and model target)")
    print("  3) a new mental-health component (summed into 'Mental health (total)')")
    print("  4) ignore it")
    choice = _ask("  choice [1-4]: ", "1234")

    if choice == "1":
        default = tmap.get(similar[0]) if similar and similar[0] in tmap else None
        hint = f" [{default}]" if default else ""
        while True:
            ans = input(f"  English column{hint}: ").strip() or (default or "")
            if ans in english:
                return {"action": "map", "english": ans}
            close = difflib.get_close_matches(ans, english, n=3)
            print(f"  not a known column; close: {close}" if close else "  not a known column")
    if choice == "4":
        return {"action": "drop"}

    slug = re.sub(r"^kosten_", "", key)
    action = "new_category" if choice == "2" else "mental_health_component"
    while True:
        name = input(f"  English column name [costs_{slug}]: ").strip() or f"costs_{slug}"
        if not re.fullmatch(r"costs_[a-z0-9_]+", name):
            print("  use lower case, digits and underscores, starting with 'costs_'")
        elif name in english:
            print("  that column already exists; choose option 1 to map onto it")
        else:
            break
    decision = {"action": action, "english": name}
    if action == "new_category":
        decision["label"] = _ask("  dashboard label (e.g. 'Youth care'): ")
    return decision


def resolve_unknown(unknown: dict[str, list[Path]], interactive: bool | None = None) -> None:
    """Ask how to translate each unknown column and store the answers.

    Without a terminal there is nobody to ask, so this stops the run with the
    list of columns instead of guessing.
    """
    if not unknown:
        return
    if interactive is None:
        interactive = sys.stdin.isatty()
    if not interactive:
        lines = "\n".join(f"  {k!r} in {', '.join(p.name for p in v)}" for k, v in unknown.items())
        raise SystemExit(
            f"{len(unknown)} Vektis column(s) have no English translation yet:\n{lines}\n"
            "Run `uv run python pipeline.py` in a terminal to answer how to translate "
            f"them, or add them to {_rel(vektis_schema.TRANSLATIONS_PATH)}.")
    for key, files in unknown.items():
        decision = _ask_decision(key, files)
        vektis_schema.save_decision(key, decision)
        print(f"  saved: {key} -> {decision}")


# CPI

def _read_cpi(path: Path = CPI_PATH) -> dict[int, tuple[float, float]]:
    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        rows = list(csv.reader(f, delimiter=";"))[1:]
    out = {}
    for r in rows:
        if len(r) >= 4 and r[1].strip().isdigit():
            out[int(r[1])] = (float(r[2].replace(",", ".")), float(r[3].replace(",", ".")))
    return out


def fetch_cbs_cpi() -> list[dict]:
    """Yearly health CPI rows from CBS StatLine."""
    query = urllib.parse.urlencode({
        "$format": "json",
        "$filter": f"ExpenditureCategories eq '{CBS_HEALTH_KEY}' and substringof('JJ00',Periods)",
        "$select": "Periods,CPI_1,DerivedCPI_2,YearOnYearChangeCPI_5,YearOnYearChangeDerivedCPI_6",
    })
    rows = json.loads(_get(f"{CBS_CPI_URL}?{query}", timeout=120))["value"]
    return [r for r in rows if r.get("CPI_1") is not None]


def _fmt(x) -> str:
    return "" if x is None else f"{x:g}".replace(".", ",")


def ensure_cpi(years: Iterable[int], path: Path = CPI_PATH) -> bool:
    """Make sure the CPI file covers *years*; refresh it from CBS if not.

    Returns True when the file was rewritten. Overlapping years are compared
    after rebasing to 2020, the base the build uses, and a revision above 0.5%
    is reported so the change in deflated costs is not a surprise.
    """
    have = _read_cpi(path)
    need = sorted(set(years) | {2020})
    missing = [y for y in need if y not in have]
    if not missing:
        return False
    print(f"CPI file lacks {missing}; fetching the health CPI from CBS ...")
    rows = fetch_cbs_cpi()
    new = {int(r["Periods"][:4]): r for r in rows}
    still = [y for y in need if y not in new]
    if still:
        raise SystemExit(f"CBS has no yearly health CPI for {still} yet; the build cannot "
                         "deflate those years. Try again once CBS publishes them.")
    if 2020 in have:
        for y in sorted(set(have) & set(new)):
            old = have[y][0] / have[2020][0]
            fresh = new[y]["CPI_1"] / new[2020]["CPI_1"]
            if abs(fresh / old - 1) > 0.005:
                print(f"  note: CBS revised the {y} CPI by {fresh / old - 1:+.2%} (2020 = 100)")
    first = min(min(need), min(have) if have else min(need))
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        f.write(";".join(f'"{h}"' for h in CPI_HEADER) + "\n")
        for y in sorted(k for k in new if k >= first):
            r = new[y]
            f.write(";".join([
                '"060000 Health"', f'"{y}"', _fmt(r["CPI_1"]), _fmt(r["DerivedCPI_2"]),
                _fmt(r["YearOnYearChangeCPI_5"]), _fmt(r["YearOnYearChangeDerivedCPI_6"]),
            ]) + "\n")
    print(f"  wrote {_rel(path)} ({min(new)}-{max(new)} available, "
          f"kept from {first})")
    return True


def main(argv: list[str] | None = None) -> None:
    """Command-line entry point."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--dry-run", action="store_true", help="list available years, download nothing")
    ap.add_argument("--cpi", action="store_true", help="only make sure the CPI covers the local years")
    args = ap.parse_args(argv)

    if args.dry_run:
        local = {int(p.name[:4]) for p in raw_files()}
        for year, url in discover().items():
            print(f"{year}  {'local  ' if year in local else 'MISSING'}  {url}")
        return
    if not args.cpi:
        print("Checking the Vektis open-data page ...")
        changed = sync()
        print(f"Downloaded {len(changed)} file(s): {changed}" if changed else "All years present.")
        resolve_unknown(check_headers(raw_files()))
    ensure_cpi(int(p.name[:4]) for p in raw_files())


if __name__ == "__main__":
    main()
