"""Build ``identifier.db`` (DuckDB) from the yearly Vektis postcode3 CSVs.

Step 0 (optional) translates the Dutch Vektis headers to the English names
used everywhere else (``vektis_schema``). The build then loads the claims,
the CBS health CPI, the postcode and municipality lookups, drops null-gender
rows, aggregates to 5-year age bands, deflates every cost to 2020 euros
(``costs_*_real``) and adds the municipality and coordinates.

    uv run python preprocessing.py [db_path]
    uv run python preprocessing.py translate <src_glob> [out_dir]
    uv run python preprocessing.py build-from <src_glob> [db_path]
    uv run python preprocessing.py build-glob <db_path> <glob> [<glob> ...]
"""

from __future__ import annotations

import csv
import glob
import re
import sys
from collections.abc import Sequence
from pathlib import Path

import duckdb
import pandas as pd

import vektis_schema

DB_PATH = "identifier.db"

# The thesis panel. Overridable so a throwaway database can be built over a
# different set of files without touching the thesis build.
CLAIMS_GLOB = "data/*_postcode3_en.csv"

# Forced to VARCHAR rather than left to the type sniffer: age_class holds '90+'
# alongside plain integers, and in the years Vektis doesn't pad the numeric ages
# the sample looks like clean BIGINT until the first '90+' blows up.
# _aggregate_claims TRIMs and re-casts these anyway.
_KEY_COLUMN_TYPES = {
    "gender": "VARCHAR",
    "age_class": "VARCHAR",
    "postal_code_3": "VARCHAR",
}

# Kept as a module attribute for callers that imported it from here; the
# live map (including user decisions) comes from vektis_schema.
TRANSLATION_MAP = vektis_schema.translation_map()

CPI_PATH = "data/cpi_price_index_health_cbs.csv"


def build(
    db_path: str = DB_PATH,
    translate_source: str | None = None,
    claims_glob: str | Sequence[str] = CLAIMS_GLOB,
) -> None:
    """Build the DuckDB database from the translated claims CSVs.

    If ``translate_source`` is given (a glob of raw, Dutch-header Vektis CSVs),
    the headers are translated to English via ``translate_headers`` first,
    producing the ``*_postcode3_en.csv`` files the rest of the pipeline reads.

    ``claims_glob`` selects which CSVs make up the panel. It defaults to the
    thesis data set; pass a wider set to build a throwaway database that
    includes years held outside ``data/``.
    """
    if translate_source is not None:
        translate_headers(translate_source)

    con = duckdb.connect(db_path)
    _load_claims(con, claims_glob)
    _load_cpi(con)
    _load_postcodes(con)
    _load_gebieden(con)
    _clean_claims(con)
    _aggregate_claims(con)
    _enrich_claims(con)
    con.close()
    print(f"Done. Database written to {db_path}")


# Step 0 – translate raw Vektis headers (Dutch -> English)

def _translate_header_line(
    header: str, mapping: dict[str, str] | None = None,
) -> tuple[str, list[str]]:
    """Translate one semicolon-delimited header line.

    Returns the translated header and a list of any source column names that
    had no translation (left unchanged so nothing is dropped). *mapping*
    defaults to the live ``vektis_schema.translation_map()``.
    """
    if mapping is None:
        mapping = vektis_schema.translation_map()
    fields = header.lstrip('\ufeff').rstrip('\r\n').split(';')
    translated: list[str] = []
    unknown: list[str] = []
    for field in fields:
        key = field.strip().lower()
        if key in mapping:
            translated.append(mapping[key])
        else:
            translated.append(field)
            if key:
                unknown.append(field)
    dupes = sorted({c for c in translated if translated.count(c) > 1})
    if dupes:
        raise ValueError(
            f"Two source columns translate to the same name {dupes}; fix the "
            f"mapping in {vektis_schema.TRANSLATIONS_PATH.name}.")
    return ';'.join(translated), unknown


def translate_headers(
    src_glob: str,
    out_dir: str | None = None,
    suffix: str = '_en',
) -> list[Path]:
    """Rewrite raw Vektis CSVs with English headers, non-destructively.

    For each file matching ``src_glob``, the first (header) line is translated
    via ``vektis_schema.translation_map()`` and a copy is written as ``<stem><suffix>.csv``
    (e.g. ``2011_postcode3.csv`` -> ``2011_postcode3_en.csv``). Data rows are
    copied verbatim. Files whose stem already ends in ``suffix`` are skipped so
    re-running is idempotent. Returns the list of paths written.
    """
    src_paths = sorted(Path(p) for p in glob.glob(src_glob))
    mapping = vektis_schema.translation_map()
    if not src_paths:
        print(f"No files matched {src_glob!r}; nothing to translate.")
        return []

    written: list[Path] = []
    for src in src_paths:
        if src.stem.endswith(suffix):
            continue  # already translated
        out_dir_path = Path(out_dir) if out_dir else src.parent
        dest = out_dir_path / f"{src.stem}{suffix}.csv"

        with src.open('r', encoding='utf-8') as fin:
            header = fin.readline()
            translated, unknown = _translate_header_line(header, mapping)
            if unknown:
                print(f"  WARNING: {src.name}: {len(unknown)} untranslated "
                      f"header(s) left as-is: {unknown}")
            out_dir_path.mkdir(parents=True, exist_ok=True)
            with dest.open('w', encoding='utf-8') as fout:
                fout.write(translated + '\n')
                for line in fin:
                    fout.write(line)
        print(f"  {src.name} -> {dest.name}")
        written.append(dest)

    print(f"Translated {len(written)} file(s).")
    return written


# Step 1 – raw claims

def _load_claims(
    con: duckdb.DuckDBPyConnection,
    claims_glob: str | Sequence[str] = CLAIMS_GLOB,
) -> None:
    """Read the claims CSVs into the ``claims`` table.

    DuckDB unions the matches by name, so the year-varying mental-health
    schemas coexist. The mental-health roll-up is computed in
    ``_aggregate_claims`` from whichever components are present.
    """
    globs = [claims_glob] if isinstance(claims_glob, str) else list(claims_glob)
    print(f"Loading raw claims from {', '.join(globs)}...")
    types = ", ".join(f"'{col}': '{sql}'" for col, sql in _KEY_COLUMN_TYPES.items())
    con.execute(rf"""
        CREATE OR REPLACE TABLE claims AS
        SELECT
            *,
            -- From the basename, so a directory with digits in it cannot
            -- hijack the year.
            CAST(substr(regexp_extract(regexp_extract(filename, '[^/]+$'), '\d+'), 1, 4)
                 AS INTEGER) AS year
        FROM read_csv(
            {globs!r},
            delim         = ';',
            header        = true,
            union_by_name = true,
            null_padding  = true,
            types         = {{{types}}}
        )
    """)


# Step 2 – CPI index (2020-rebased)

def _load_cpi(con: duckdb.DuckDBPyConnection) -> None:
    # The CBS base year may change between vintages; only ratios matter, as
    # everything is rebased to 2020 below.
    print("Loading CPI...")
    con.execute(f"""
        CREATE OR REPLACE TABLE cpi AS
        WITH raw AS (
            SELECT
                CAST("Periods" AS INTEGER) AS year,
                CAST(replace("CPI", ',', '.') AS DOUBLE)         AS cpi_2015_base,
                CAST(replace("Derived CPI", ',', '.') AS DOUBLE) AS derived_cpi_2015_base
            FROM read_csv(
                '{CPI_PATH}',
                delim       = ';',
                header      = true,
                all_varchar = true
            )
            WHERE TRY_CAST("Periods" AS INTEGER) IS NOT NULL
        ),
        anchor AS (
            SELECT cpi_2015_base AS cpi_anchor, derived_cpi_2015_base AS derived_anchor
            FROM raw WHERE year = 2020
        )
        SELECT
            r.year,
            r.cpi_2015_base,
            r.derived_cpi_2015_base,
            ROUND(r.cpi_2015_base         / a.cpi_anchor    * 100, 4) AS cpi_2020_base,
            ROUND(r.derived_cpi_2015_base / a.derived_anchor * 100, 4) AS derived_cpi_2020_base
        FROM raw r, anchor a
        ORDER BY year
    """)


# Step 3 – postcode → municipality lookup

def _load_postcodes(con: duckdb.DuckDBPyConnection) -> None:
    print("Loading postcodes...")
    con.execute("""
        CREATE OR REPLACE TABLE postcodes AS
        -- From 2023, Hellevoetsluis, Brielle, Oostvoorne, Oudenhoorn, Rockanje, Tinte,
        -- Vierpolders, and Zwartewaal were merged into Voorne aan Zee.
        WITH raw AS (
            SELECT
                LEFT(postal_code, 3)                                   AS postal_code_3,
                COALESCE(NULLIF(TRIM(gementee), ''), 'Voorne aan Zee') AS gementee,
                TRY_CAST(latitude   AS DOUBLE)                         AS latitude,
                TRY_CAST(longtitude AS DOUBLE)                         AS longitude
            FROM read_csv(
                'data/NL_full.csv',
                header      = true,
                all_varchar = true
            )
            WHERE postal_code IS NOT NULL
        )
        SELECT
            postal_code_3,
            mode(gementee)           AS gementee,
            ROUND(AVG(latitude),  6) AS latitude,
            ROUND(AVG(longitude), 6) AS longitude
        FROM raw
        GROUP BY postal_code_3
    """)


# Step 4 – Gebieden → gementee_code lookup

def _norm_gebieden(name: str) -> str:
    name = re.sub(r'\s*\([A-Za-z\.\s]{1,15}\)\s*$', '', name.strip())
    name = re.sub(r',\s+.+$', '', name)  # e.g. 'Nuenen, Gerwen en Nederwetten' → 'Nuenen'
    return name.strip()


def _norm_nl(name: str) -> str:
    name = re.sub(r'\s+Municipalit[a-z]+$', '', name.strip(), flags=re.IGNORECASE)
    name = re.sub(r'^Gemeente\s+', '', name, flags=re.IGNORECASE)
    return name.rstrip('.').strip()


# NL_full names that normalization alone cannot resolve.
_OVERRIDES: dict = {
    'Bergen':                    'GM0373',  # Bergen (NH.), North Holland
    'Bergen Municipality':       'GM0893',  # Bergen (L.), Limburg
    "Gemeente 's-Hertogenbosch": 'GM0796',
    'Gemeente Den Haag':         'GM0518',  # officially 's-Gravenhage
    'Katwijk Municipalty':       'GM0537',  # typo in NL_full source
    'Nuenen':                    'GM0820',  # full name: Nuenen, Gerwen en Nederwetten
    'Sûdwest Fryslân':           'GM1900',  # Gebieden spelling: Súdwest-Fryslân
    'Voorne aan Zee':            'GM1992',  # new 2023 municipality (merged)
    'Hoogland Municipality':     'GM0307',  # dissolved into Amersfoort
}

# Source name -> display name in the output.
_RENAMES: dict[str, str] = {
    'Hoogland Municipality': 'Amersfoort Municipality',
}


def _load_gebieden(con: duckdb.DuckDBPyConnection) -> None:
    print("Loading Gebieden and building gementee_code lookup...")

    gebieden_rows: list[dict] = []
    with open('data/Gebieden_in_Nederland_2023.csv') as f:
        for row in csv.DictReader(f, delimiter=';'):
            region = row['Region'].strip()
            code   = row['gementee_code'].strip()
            if not region or not code:
                continue
            if 'GM0518' in region:  # malformed 's-Gravenhage row in source CSV
                gebieden_rows.append({"region": "'s-Gravenhage (gemeente)", "region_norm": "'s-Gravenhage", "gementee_code": "GM0518"})
            elif 'GM0796' in region:  # malformed 's-Hertogenbosch row in source CSV
                gebieden_rows.append({"region": "'s-Hertogenbosch", "region_norm": "'s-Hertogenbosch", "gementee_code": "GM0796"})
            else:
                gebieden_rows.append({"region": region, "region_norm": _norm_gebieden(region), "gementee_code": code})

    df_gebieden = pd.DataFrame(gebieden_rows)
    con.register('_df_gebieden', df_gebieden)
    con.execute("CREATE OR REPLACE TABLE gebieden AS SELECT * FROM _df_gebieden")

    gementees = con.execute(
        "SELECT DISTINCT gementee FROM postcodes WHERE gementee IS NOT NULL"
    ).fetchall()

    lookup_rows: list[dict] = []
    unresolved: list[str] = []
    for (g,) in gementees:
        g = g.strip()
        display = _RENAMES.get(g, g)
        if g in _OVERRIDES:
            lookup_rows.append({"gementee": g, "gementee_display": display, "gementee_code": _OVERRIDES[g]})
        else:
            norm = _norm_nl(g)
            result = con.execute(
                "SELECT gementee_code FROM gebieden WHERE region_norm = ?", [norm]
            ).fetchone()
            if result is None:
                unresolved.append(g)
            lookup_rows.append({"gementee": g, "gementee_display": display, "gementee_code": result[0] if result else None})

    if unresolved:
        print(f"  WARNING: {len(unresolved)} gementee(s) could not be resolved to a code: {unresolved}")

    df_lookup = pd.DataFrame(lookup_rows)
    con.register('_df_lookup', df_lookup)
    con.execute("CREATE OR REPLACE TABLE gementee_lookup AS SELECT * FROM _df_lookup")


# Step 5 – remove null-gender rows

def _clean_claims(con: duckdb.DuckDBPyConnection) -> None:
    print("Cleaning claims...")
    con.execute("""
        DELETE FROM claims
        WHERE gender IS NULL
           OR TRIM(gender) = ''
           OR LOWER(TRIM(gender)) = '(null)'
    """)


# Step 6 – aggregate to 5-year age bands and apply CPI deflation

def _aggregate_sql(con: duckdb.DuckDBPyConnection) -> str:
    """Generate the aggregation + deflation query from ``vektis_schema``.

    Columns absent from every loaded file become NULL instead of failing, so
    a throwaway build over a subset of years still has the full schema.
    """
    present = {r[0] for r in con.execute("DESCRIBE claims").fetchall()}
    total = vektis_schema.MENTAL_HEALTH_TOTAL
    mh_parts = [f"COALESCE({c}, 0)" for c in vektis_schema.mental_health_components()
                if c in present]
    mh_expr = " + ".join(mh_parts) if mh_parts else "0"
    cols = vektis_schema.stored_raw_columns() + [total]

    sums = []
    for col in cols:
        if col == total:
            sums.append(f"ROUND(SUM({mh_expr}), 2) AS {total}")
        elif col in present:
            sums.append(f"ROUND(SUM({col}), 2) AS {col}")
        else:
            sums.append(f"CAST(NULL AS DOUBLE) AS {col}")
    deflated = [f"ROUND(g.{col} / (c.cpi_2020_base / 100), 2) AS {col}_real" for col in cols]
    sep = ",\n                "

    return f"""
        CREATE OR REPLACE TABLE claims AS
        WITH grouped AS (
            SELECT
                gender,
                postal_code_3,
                year,
                CASE
                    WHEN TRIM(age_class::VARCHAR) = '90+' THEN '90+'
                    WHEN TRY_CAST(TRIM(age_class::VARCHAR) AS INTEGER) IS NOT NULL THEN
                        -- '//' is integer division in DuckDB; '/' returns DOUBLE and breaks LPAD
                        LPAD(CAST((TRY_CAST(TRIM(age_class::VARCHAR) AS INTEGER) // 5) * 5 AS VARCHAR), 2, '0')
                        || '-'
                        || LPAD(CAST((TRY_CAST(TRIM(age_class::VARCHAR) AS INTEGER) // 5) * 5 + 4 AS VARCHAR), 2, '0')
                    ELSE NULL
                END AS age_group,
                SUM(number_of_insured)                AS number_of_insured,
                ROUND(SUM(insured_years), 2)          AS insured_years,
                {sep.join(sums)}
            FROM claims
            GROUP BY gender, postal_code_3, year, age_group
        )
        SELECT
            gender,
            postal_code_3,
            g.year,
            age_group,
            number_of_insured,
            insured_years,
            {sep.join(deflated)}
        FROM grouped g
        JOIN cpi c ON g.year = c.year
        ORDER BY g.year, g.postal_code_3, g.gender, g.age_group
    """


def _check_cpi_coverage(con: duckdb.DuckDBPyConnection) -> None:
    """Fail loudly rather than let the inner CPI join drop a claims year."""
    missing = [r[0] for r in con.execute(
        "SELECT DISTINCT year FROM claims WHERE year NOT IN (SELECT year FROM cpi) ORDER BY 1"
    ).fetchall()]
    if missing:
        raise SystemExit(
            f"No CPI for claims year(s) {missing} in {CPI_PATH}. Run "
            "`uv run python fetch_vektis.py --cpi` (or the pipeline) to refresh it from CBS.")


def _aggregate_claims(con: duckdb.DuckDBPyConnection) -> None:
    print("Aggregating and deflating claims...")
    _check_cpi_coverage(con)
    con.execute(_aggregate_sql(con))


# Step 7 – enrich claims with gementee, gementee_code, and coordinates

def _enrich_claims(con: duckdb.DuckDBPyConnection) -> None:
    print("Enriching claims with municipality and coordinates...")
    con.execute("""
        CREATE OR REPLACE TABLE claims AS
        -- Some round-hundred postcode-3 areas (e.g. 100, 300, 500) have no direct match in
        -- the postcodes lookup; fall back to postcode_3 + 1 (e.g. 101, 301, 501) in that case.
        SELECT
            c.*,
            COALESCE(gl.gementee_display, p1.gementee, p2.gementee) AS gementee,
            gl.gementee_code,
            COALESCE(p1.latitude,  p2.latitude)  AS latitude,
            COALESCE(p1.longitude, p2.longitude) AS longitude
        FROM claims c
        LEFT JOIN postcodes p1
            ON c.postal_code_3 = p1.postal_code_3
        LEFT JOIN postcodes p2
            ON p1.postal_code_3 IS NULL
           AND LPAD(CAST(TRY_CAST(c.postal_code_3 AS INTEGER) + 1 AS VARCHAR), 3, '0') = p2.postal_code_3
        LEFT JOIN gementee_lookup gl
            ON COALESCE(p1.gementee, p2.gementee) = gl.gementee
    """)

    row_count = con.execute("SELECT COUNT(*) FROM claims").fetchone()[0]
    print(f"  claims table: {row_count:,} rows")



if __name__ == "__main__":
    # Usage:
    #   python preprocessing.py [db_path]
    #       Build the DB from the existing *_postcode3_en.csv files.
    #   python preprocessing.py translate <src_glob> [out_dir]
    #       Translate raw Dutch-header Vektis CSVs to *_en.csv only (no build).
    #   python preprocessing.py build-from <src_glob> [db_path]
    #       Translate raw Vektis CSVs, then build the DB.
    #   python preprocessing.py build-glob <db_path> <glob> [<glob> ...]
    #       Build a DB from an explicit set of *_en.csv globs (no translation).
    args = sys.argv[1:]
    if args and args[0] == "build-glob":
        if len(args) < 3:
            sys.exit("usage: python preprocessing.py build-glob <db_path> <glob> [<glob> ...]")
        build(args[1], claims_glob=args[2:])
        sys.exit(0)
    if args and args[0] == "translate":
        if len(args) < 2:
            sys.exit("usage: python preprocessing.py translate <src_glob> [out_dir]")
        translate_headers(args[1], out_dir=args[2] if len(args) > 2 else None)
    elif args and args[0] == "build-from":
        if len(args) < 2:
            sys.exit("usage: python preprocessing.py build-from <src_glob> [db_path]")
        build(args[2] if len(args) > 2 else DB_PATH, translate_source=args[1])
    else:
        build(args[0] if args else DB_PATH)
