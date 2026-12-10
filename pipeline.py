"""One command from the Vektis website to an up-to-date dashboard.

    uv run python pipeline.py                 # everything (model training takes hours)
    uv run python pipeline.py --skip-models   # data + projection, reuse trained models
    uv run python pipeline.py --offline       # use the files already in data/
    uv run python pipeline.py --force         # rerun every stage even if nothing changed

Stages:

1. fetch       download new or corrected Vektis years, refresh the CBS CPI
2. headers     check every header; ask how to translate unknown columns
3. build       translate the headers and rebuild ``identifier.db``
4. models      tune/train/stack/evaluate, bootstrap CIs, per-year metrics,
               descriptives and SHAP (``--skip-models`` leaves these as they are)
5. projection  coverage audit, COVID-treatment experiments, projection to 2030

The input fingerprint (yearly files, column decisions, CPI) is stored in
``artifacts/pipeline_state.json``. A rerun with the same inputs stops after
the header check; after a failure it resumes at the stage that failed.

Stop the dashboard first: the build and the projection write to the database.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

import duckdb

import fetch_vektis
import vektis_schema

ROOT = Path(__file__).resolve().parent
DB_PATH = ROOT / "identifier.db"
STATE_PATH = ROOT / "artifacts" / "pipeline_state.json"
PARAMS_DIR = ROOT / "artifacts" / "params"

MODEL_MODULES = [
    "modeling.run_all",        # tune -> train -> stack -> evaluate
    "modeling.bootstrap_ci",
    "modeling.per_year",
    "modeling.descriptives",
    "modeling.shap_compute",
]
PROJECTION_MODULES = [
    "modeling.coverage_audit",          # fixed-basket growth for the CAGR check
    "modeling.temporal.run_all",        # experiments + projection, writes the DB
]
# Compares the temporal results row by row with the Phase 2 predictions, so it
# only runs when those were trained on the current split.
PHASE2_COMPARISON = "modeling.temporal.evaluate_extra"
PREDICTIONS_DIR = ROOT / "artifacts" / "predictions"
# The temporal models reuse these tuned Phase 2 parameters.
TEMPORAL_PARAMS = ["ridge", "lightgbm", "xgboost"]


def fingerprint() -> str:
    """Hash of everything the build reads that this pipeline can change."""
    h = hashlib.sha256()
    for p in fetch_vektis.raw_files():
        h.update(f"{p.name}:{p.stat().st_size}\n".encode())
    for p in (vektis_schema.TRANSLATIONS_PATH, fetch_vektis.CPI_PATH):
        h.update(p.read_bytes() if p.exists() else b"-")
    return h.hexdigest()


def load_state() -> dict:
    """The fingerprint of the last run and the stages it completed."""
    return json.loads(STATE_PATH.read_text()) if STATE_PATH.exists() else {}


def save_state(state: dict) -> None:
    """Persist the run state after every completed stage."""
    STATE_PATH.parent.mkdir(parents=True, exist_ok=True)
    STATE_PATH.write_text(json.dumps(state, indent=2) + "\n")


def assert_db_writable() -> None:
    """Fail before hours of work if the dashboard still holds the database."""
    try:
        duckdb.connect(str(DB_PATH)).close()
    except duckdb.IOException as exc:
        raise SystemExit(f"Cannot open {DB_PATH.name} for writing ({exc}).\n"
                         "Stop the dashboard (app.py) and rerun.") from exc


def run_module(module: str) -> None:
    """Run ``python -m module`` in a fresh interpreter, so it sees new decisions."""
    print(f"\n$ python -m {module}", flush=True)
    t0 = time.time()
    subprocess.run([sys.executable, "-m", module], cwd=ROOT, check=True)
    print(f"  ({module} took {(time.time() - t0) / 60:.1f} min)")


def phase2_matches_current_split() -> bool:
    """Whether the saved model predictions cover the current test years."""
    from modeling import config  # imported late: years follow the fetched files
    _, test = config.split_years(*config.observed_years())
    files = sorted(PREDICTIONS_DIR.glob("*.parquet"))
    if not files:
        return False
    with duckdb.connect() as con:
        years = [y for (y,) in con.execute(
            f"SELECT DISTINCT year FROM read_parquet('{files[0]}') ORDER BY 1").fetchall()]
    return years == list(test)


def stage_build() -> None:
    """Translate the raw headers and rebuild the database."""
    import preprocessing
    preprocessing.build(str(DB_PATH), translate_source=str(ROOT / "data" / "*_postcode3.csv"))


def stage_models() -> None:
    """The full Phase 2 modelling run."""
    for m in MODEL_MODULES:
        run_module(m)


def stage_projection() -> None:
    """Coverage audit and the projection to 2030."""
    missing = [k for k in TEMPORAL_PARAMS if not (PARAMS_DIR / f"{k}.json").exists()]
    if missing:
        raise SystemExit(f"No tuned parameters for {missing} in {PARAMS_DIR}; run the "
                         "pipeline without --skip-models once first.")
    for m in PROJECTION_MODULES:
        run_module(m)
    if phase2_matches_current_split():
        run_module(PHASE2_COMPARISON)
    else:
        print(f"\nSkipping {PHASE2_COMPARISON}: the trained models predate the newest "
              "Vektis data. Run the pipeline without --skip-models to retrain them.")


def main(argv: list[str] | None = None) -> None:
    """Command-line entry point."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--skip-models", action="store_true",
                    help="do not retrain the Models section (hours); reuse artifacts/")
    ap.add_argument("--offline", action="store_true",
                    help="do not contact Vektis or CBS; use the files in data/")
    ap.add_argument("--force", action="store_true", help="rerun every stage")
    args = ap.parse_args(argv)
    t0 = time.time()

    if not args.offline:
        print("[1/5] Checking the Vektis open-data page ...")
        changed = fetch_vektis.sync()
        print(f"  downloaded {changed}" if changed else "  no new Vektis files")
    files = fetch_vektis.raw_files()
    if not files:
        raise SystemExit("No yearly Vektis files in data/. Run without --offline to "
                         "download them.")
    years = [int(p.name[:4]) for p in files]
    if not args.offline:
        fetch_vektis.ensure_cpi(years)

    print(f"[2/5] Checking the headers of {len(files)} files ({years[0]}-{years[-1]}) ...")
    unknown = fetch_vektis.check_headers(files)
    fetch_vektis.resolve_unknown(unknown)
    print("  every column has a translation")

    fp = fingerprint()
    state = load_state()
    if args.force or state.get("fingerprint") != fp:
        state = {"fingerprint": fp, "latest_year": years[-1], "completed": []}
    stages = [(3, "build", stage_build)]
    if not args.skip_models:
        stages.append((4, "models", stage_models))
    stages.append((5, "projection", stage_projection))
    # Everything after the first stage still to do reruns too: the projection
    # depends on the models, and both on the database.
    first = next((i for i, s in enumerate(stages) if s[1] not in state["completed"]), None)
    if first is None:
        print(f"Already up to date (latest Vektis year: {years[-1]}). "
              "Use --force to rebuild anyway.")
        return

    assert_db_writable()
    todo = stages[first:]
    state["completed"] = [n for n in state["completed"] if n not in {s[1] for s in todo}]
    for num, name, fn in todo:
        print(f"\n[{num}/5] {name}", flush=True)
        fn()
        state["completed"].append(name)
        save_state(state)

    skipped = " (models not retrained: --skip-models)" if args.skip_models else ""
    print(f"\nDone in {(time.time() - t0) / 60:.1f} min. Actuals {years[0]}-{years[-1]}, "
          f"projection to 2030{skipped}. Start the dashboard with `uv run python app.py`.")


if __name__ == "__main__":
    main()
