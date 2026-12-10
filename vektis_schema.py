"""Single source of truth for the Vektis column schema.

Holds the Dutch -> English header map, the cost categories the dashboard and
models use, and the mental-health components that roll up into
``costs_mental_health_total``. Decisions made by the user about columns that
appear in newer Vektis files (``fetch_vektis.resolve_unknown``) live in
``data/column_translations.json`` and are merged in here, so a new column is
answered once and then flows through the build, the models and the dashboard.

The functions re-read that JSON on every call. The module-level constants are
a snapshot taken at import, for modules that need plain values.
"""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
TRANSLATIONS_PATH = ROOT / "data" / "column_translations.json"

ACTIONS = ("map", "new_category", "mental_health_component", "drop")

# Raw Dutch Vektis headers -> the English names used throughout the pipeline.
# Source names vary by year and are truncated from 2023 on, so several Dutch
# keys can map to one English column.
BASE_TRANSLATION_MAP: dict[str, str] = {
    # Demographic columns
    'geslacht': 'gender',
    'leeftijdsklasse': 'age_class',
    'postcode_3': 'postal_code_3',
    'aantal_bsn': 'number_of_insured',
    'aantal_verzekerdejaren': 'insured_years',

    # Medical specialist care
    'kosten_medisch_specialistische_zorg': 'costs_medical_specialist_care',
    'kosten_medisch_specialistische_z': 'costs_medical_specialist_care',  # truncated in 2023

    # Pharmacy
    'kosten_farmacie': 'costs_pharmacy',

    # Mental health care (GGZ)
    'kosten_tweedelijns_ggz': 'costs_secondary_mental_health',           # 2011-2013
    'kosten_specialistische_ggz': 'costs_specialist_mental_health',      # 2014-2021
    'kosten_generalistische_basis_ggz': 'costs_general_basic_mental_health',  # 2014-2021
    'kosten_langdurige_ggz': 'costs_longterm_mental_health',             # 2015-2021
    'kosten_consulten_ggz': 'costs_mental_health_consultations',         # 2022+
    'kosten_intramuraal_verblijf_ggz': 'costs_inpatient_mental_health',  # 2022+
    'kosten_overige_prestaties_ggz': 'costs_other_mental_health_services',  # 2022+
    'kosten_innovatiegelden_ggz': 'costs_mental_health_innovation',      # 2021+

    # General practitioner (GP / Huisarts)
    'kosten_huisarts_inschrijftarief': 'costs_gp_registration_fee',
    'kosten_huisarts_consult': 'costs_gp_consultation',
    'kosten_huisarts_mdz': 'costs_gp_multidisciplinary_care',  # 2015+
    'kosten_huisarts_overig': 'costs_gp_other',

    # Medical aids and dental
    'kosten_hulpmiddelen': 'costs_medical_aids',
    'kosten_mondzorg': 'costs_dental_care',

    # Paramedical care
    'kosten_paramedische_zorg_fysiotherapie': 'costs_physiotherapy',
    'kosten_paramedische_zorg_fysioth': 'costs_physiotherapy',  # truncated in 2023
    'kosten_paramedische_zorg_overig': 'costs_paramedical_other',

    # Patient transport
    'kosten_ziekenvervoer_zittend': 'costs_patient_transport_seated',
    'kosten_ziekenvervoer_liggend': 'costs_patient_transport_ambulance',

    # Maternity and obstetric care
    'kosten_kraamzorg': 'costs_maternity_care',
    'kosten_verloskundige_zorg': 'costs_obstetric_care',
    'kosten_integrale_geboortezorg': 'costs_integrated_birth_care',  # 2021+

    # Psychology and primary care
    'kosten_eerstelijns_psychologische_zorg': 'costs_primary_psychological_care',  # 2011-2013
    'kosten_eerstelijns_ondersteuning': 'costs_primary_care_support',
    'kosten_eerstelijnsverblijf': 'costs_primary_care_residence',  # 2018+

    # Cross-border and geriatric care
    'kosten_grensoverschrijdende_zorg': 'costs_cross_border_care',
    'kosten_geriatrische_revalidatiezorg': 'costs_geriatric_rehabilitation',  # 2013+
    'kosten_geriatrische_revalidatiez': 'costs_geriatric_rehabilitation',  # truncated in 2023

    # Nursing and specific patient groups
    'kosten_verpleging_en_verzorging': 'costs_nursing_care',  # 2015+
    'kosten_gzsp': 'costs_medical_care_specific_patients',    # 2020+

    # Other costs
    'kosten_overig': 'costs_other',
}

MENTAL_HEALTH_TOTAL = "costs_mental_health_total"

# (raw English column, dashboard label). The mental-health entry is the
# roll-up built in preprocessing, never a source column.
BASE_COST_CATEGORIES: list[tuple[str, str]] = [
    ("costs_medical_specialist_care",        "Medical specialist care"),
    ("costs_pharmacy",                       "Pharmacy"),
    ("costs_gp_registration_fee",            "GP — registration fee"),
    ("costs_gp_consultation",                "GP — consultation"),
    ("costs_gp_multidisciplinary_care",      "GP — multidisciplinary care"),
    ("costs_gp_other",                       "GP — other"),
    ("costs_medical_aids",                   "Medical aids"),
    ("costs_dental_care",                    "Dental care"),
    ("costs_physiotherapy",                  "Physiotherapy"),
    ("costs_paramedical_other",              "Paramedical (other)"),
    ("costs_patient_transport_seated",       "Patient transport — seated"),
    ("costs_patient_transport_ambulance",    "Patient transport — ambulance"),
    ("costs_maternity_care",                 "Maternity care"),
    ("costs_obstetric_care",                 "Obstetric care"),
    ("costs_cross_border_care",              "Cross-border care"),
    ("costs_primary_care_support",           "Primary care support"),
    ("costs_geriatric_rehabilitation",       "Geriatric rehabilitation"),
    ("costs_primary_care_residence",         "Primary care residence"),
    ("costs_nursing_care",                   "Nursing care"),
    ("costs_medical_care_specific_patients", "Medical care (specific patients)"),
    ("costs_integrated_birth_care",          "Integrated birth care"),
    (MENTAL_HEALTH_TOTAL,                    "Mental health (total)"),
    ("costs_other",                          "Other"),
]

# Every mental-health source column; preprocessing sums them into the total.
BASE_MENTAL_HEALTH_COMPONENTS: list[str] = [
    "costs_secondary_mental_health",
    "costs_primary_psychological_care",
    "costs_specialist_mental_health",
    "costs_general_basic_mental_health",
    "costs_longterm_mental_health",
    "costs_mental_health_innovation",
    "costs_mental_health_consultations",
    "costs_inpatient_mental_health",
    "costs_other_mental_health_services",
]

# The current-era components the claims table also keeps on their own.
BASE_KEPT_MENTAL_HEALTH: list[str] = [
    "costs_mental_health_innovation",
    "costs_mental_health_consultations",
    "costs_inpatient_mental_health",
    "costs_other_mental_health_services",
]


def load_decisions(path: Path | None = None) -> dict[str, dict]:
    """The user's per-column decisions, keyed by lower-case Dutch header."""
    path = TRANSLATIONS_PATH if path is None else path
    if not path.exists():
        return {}
    data = json.loads(path.read_text(encoding="utf-8"))
    return {k.strip().lower(): v for k, v in data.items()}


def save_decision(dutch_key: str, decision: dict, path: Path | None = None) -> None:
    """Validate and persist one decision, keeping the file sorted and readable."""
    action = decision.get("action")
    if action not in ACTIONS:
        raise ValueError(f"action must be one of {ACTIONS}, got {action!r}")
    if action != "drop" and not decision.get("english", "").startswith("costs_"):
        raise ValueError("english must be a 'costs_*' column name")
    if action == "new_category" and not decision.get("label"):
        raise ValueError("a new category needs a dashboard label")
    path = TRANSLATIONS_PATH if path is None else path
    data = load_decisions(path)
    data[dutch_key.strip().lower()] = decision
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(dict(sorted(data.items())), indent=2, ensure_ascii=False) + "\n",
                    encoding="utf-8")


def translation_map(path: Path | None = None) -> dict[str, str]:
    """Dutch -> English for every column with a known translation."""
    out = dict(BASE_TRANSLATION_MAP)
    for key, dec in load_decisions(path).items():
        if dec["action"] != "drop":
            out[key] = dec["english"]
    return out


def known_keys(path: Path | None = None) -> set[str]:
    """Dutch headers that need no question: translated or explicitly dropped."""
    return set(BASE_TRANSLATION_MAP) | set(load_decisions(path))


def known_english(path: Path | None = None) -> list[str]:
    """English cost column names a new Dutch header may be mapped onto."""
    return sorted({v for v in translation_map(path).values() if v.startswith("costs_")})


def cost_categories(path: Path | None = None) -> list[tuple[str, str]]:
    """(raw column, label) per category; user-added ones go before 'Other'."""
    out = list(BASE_COST_CATEGORIES)
    added = [(d["english"], d["label"]) for d in load_decisions(path).values()
             if d["action"] == "new_category"]
    present = {c for c, _ in out}
    for col, label in added:
        if col not in present:
            out.insert(len(out) - 1, (col, label))
            present.add(col)
    return out


def mental_health_components(path: Path | None = None) -> list[str]:
    """Columns summed into ``costs_mental_health_total``."""
    out = list(BASE_MENTAL_HEALTH_COMPONENTS)
    for d in load_decisions(path).values():
        if d["action"] == "mental_health_component" and d["english"] not in out:
            out.append(d["english"])
    return out


def stored_raw_columns(path: Path | None = None) -> list[str]:
    """Cost columns the aggregated claims table carries (before ``_real``)."""
    cats = [c for c, _ in cost_categories(path) if c != MENTAL_HEALTH_TOTAL]
    kept = list(BASE_KEPT_MENTAL_HEALTH)
    kept += [c for c in mental_health_components(path)
             if c not in BASE_MENTAL_HEALTH_COMPONENTS]
    return cats + kept


def real_cost_categories(path: Path | None = None) -> dict[str, str]:
    """Dashboard label -> deflated ``*_real`` column, in display order."""
    return {label: f"{col}_real" for col, label in cost_categories(path)}


COST_CATEGORIES: dict[str, str] = real_cost_categories()
COST_COLUMNS: list[str] = list(COST_CATEGORIES.values())
