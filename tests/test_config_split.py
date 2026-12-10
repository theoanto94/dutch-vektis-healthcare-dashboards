"""The rolling train/test split and the temporal years derived from it."""

from __future__ import annotations

import pytest

from modeling import config
from modeling.temporal import config as tcfg


def test_split_with_2024_data():
    train, test = config.split_years(2011, 2024)
    assert (train.start, train.stop - 1) == (2011, 2021)
    assert list(test) == [2022, 2023, 2024]


def test_thesis_split_is_the_default():
    train, test = config.split_years(*config.DEFAULT_YEARS)
    assert config.year_span(train) == "2011–2020"
    assert config.year_span(test) == "2021–2023"


def test_too_short_panel_rejected():
    with pytest.raises(ValueError):
        config.split_years(2020, 2023)


def test_observed_years_from_files(tmp_path):
    for name in ("2011_postcode3.csv", "2024_postcode3.csv", "2024_postcode3_en.csv",
                 "cpi_price_index_health_cbs.csv"):
        (tmp_path / name).write_text("")
    assert config.observed_years(tmp_path) == (2011, 2024)
    assert config.observed_years(tmp_path / "empty") == config.DEFAULT_YEARS


def test_temporal_years_follow_the_split():
    assert tcfg.TRAIN_END == config.TEST_YEARS.start - 1 == tcfg.MIRROR_SEED_YEAR
    assert tcfg.MIRROR_EVAL_YEARS == tuple(config.TEST_YEARS)
    assert tcfg.H2H_SEED_YEAR == config.TEST_YEARS.start
    assert tcfg.H2H_EVAL_YEARS == tuple(config.TEST_YEARS)[1:]
    assert tcfg.FORECAST_BASE_YEAR == config.LAST_YEAR
    assert (min(tcfg.FORECAST_YEARS), max(tcfg.FORECAST_YEARS)) == (config.LAST_YEAR + 1, 2030)
