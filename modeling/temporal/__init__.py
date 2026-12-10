"""Temporal (lag-based) forecasting track — separate from the Phase 2 pipeline.

Where Phase 2 is deliberately structural, this track predicts the total real
cost rate one year ahead from the previous year's realized rate plus the
structural features, and asks whether dropping the COVID years from training
improves forecasts. Four models are compared under both treatments on a common
recursive protocol over the later test years; the deployed config is refit
through the newest actual year and rolled forward to 2030 for the EDA
dashboard (config.py derives every year from the data).
"""
