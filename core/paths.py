"""Locations used by every module.

REPO is the code repository. ROOT is the working directory that holds data/, external/ and
outputs/; it is the repository itself unless CTFM_WORKDIR is set.
"""
import os
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
ROOT = Path(os.environ.get("CTFM_WORKDIR", REPO)).resolve()
FOLDS = REPO / "configs/lung1_folds.csv"

# Cohort tables, and the cohorts used for development and for the external evaluation.
COHORTS = {"lung1": ROOT / "data/derived/lung1/cohort_with_gtv_volume.csv",
           "radiogenomics": ROOT / "data/derived/radiogenomics/cohort_with_gtv_volume.csv"}
DEVELOPMENT, EXTERNAL = "lung1", "radiogenomics"
COHORT, EXTERNAL_COHORT = COHORTS[DEVELOPMENT], COHORTS[EXTERNAL]
# Out-of-field padding below this HU value is set to it when a CT is read.
CLAMP_MIN_HU = {"radiogenomics": -1024.0}


def crops(cohort_name: str = DEVELOPMENT) -> Path:
    """Thorax crops at 1 mm with lung and GTV masks (written by data_prep)."""
    return ROOT / "data/processed" / cohort_name / "thorax_hu"
