"""Only the data-dependent tests require the separately distributed settings."""
import csv
from pathlib import Path

import pytest


@pytest.fixture
def heart_calibration():
    path = Path(__file__).resolve().parents[1] / 'settings' / 'heart_only'
    with (path / 'round1_heart_calibration.csv').open(encoding='utf-8-sig', newline='') as f:
        header = next(csv.reader(f))
    if 'prior_h_model' not in header and not (path / 'prior_h_v1').exists():
        pytest.skip('Requires the separate H heart calibration package. See README.md.')
    return path
