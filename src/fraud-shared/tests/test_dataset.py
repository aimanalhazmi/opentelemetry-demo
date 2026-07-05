"""Tests for the dataset splits."""

import pandas as pd

from fraud_shared.dataset import labelColumn, stratifiedSample


def testStratifiedSampleKeepsFraudRatio():
    rows = [{"Transaction ID": str(i), labelColumn: 1 if i < 50 else 0} for i in range(1000)]
    frame = pd.DataFrame(rows)

    sample = stratifiedSample(frame, 200)
    assert len(sample) == 200
    assert abs(sample[labelColumn].mean() - 0.05) < 0.005
