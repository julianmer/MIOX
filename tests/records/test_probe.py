####################################################################################################
#                                          test_probe.py                                           #
####################################################################################################
#                                                                                                  #
# Authors: J. P. Merkofer (j.p.merkofer@tue.nl)                                                    #
#                                                                                                  #
# Created: 19/11/26                                                                                #
#                                                                                                  #
# Purpose: The records' data probe notices what a norm and a sum cannot: values that swapped       #
#          places, changed sign or were conjugated.                                                #
#                                                                                                  #
####################################################################################################


#*************#
#   imports   #
#*************#
from __future__ import annotations

import numpy as np
import pytest

# own
from tests.records.records import ReadRecords


def _data() -> np.ndarray:
    """(points, coils, transients) of decaying lines, each coil and transient its own."""
    rng = np.random.default_rng(7)
    t = np.arange(256)[:, None, None]
    lines = np.exp((2j * np.pi * rng.uniform(0.01, 0.2, (1, 4, 8)) - 0.02) * t)
    return (lines * rng.uniform(0.5, 2.0, (1, 4, 8))).astype(np.complex64)


CHANGES = {
    "two transients swapped": lambda d: d[:, :, [1, 0, 2, 3, 4, 5, 6, 7]],
    "coils reordered": lambda d: d[:, ::-1],
    "every second transient negated": lambda d: d * np.where(np.arange(8) % 2, -1, 1),
    "all coils but the first conjugated": lambda d: np.concatenate([d[:, :1], d[:, 1:].conj()], 1),
    "points from the fifth on reversed": lambda d: np.concatenate([d[:4], d[:3:-1]]),
    "conjugated": np.conj,
    "sign": np.negative,
}


@pytest.mark.parametrize("change", CHANGES)
def test_probe_notices_what_the_norm_does_not(change):
    records, data = ReadRecords(), _data()
    changed = CHANGES[change](data)
    assert np.linalg.norm(changed) == pytest.approx(np.linalg.norm(data), rel=1e-6)
    before = {"data_probe": records.probe(data)}
    assert records.differences(before, {"data_probe": records.probe(changed)}) != []
    assert records.differences(before, {"data_probe": records.probe(data.copy())}) == []


def test_probe_of_an_image_changes_with_a_flipped_axis_and_ignores_values_not_finite():
    records = ReadRecords()
    image = np.random.default_rng(3).uniform(0, 1, (12, 10, 6)).astype(np.float32)
    before = {"data_probe": records.probe(image)}
    for axis in range(3):
        flipped = {"data_probe": records.probe(np.flip(image, axis))}
        assert records.differences(before, flipped) != []
    holes = image.copy()
    holes[0, 0, 0] = np.nan
    assert all(np.isfinite(records.probe(holes)))
    assert records.probe(np.zeros((3, 3))) == [0.0, 0.0]
