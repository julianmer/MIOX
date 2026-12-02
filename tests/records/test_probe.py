####################################################################################################
#                                          test_probe.py                                           #
####################################################################################################
#                                                                                                  #
# Authors: J. P. Merkofer (j.p.merkofer@tue.nl)                                                    #
#                                                                                                  #
# Created: 19/11/26                                                                                #
#                                                                                                  #
# Purpose: The records' data probe notices what a norm and a sum cannot: values that swapped       #
#          places, changed sign or were conjugated, in the data and in the records of the other    #
#          kinds (samples, waveforms, meshes, streamlines, matrices, events, curves, peaks).       #
#                                                                                                  #
####################################################################################################


#*************#
#   imports   #
#*************#
from __future__ import annotations

import copy

import numpy as np
import pytest

# own
from miox import (
    FitResult,
    Format,
    NoiseCovariance,
    PhysioData,
    PriorSet,
    PulseSequence,
    RelaxationData,
    RFPulse,
    Surface,
    Tractogram,
)
from miox.data import Meta, Provenance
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


def _provenance() -> Provenance:
    return Provenance((), Format.UNKNOWN, "test", {})


def _physio(change=lambda d: d) -> PhysioData:
    data = np.random.default_rng(1).normal(size=(40, 2))
    return PhysioData(change(data), ("cardiac", "respiratory"), 100.0, 0.0, "", {}, Meta(),
                      _provenance())


def _rf(change=lambda p: p) -> RFPulse:
    phase = np.linspace(0, 180, 32)
    return RFPulse(np.hanning(32), change(phase), "relative", 1e-3, Meta(), _provenance())


def _surface(change=lambda f: f) -> Surface:
    vertices = np.random.default_rng(2).normal(size=(6, 3))
    faces = np.array([[0, 1, 2], [1, 2, 3], [2, 3, 4], [3, 4, 5]])
    return Surface(vertices, change(faces), "scanner", {}, {}, Meta(), _provenance())


def _tractogram(change=lambda p: p) -> Tractogram:
    points = np.random.default_rng(3).normal(size=(20, 3))
    return Tractogram(change(points), np.array([0, 8, 20]), "RAS", {}, {}, None, Meta(),
                      _provenance())


def _relaxation(change=lambda t: t) -> RelaxationData:
    times = np.linspace(1e-3, 0.5, 30)
    signal = np.exp(-np.linspace(1e-3, 0.5, 30) / 0.1)
    return RelaxationData(change(times), signal, "CPMG", Meta(), _provenance())


def _noise(change=lambda m: m) -> NoiseCovariance:
    a = np.random.default_rng(4).normal(size=(4, 4)) + 1j * np.random.default_rng(5).normal(
        size=(4, 4))
    return NoiseCovariance(change(a @ a.conj().T), [], None, None, None, Meta(), _provenance())


def _sequence(change=lambda e: e) -> PulseSequence:
    blocks = np.array([(10, 1), (20, 2)], dtype=[("duration", "<i8"), ("rf", "<i8")])
    events = {"rf": {1: {"amp": 250.0, "mag_id": 1, "phase_id": 2, "delay": 100},
                     2: {"amp": 500.0, "mag_id": 3, "phase_id": 4, "delay": 0}}}
    return PulseSequence("1.4.0", {"BlockDurationRaster": 1e-5}, blocks, change(events), {}, {},
                         {}, Meta(), _provenance())


def _fit(change=lambda c: c) -> FitResult:
    fit = np.exp(-((np.linspace(0, 4, 50) - 1.3) ** 2) / 0.01)
    return FitResult([], {}, {"fit": change(fit)}, Meta(), _provenance())


def _priors(change=lambda lines: lines) -> PriorSet:
    lines = [{"metabolite": f"M{i}", "ppm": 1.0 + i / 2, "area": 1.0 + i} for i in range(6)]
    return PriorSet(change(lines), Meta(), _provenance())


def _overwritten(events: dict) -> dict:
    events = copy.deepcopy(events)
    events["rf"] = {1: {"amp": 500.0, "mag_id": 3, "phase_id": 4, "delay": 0},
                    2: {"amp": 250.0, "mag_id": 1, "phase_id": 2, "delay": 100}}
    return events


def _moved_peak(lines: list[dict]) -> list[dict]:
    lines = copy.deepcopy(lines)
    lines[4]["ppm"], lines[5]["ppm"] = lines[5]["ppm"], lines[4]["ppm"]
    return lines


KINDS = {  # build(change) and a change that leaves counts, heads and sums as they were
    "physio samples after the third reversed": (_physio, lambda d: np.concatenate([d[:3],
                                                                                   d[:2:-1]])),
    "RF phase reversed": (_rf, lambda p: p[::-1]),
    "surface face winding flipped": (_surface, lambda f: f[:, ::-1]),
    "tractogram points after the second reversed": (_tractogram, lambda p: np.concatenate(
        [p[:2], p[:1:-1]])),
    "relaxation times x7 after the third": (_relaxation, lambda t: np.concatenate([t[:3],
                                                                                   t[3:] * 7])),
    "noise covariance off-diagonals zeroed": (_noise, lambda m: np.diag(np.diag(m))),
    "Pulseq event table overwritten": (_sequence, _overwritten),
    "fit curve reversed": (_fit, lambda c: c[::-1]),
    "prior peaks after the third swapped": (_priors, _moved_peak),
}


@pytest.mark.parametrize("kind", KINDS)
def test_probe_of_every_kind_notices_what_counts_heads_and_sums_do_not(kind):
    records, (build, change) = ReadRecords(), KINDS[kind]
    before = records._dataset(build())
    assert records.differences(before, records._dataset(build())) == []
    differences = records.differences(before, records._dataset(build(change)))
    assert differences != []
    assert all("_probe" in line.partition(": ")[0] for line in differences)
