####################################################################################################
#                                   test_processing_backends.py                                    #
####################################################################################################
#                                                                                                  #
# Authors: J. P. Merkofer (j.p.merkofer@tue.nl)                                                    #
#                                                                                                  #
# Created: 03/12/26                                                                                #
#                                                                                                  #
# Purpose: The raw pipeline on PyTorch, JAX and TensorFlow arrays gives what it gives on NumPy:    #
#          the same steps and the same FIDs for multi-coil data with a water reference and for a   #
#          water scan. Each backend that is not installed is skipped.                              #
#                                                                                                  #
####################################################################################################


#*************#
#   imports   #
#*************#
from __future__ import annotations

import numpy as np
import pytest
from nifti_mrs_plus import ops

# own
from miox.processing import RawPipeline

pytestmark = pytest.mark.backends

SW, SF, N = 2000.0, 123.2, 1024
T = np.arange(N) / SW


def peaks(shift_hz=0.0, phase=0.0):
    """NAA, creatine and choline (FSL-MRS convention: ppm = 4.65 + f / SF)."""
    fid = sum(a * np.exp(2j * np.pi * ((ppm - 4.65) * SF + shift_hz) * T - np.pi * 6 * T)
              for ppm, a in ((2.01, 1.0), (3.027, 0.8), (3.2, 0.6)))
    return fid * np.exp(1j * phase)


def to_backend(name, x):
    if name == "torch":
        torch = pytest.importorskip("torch")
        return torch.as_tensor(x)
    if name == "jax":
        jax = pytest.importorskip("jax")
        jax.config.update("jax_enable_x64", True)  # complex128 as in NumPy
        return jax.numpy.asarray(x)
    tf = pytest.importorskip("tensorflow")
    return tf.constant(x)


def data():
    """Four coils, eight drifting transients (one corrupted), a water reference with coils."""
    rng = np.random.default_rng(5)
    sensitivity = rng.uniform(0.2, 1, 4) * np.exp(1j * rng.uniform(-np.pi, np.pi, 4))
    transients = np.stack([peaks(4.0 + rng.normal(0, 1), rng.normal(0, 0.3)) for _ in range(8)])
    transients[3] = peaks(40.0, 2.0)
    x = (sensitivity[:, None, None] * transients[None])[None, None]
    x = x + 0.003 * (rng.normal(size=x.shape) + 1j * rng.normal(size=x.shape))
    water = 50 * np.exp(2j * np.pi * 4.0 * T - np.pi * 6 * T)
    w = (sensitivity[:, None] * water[None])[None, None, :, None]
    return x, w


def same(result, expected):
    for name in ("fid", "water", "weights", "phi", "eps", "keep", "shift_hz", "phase"):
        a, b = getattr(result, name), getattr(expected, name)
        assert (a is None) == (b is None), name
        if b is not None:
            assert np.allclose(np.asarray(ops.to_numpy(a)), b, rtol=1e-6, atol=1e-9), name
    assert result.steps == expected.steps


@pytest.mark.parametrize("name", ["torch", "jax", "tensorflow"])
def test_pipeline_on_backend_equals_numpy(name):
    x, w = data()
    xb, wb = to_backend(name, x), to_backend(name, w)
    expected = RawPipeline(SW, SF).run(x, w)
    assert not expected.keep[0, 3] and "4 coils combined" in expected.steps[0]
    same(RawPipeline(SW, SF).run(xb, wb), expected)


@pytest.mark.parametrize("name", ["torch", "jax", "tensorflow"])
def test_water_scan_on_backend_equals_numpy(name):
    x, w = data()
    scan = np.repeat(w, 4, axis=3) * np.exp(1j * np.linspace(-0.3, 0.3, 4))[:, None]
    scanb = to_backend(name, scan)
    expected = RawPipeline(SW, SF).run_water(scan)
    same(RawPipeline(SW, SF).run_water(scanb), expected)
