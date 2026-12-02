####################################################################################################
#                                        test_part5_pages.py                                       #
####################################################################################################
#                                                                                                  #
# Authors: J. P. Merkofer (j.p.merkofer@tue.nl)                                                    #
#                                                                                                  #
# Created: 02/12/26                                                                                #
#                                                                                                  #
# Purpose: Pages of large data within bounds: a tractogram of 200000 streamlines, an int16 volume  #
#          drawn plane by plane as stored, the water test and the Coils tab without a copy of a    #
#          condition; the Coils tab and the header line name what they show (first edit condition, #
#          group A, groups found); a basis set with a zero dwell time and water outside the        #
#          spectrum keep their page.                                                               #
#                                                                                                  #
####################################################################################################


#*************#
#   imports   #
#*************#
from __future__ import annotations

import tracemalloc

import numpy as np

# own
import miox
from miox import quicklook
from miox.data import BasisSet, MRImage, MRSData, Provenance
from miox.meta import Meta
from miox.processing import RawPipeline
from miox.quicklook import ImagePage, Page, Water

SW, SF, N = 2000.0, 123.2, 1024


def line(ppm, amplitude=1.0, sw=SW, n=N, reference=4.65):
    """A decaying line in FSL-MRS's orientation (ppm = reference + f / SF)."""
    t = np.arange(n) / sw
    return amplitude * np.exp(2j * np.pi * (ppm - reference) * SF * t - np.pi * 6.0 * t)


def fid():
    """NAA and creatine as NIfTI-MRS stores them (the conjugate of FSL-MRS's orientation)."""
    return (line(2.01) + line(3.027, 0.8)).conj()


def noise(shape, seed=0, scale=0.01):
    rng = np.random.default_rng(seed)
    return scale * (rng.normal(size=shape) + 1j * rng.normal(size=shape))


def dataset(data, tags=(None, None, None), dwell=1 / SW, meta=None, name="test"):
    meta = meta if meta is not None else Meta({})
    meta.set("SpectrometerFrequency", [SF], "test")
    meta.set("ResonantNucleus", ["1H"], "test")
    return MRSData(data.reshape(1, 1, 1, *data.shape), dwell, np.eye(4), meta,
                   Provenance((), miox.Format.NIFTI_MRS, "test", {}), tuple(tags), name=name)


def peak(call) -> tuple[object, int]:
    """What call() returns and the most memory it held at once (bytes)."""
    tracemalloc.start()
    try:
        return call(), tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()


#*****************#
#   large data   #
#*****************#
def test_a_large_tractogram_is_drawn_in_bounded_memory():
    """200000 streamlines of 100 points in 0.5 mm steps: only the 20000 drawn are held in double
    precision, once for the three views."""
    rng = np.random.default_rng(0)
    n, k = 200_000, 100
    step = rng.standard_normal((n, k, 3), dtype=np.float32)
    step *= 0.5 / np.linalg.norm(step, axis=2, keepdims=True)
    points = np.cumsum(step, axis=1, out=step)
    points += rng.uniform(-50, 50, (n, 1, 3)).astype(np.float32)
    tract = miox.Tractogram(points.reshape(-1, 3), np.arange(0, n * k + 1, k), "RAS mm", {}, {},
                            None, Meta(), Provenance((), miox.Format.TCK, "test", {}), "big")
    page, held = peak(lambda: quicklook.page([tract], "big.tck"))
    assert "Every streamline (20000 of 200000) projected" in page
    assert held < 800 * 2 ** 20  # every point in double precision for each view: over 1 GiB


def test_an_int16_volume_is_drawn_plane_by_plane_as_stored():
    """The volume is never held in double precision (four times its size); the pixels are those
    of the same values in double precision."""
    data = np.random.default_rng(0).integers(-2000, 30000, (256, 256, 256), dtype=np.int16)
    affine = np.diag([-1.0, 1.2, 0.9, 1.0])

    def image(values):
        return MRImage(values, affine, Meta(), Provenance((), miox.Format.NIFTI, "test", {}), "t1")

    _, held = peak(lambda: ImagePage(image(data), "t1.nii").html())
    assert held < data.nbytes
    small = data[:40, :50, :30]
    assert (ImagePage(image(small), "t1.nii").html()
            == ImagePage(image(small.astype(np.float64)), "t1.nii").html())


def test_the_water_test_and_the_coils_tab_copy_no_condition():
    """8 coils x 128 transients x 2048 points: a condition in double precision is 32 MiB; the
    water test and the Coils tab take it coil by coil."""
    gains = np.random.default_rng(1).uniform(0.5, 1, (1, 8, 1))
    data = ((line(2.01, n=2048) + line(3.027, 0.8, n=2048)).conj()[:, None, None] * gains
            + noise((2048, 8, 128))).astype(np.complex64)
    page = Page([dataset(data, ("DIM_COIL", "DIM_DYN", None))], "svs.dat")
    condition = 8 * 128 * 2048 * 16
    dominates, held = peak(lambda: Water.dominates(page.prepared))
    assert not dominates and held < condition / 2
    pane, held = peak(page.coils_pane)
    assert "<title>coil 8 · weight" in pane and held < condition / 2


#*************************#
#   what a pane shows   #
#*************************#
def test_the_coils_tab_and_the_header_name_the_condition_shown():
    coils = np.random.default_rng(2).uniform(0.5, 1, (1, 4, 1, 1))
    edited = (np.stack([fid(), 0.5 * fid()], axis=1)[:, None, None, :] * coils
              + noise((N, 4, 8, 2)))
    page = Page([dataset(edited, ("DIM_COIL", "DIM_DYN", "DIM_EDIT"))], "mega.dat").html()
    assert "4 coils (first edit condition), each times its wSVD weight" in page
    assert "2 edit conditions" in page
    off, on = fid(), line(3.027, 0.8).conj()  # no NAA in every second transient
    alternating = (np.stack([off if k % 2 == 0 else on for k in range(16)], axis=1)[:, None]
                   * coils[..., 0] + noise((N, 4, 16)))
    page = Page([dataset(alternating, ("DIM_COIL", "DIM_DYN", None))], "mega.sdat").html()
    assert "transients alternate in 2 groups (found in the data)" in page
    assert "4 coils (group A), each times its wSVD weight" in page
    assert "2 groups found" in page and "edit conditions" not in page
    plain = Page([dataset(off[:, None, None] * coils[..., 0] + noise((N, 4, 16)),
                          ("DIM_COIL", "DIM_DYN", None))], "press.sdat").html()
    assert "4 coils, each times its wSVD weight" in plain and "groups found" not in plain


#*****************************#
#   pages that stay drawn   #
#*****************************#
def test_a_basis_set_with_a_zero_dwell_time_keeps_its_page():
    meta = Meta({})
    meta.set("SpectrometerFrequency", [SF], "test")
    meta.set("ResonantNucleus", ["1H"], "test")
    data = np.stack([fid(), 0.5 * fid()], axis=-1).reshape(1, 1, 1, N, 2)
    basis = BasisSet(data, 0.0, np.eye(4), meta,
                     Provenance((), miox.Format.LCMODEL_BASIS, "test", {}), ("DIM_USER_0",),
                     {5: {"header": {"Metabolite": ["NAA", "half"]}}})
    page = quicklook.page([basis], "zero.basis")
    assert "The file states no dwell time or frequency." in page
    assert "could not be drawn" not in page


def test_water_outside_the_spectrum_is_left_unphased():
    """300 Hz around 3 ppm (1.8-4.2 ppm): creatine is shifted and phased, the water window
    4.55-4.7 ppm holds no point, so water is not phased; the step says so."""
    sw, reference = 300.0, 3.0
    data = (line(3.027, sw=sw, reference=reference)
            + line(2.01, sw=sw, reference=reference)).reshape(1, 1, 1, 1, N)
    water = (10 * line(4.0, sw=sw, reference=reference)).reshape(1, 1, 1, 1, N)
    pipeline = RawPipeline(sw, SF, True, reference, ecc_without_water=False)
    steps = pipeline.run(data, water).steps
    assert "shifted to creatine at 3.027 ppm" in steps
    assert "water reference not phased: no point of its spectrum lies in 4.55-4.7 ppm" in steps
    result = pipeline.run_water(water)
    assert "not phased: no point of the spectrum lies in 4.55-4.7 ppm" in result.steps
    assert result.phase is None
    meta = Meta({})
    meta.set("ReferencePPM", reference, "test")
    scan = Page([dataset(water.reshape(N).conj(), dwell=1 / sw, meta=meta, name="scan_ref")],
                "scan_ref.dat")
    assert scan.water_scan and scan.failure is None
    assert "not phased: no point of the spectrum lies in 4.55-4.7 ppm" in scan.html()
