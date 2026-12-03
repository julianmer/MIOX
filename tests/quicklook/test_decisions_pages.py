####################################################################################################
#                                     test_decisions_pages.py                                      #
####################################################################################################
#                                                                                                  #
# Authors: J. P. Merkofer (j.p.merkofer@tue.nl)                                                    #
#                                                                                                  #
# Created: 03/12/26                                                                                #
#                                                                                                  #
# Purpose: The spectrum page's default reference is the NIfTI-MRS one of the nucleus (4.65 ppm     #
#          without one, on the basis page too), 1H in-vivo data with an indirect dimension         #
#          (J-resolved) get the spectrum page, a single-coil water reference beside data with      #
#          coils corrects the eddy currents, samples that are not finite are drawn as zero with a  #
#          note, and the raw page of a 3-D acquisition shows the middle partition of the 3-D FFT.  #
####################################################################################################


#*************#
#   imports   #
#*************#
from __future__ import annotations

import re

import numpy as np
import pytest

# own
import miox
from miox import load, quicklook
from miox.data import BasisSet, MRSData, Provenance, RawData
from miox.meta import Meta
from miox.processing import RawPipeline, Spectral
from miox.quicklook import BasisPage, Page
from miox.quicklook_pages import RawPage
from miox.viewer import SpectrumView
from tests.conftest import PUBLIC_DATA

SW, SF, N = 2000.0, 123.2, 1024
T = np.arange(N) / SW
OSI = "osi2one/OSIIONE_Reference_System_Data_v1/OSIIONE_Reference_System_Data_v1/"


def line(ppm, amplitude=1.0):
    """A decaying line in FSL-MRS's orientation (ppm = 4.65 + f / sf)."""
    return amplitude * np.exp(2j * np.pi * (ppm - 4.65) * SF * T - np.pi * 6.0 * T)


def fid():
    """NAA and creatine as NIfTI-MRS stores them (the conjugate of FSL-MRS's orientation)."""
    return (line(2.01) + line(3.027, 0.8)).conj()


def noise(shape, seed=0, scale=0.01):
    rng = np.random.default_rng(seed)
    return scale * (rng.normal(size=shape) + 1j * rng.normal(size=shape))


def dataset(data, tags=(None, None, None), nucleus="1H", form=miox.Format.NIFTI_MRS,
            name="test", meta=None):
    meta = meta if meta is not None else Meta({})
    meta.set("SpectrometerFrequency", [SF], "test")
    if nucleus is not None:
        meta.set("ResonantNucleus", [nucleus], "test")
    return MRSData(data.reshape(1, 1, 1, *data.shape), 1 / SW, np.eye(4), meta,
                   Provenance((), form, "test", {}), tuple(tags), name=name)


def tabs(page: str) -> list[str]:
    return re.findall(r"<label for=t\d+>([^<]+)</label>", page)


#*******************************#
#   reference of the nucleus   #
#*******************************#
@pytest.mark.parametrize("nucleus, ppm", [("1H", 4.65), ("2H", 4.8), ("13C", 0.0), ("31P", 0.0),
                                          ("23Na", 0.0), (None, 4.65)])
def test_the_spectrum_page_takes_the_nifti_mrs_reference_of_the_nucleus(nucleus, ppm):
    page = Page([dataset(fid(), nucleus=nucleus)], "t")
    assert page.reference == ppm
    x = page.axis(2 * N)
    assert np.isclose((x[0] + x[-1]) / 2, ppm)  # 0 Hz at the reference


def test_a_stated_reference_wins_over_the_nucleus_default():
    meta = Meta({})
    meta.set("ReferencePPM", 3.0, "test")
    assert Page([dataset(fid(), nucleus="2H", meta=meta)], "t").reference == 3.0


@pytest.mark.parametrize("nucleus", ["2H", None])
def test_the_viewer_draws_raw_and_processed_on_the_page_reference(nucleus):
    view = SpectrumView(dataset(fid() + noise((N,)), nucleus=nucleus))
    assert view.reference == view.page.reference == Page.default_reference(nucleus)


@pytest.mark.parametrize("nucleus, ppm", [("2H", 4.8), (None, 4.65), ("31P", 0.0)])
def test_the_basis_page_takes_the_same_reference(nucleus, ppm):
    meta = Meta({})
    meta.set("SpectrometerFrequency", [SF], "test")
    if nucleus is not None:
        meta.set("ResonantNucleus", [nucleus], "test")
    data = np.stack([fid(), 0.5 * fid()], axis=-1).reshape(1, 1, 1, N, 2)
    basis = BasisSet(data, 1 / SW, np.eye(4), meta,
                     Provenance((), miox.Format.OSPREY_BASIS, "test", {}), ("DIM_USER_0",),
                     {5: {"header": {"Metabolite": ["NAA", "half"]}}})
    x, _, _ = BasisPage(basis, "basis").spectra
    assert x.size and np.isin(x, Spectral.ppm_axis(2 * N, SW, SF, ppm)).all()


#*************************#
#   J-resolved 1H data   #
#*************************#
def jpress(form=miox.Format.NIFTI_MRS, nucleus="1H", meta=None):
    """Eight echo-time increments of NAA and creatine, the first the strongest."""
    increments = fid()[:, None] * np.exp(-np.arange(8) / 4.0)[None] + noise((N, 8))
    return dataset(increments, ("DIM_INDIRECT_0", None, None), nucleus, form, meta=meta)


def test_1h_in_vivo_j_resolved_data_get_the_spectrum_page():
    page = quicklook.page([jpress()], "jpress.nii.gz")
    assert tabs(page)[0] == "Spectrum" and "Rows" not in tabs(page)
    assert "first of 8 increments" in page and "shifted to creatine at 3.027 ppm" in page


@pytest.mark.parametrize("label", ["TopSpin 1H", "solvent stated", "31P in vivo", "no nucleus"])
def test_nmr_and_other_nuclei_with_an_indirect_dimension_keep_their_rows(label):
    solvent = Meta({})
    solvent.set("Solvent", "D2O", "test")
    d = {"TopSpin 1H": lambda: jpress(miox.Format.TOPSPIN),
         "solvent stated": lambda: jpress(meta=solvent),
         "31P in vivo": lambda: jpress(nucleus="31P"),
         "no nucleus": lambda: jpress(nucleus=None)}[label]()
    assert tabs(quicklook.page([d], "ser"))[0] == "Rows"


@pytest.mark.skipif(not (PUBLIC_DATA / "nifti_mrs_examples/example_07.nii.gz").exists(),
                    reason="NIfTI-MRS examples not fetched")
@pytest.mark.parametrize("name", ["example_07.nii.gz", "example_08.nii.gz"])
def test_the_nifti_mrs_j_resolved_examples_get_the_spectrum_page(name):
    """Incremented echo times of 4 coils: the first echo time, coils combined, processed."""
    datasets = load(PUBLIC_DATA / "nifti_mrs_examples" / name)
    page = quicklook.page(datasets, name)
    assert tabs(page) == ["Spectrum", "Coils", "Averages", "Water", "Details"]
    assert "first of 10 increments" in page and "4 coils combined (wSVD)" in page


#***************************************#
#   single-coil water, data with coils   #
#***************************************#
EDDY = np.exp(1j * 2.0 * np.exp(-T / 0.03))  # an eddy-current phase, decaying over the FID


def coil_data(eddy=1.0):
    """4 coils x 8 transients (B, V, C, D, T) in FSL-MRS's orientation."""
    gains = np.array([1.0, 0.7j, -0.5, 0.3 + 0.3j])
    x = (line(2.01) + line(3.027, 0.8)) * eddy
    data = x[None, None] * gains[:, None, None] * np.ones((1, 8, 1))
    return (data + noise(data.shape, 1, 0.002))[None, None]


def single_water(eddy=1.0):
    water = 1000 * line(4.65) * eddy
    return (water + noise(water.shape, 2, 0.002))[None, None, None, None]  # (1, 1, 1, 1, T)


def test_a_single_coil_water_corrects_the_eddy_currents_of_data_with_coils():
    pipeline = RawPipeline(SW, SF, ecc_without_water=False)  # as the page runs it
    result = pipeline.run(coil_data(EDDY), single_water(EDDY))
    assert result.water is not None and np.shape(result.water) == (1, 1, 1, 1, N)
    assert "eddy currents corrected (water, smoothed phase)" in result.steps
    assert "water reference of one coil: coils weighted from the data" in result.steps
    alone = pipeline.run(coil_data(EDDY))
    assert np.allclose(np.asarray(result.weights), np.asarray(alone.weights))  # from the data
    clean = pipeline.run(coil_data())  # no eddy currents, nothing to correct
    spec = lambda r: Spectral.fid_to_spec(np.asarray(r.fid).reshape(-1)).real  # noqa: E731
    error = lambda r: np.linalg.norm(spec(r) - spec(clean)) / np.linalg.norm(spec(clean))  # noqa: E731
    assert error(result) < 0.05 < error(alone)  # corrected with the water, not without


def test_water_of_other_coil_counts_is_still_not_used():
    water = np.repeat(single_water(), 2, axis=2)  # 2 coils beside 4
    result = RawPipeline(SW, SF, ecc_without_water=False).run(coil_data(), water)
    assert result.water is None
    assert "water reference of 2 coils, the data of 4: not used, coils weighted from the data" \
        in result.steps


def test_the_page_uses_a_single_coil_water_reference_beside_data_with_coils():
    data = np.transpose(coil_data(EDDY)[0, 0], (2, 0, 1)).conj()  # (T, C, D) as stored
    water = single_water(EDDY).reshape(-1).conj()
    page = quicklook.page([dataset(data, ("DIM_COIL", "DIM_DYN", None)),
                           dataset(water, name="test_ref")], "t")
    assert "eddy currents corrected (water, smoothed phase)" in page
    assert "No water reference" not in page


#***********************#
#   samples not finite   #
#***********************#
def test_samples_not_finite_are_drawn_as_zero_with_a_note():
    data = fid()[:, None, None] * np.ones((1, 4, 8)) + noise((N, 4, 8), 3)
    broken = np.where((np.arange(N) == 5)[:, None, None], np.nan, data)
    broken[9, 1, 2] = np.inf
    tags = ("DIM_COIL", "DIM_DYN", None)
    d = dataset(broken, tags)
    page = quicklook.page([d], "t")
    assert tabs(page) == ["Spectrum", "Coils", "Averages", "Water", "Details"]
    assert "33 samples not finite (NaN or infinite): set to zero" in page
    assert "Processing failed" not in page and "could not be drawn" not in page
    assert np.isnan(d.data[0, 0, 0, 5]).all()  # the dataset itself is left as read
    zeroed = np.where(np.isfinite(broken), broken, 0)
    shown, expected = Page([d], "t").curves(), Page([dataset(zeroed, tags)], "t").curves()
    assert all(np.allclose(a[2], b[2]) and np.isfinite(a[2]).all()
               for a, b in zip(shown, expected, strict=True))


def test_a_water_reference_not_finite_is_named():
    water = 1000 * line(4.65).conj() + noise((N,), 4)
    water[0] = np.nan
    page = quicklook.page([dataset(fid() + noise((N,))), dataset(water, name="test_ref")], "t")
    assert "water reference: 1 sample not finite (NaN or infinite): set to zero" in page
    assert "eddy currents corrected (water, smoothed phase)" in page


def test_unprocessed_data_not_finite_name_it_beside_the_spectrum():
    data = fid() + noise((N,))
    data[3] = np.inf
    d = dataset(data)
    d.dwelltime = None
    page = quicklook.page([d], "t")
    assert tabs(page) == ["Spectrum", "FID", "Details"]
    assert "1 sample not finite (NaN or infinite): set to zero, nothing processed" in page


#********************#
#   3-D raw k-space   #
#********************#
def raw_3d(volume: np.ndarray) -> RawData:
    """The k-space of ``volume`` (partitions, lines, samples), one coil, one readout per
    partition and line, as ISMRMRD stores it."""
    k = np.fft.fftshift(np.fft.fftn(np.fft.ifftshift(volume)))
    partitions, lines, samples = k.shape
    headers = np.zeros(partitions * lines, dtype=RawData.HEADER)
    headers["idx"]["kspace_encode_step_2"] = np.repeat(np.arange(partitions), lines)
    headers["idx"]["kspace_encode_step_1"] = np.tile(np.arange(lines), partitions)
    headers["number_of_samples"] = samples
    data = k.reshape(-1, 1, samples).astype(np.complex64)
    return RawData(data, headers, Meta(), Provenance((), miox.Format.ISMRMRD, "test", {}), "3d")


def test_the_raw_page_of_a_3d_acquisition_shows_the_middle_partition():
    rng = np.random.default_rng(5)
    volume = rng.random((8, 12, 16))  # every partition different
    raw = raw_3d(volume)
    image, note = RawPage.plain_image(raw)
    assert np.allclose(image / 8, volume[4], atol=1e-4)  # the middle of 8, not their projection
    assert note == "middle partition, as stored"
    assert np.allclose(RawPage.plain_image(raw, {"partition": 0})[0], image)
    page = RawPage(raw, "3d").html()
    assert "plain 3-D FFT, root sum of squares over coils" in page
    assert "partition 5 of 8" in page  # the k-space drawn: the central partition


def test_a_single_partition_keeps_the_2d_fft():
    rng = np.random.default_rng(6)
    volume = rng.random((1, 12, 16))
    image, note = RawPage.plain_image(raw_3d(volume))
    assert np.allclose(image, volume[0], atol=1e-4) and note == "as stored"
    assert "plain 2-D FFT" in RawPage(raw_3d(volume), "2d").html()


@pytest.mark.skipif(not (PUBLIC_DATA / OSI).exists(), reason="OSI2 ONE data not fetched")
@pytest.mark.parametrize("scan", ["2026-07-23-112655-tse_3d_PDw_100px_CaliberMRI",
                                  "2026-07-23-114223-tse_3d_T1w_100px_CaliberMRI"])
def test_the_middle_partition_is_the_scanners_middle_slice(scan):
    """The OSI2 ONE 3-D TSE: of the 100 slices the scanner reconstructed, the middle one is the
    most like the page's image (the scanner's volume has the partitions along its last axis)."""
    raw = next(d for d in load(PUBLIC_DATA / OSI / scan / "ismrmrd_data.h5")
               if isinstance(d, RawData))
    reference = np.abs(np.asarray(load(PUBLIC_DATA / OSI / scan / "image_magnitude.dcm")[0].data,
                                  dtype=np.float64))

    def similarity(a, b):
        a, b = a.ravel() - a.mean(), b.ravel() - b.mean()
        return float(a @ b / np.linalg.norm(a) / np.linalg.norm(b))

    image, _ = RawPage.plain_image(raw)
    slices = [similarity(image, reference[:, :, z]) for z in range(reference.shape[2])]
    assert abs(int(np.argmax(slices)) - 50) <= 1 and max(slices) > 0.7
