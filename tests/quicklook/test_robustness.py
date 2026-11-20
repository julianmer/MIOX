####################################################################################################
#                                        test_robustness.py                                        #
####################################################################################################
#                                                                                                  #
# Authors: J. P. Merkofer (j.p.merkofer@tue.nl)                                                    #
#                                                                                                  #
# Created: 19/11/26                                                                                #
#                                                                                                  #
# Purpose: The Quick Look page on data that strain it: large data are processed a condition at a   #
#          time and never copied whole, many transients are pooled and the page says so, only the  #
#          voxels drawn are processed, files over the size limit get a page without being read,    #
#          noiseless coils are weighted without whitening, a water reference with coils is         #
#          combined, and rows of data with further dimensions are named by what they are.          #
#                                                                                                  #
####################################################################################################


#*************#
#   imports   #
#*************#
from __future__ import annotations

import numpy as np
import pytest

# own
import miox
from miox import quicklook
from miox.cli import main
from miox.data import MRSData, Provenance
from miox.meta import Meta
from miox.processing import RawPipeline, Spectral
from miox.quicklook import Page, Prepared
from miox.quicklook_pages import RowsPage
from miox.viewer import SpectrumView

SW, SF, N = 2000.0, 123.2, 1024
T = np.arange(N) / SW


def line(ppm=3.027, amplitude=1.0, decay=6.0):
    """A decaying line in FSL-MRS's orientation (ppm = 4.65 + f / SF)."""
    return amplitude * np.exp(2j * np.pi * (ppm - 4.65) * SF * T - np.pi * decay * T)


def fid():
    """NAA and creatine as NIfTI-MRS stores them (the conjugate of FSL-MRS's orientation)."""
    return (line(2.01) + line(3.027, 0.8)).conj()


def dataset(data, tags=(None, None, None), name="test"):
    meta = Meta({})
    meta.set("SpectrometerFrequency", [SF], "test")
    meta.set("ResonantNucleus", ["1H"], "test")
    shape = data.shape if data.ndim > 3 and not any(tags) else (1, 1, 1, *data.shape)
    return MRSData(data.reshape(shape), 1 / SW, np.eye(4), meta,
                   Provenance((), miox.Format.NIFTI_MRS, "test", {}), tuple(tags), name=name)


def noise(shape, seed=0, scale=0.01):
    rng = np.random.default_rng(seed)
    return scale * (rng.normal(size=shape) + 1j * rng.normal(size=shape))


def test_conditions_are_views_of_the_stored_data():
    data = (fid()[:, None, None] * np.ones((1, 4, 8)) + noise((N, 4, 8))).astype(np.complex64)
    d = dataset(data, ("DIM_COIL", "DIM_DYN", None))
    prepared = Prepared(d)
    assert all(np.shares_memory(part, d.data) for part in prepared.conditions.parts)
    assert prepared.conditions.shape == (1, 1, 1, 4, 8, N)
    one = prepared.conditions[0, 0, 0, 2, 5]  # conjugated, double precision, only this FID
    assert one.dtype == np.complex128 and np.array_equal(one, data[:, 2, 5].conj())


def test_many_transients_are_pooled_and_the_page_says_so(monkeypatch):
    data = fid()[:, None] * np.ones((1, 24)) + noise((N, 24))
    d = dataset(data, ("DIM_DYN", None, None))
    plain = Page([d], "plain").html()
    assert "pooled" not in plain and "24 transients aligned" in plain
    monkeypatch.setattr(quicklook, "TRANSIENTS", 10)
    page = Page([d], "pooled")
    assert page.prepared.pool == 3 and page.prepared.condition(0).shape == (1, 1, 1, 8, N)
    block = data[:, 3:6].mean(axis=1).conj()
    assert np.allclose(page.prepared.condition(0)[0, 0, 0, 1], block)
    text = page.html()
    assert "24 transients pooled in blocks of 3" in text and "8 transients aligned" in text
    assert "8 transients (each the mean of a block of 3 acquired ones)" in text
    assert "24 transients" in page.facts()  # the facts count what was acquired


def test_only_the_voxels_drawn_are_processed(monkeypatch):
    rng = np.random.default_rng(3)
    spatial = (6, 5, 3)
    gains = rng.uniform(0.5, 1.5, spatial)
    data = gains[..., None] * fid() + noise(spatial + (N,), 4)
    d = dataset(data, name="grid")  # (6, 5, 3, T): a grid of single FIDs
    monkeypatch.setattr(quicklook, "GRID", 4)
    page, whole = Page([d], "grid"), Page([d], "grid", every_voxel=True)
    assert np.shape(page.results[0].fid)[1] == 4 * 4  # the 4 x 4 around the centre, one slice
    assert np.shape(whole.results[0].fid)[1] == 6 * 5 * 3
    assert page.prepared.focus_index == whole.prepared.focus_index == (3, 2, 1)
    assert np.array_equal(page.focus(page.results[0].fid), whole.focus(whole.results[0].fid))
    drawn = page.prepared.window(np.asarray(page.results[0].fid)[0, :, 0, 0])
    full = whole.prepared.window(np.asarray(whole.results[0].fid)[0, :, 0, 0])
    assert drawn.shape == (4, 4, N) and np.array_equal(drawn, full)
    assert page.grid_pane() == whole.grid_pane() and "voxels 1-4 x 0-3 of 6 x 5" in page.html()
    view = SpectrumView(d)  # the viewer steps through every voxel
    assert np.shape(view.page.results[0].fid)[1] == 6 * 5 * 3


def test_a_file_over_the_limit_gets_a_page_without_being_read(tmp_path, monkeypatch, capsys):
    import nibabel as nib

    path = tmp_path / "svs.nii.gz"
    image = nib.Nifti2Image(fid().astype(np.complex64).reshape(1, 1, 1, -1), np.eye(4))
    image.header.set_intent(0, name="mrs_v0_9")
    image.header["pixdim"][4] = 1 / SW
    extension = b'{"SpectrometerFrequency": [123.2], "ResonantNucleus": ["1H"]}'
    image.header.extensions.append(nib.nifti1.Nifti1Extension(44, extension))
    image.to_filename(path)
    out = tmp_path / "page.html"
    assert main(["preview", str(path), "--to", str(out)]) == 0
    assert ">Spectrum</label>" in out.read_text()
    monkeypatch.setattr(quicklook, "PREVIEW_LIMIT", 100)

    def unread(*args, **kwargs):
        raise AssertionError("the file was read")

    monkeypatch.setattr("miox.readers.Loader.load", unread)
    assert main(["preview", str(path), "--to", str(out)]) == 0
    page = out.read_text()
    assert "too large for a preview" in page and f"miox view {path}" in page
    assert ">Spectrum</label>" not in page and "<td>Format</td><td>nifti mrs</td>" in page
    assert main(["preview", str(path), "--to", str(tmp_path / "figure.pdf")]) == 2
    assert "too large for a preview" in capsys.readouterr().err


def peak_ppm(result) -> float:
    spec = np.abs(Spectral.fid_to_spec(np.asarray(result.fid).reshape(-1)))
    return float(Spectral.ppm_axis(N, SW, SF)[spec.argmax()])


@pytest.mark.parametrize("gains", [(1.0, 0.5), (1.0, 1.0), (1.0, 0.6j)])
def test_noiseless_coils_are_weighted_without_whitening(gains):
    """Without noise the covariance of the FIDs' tail is rounding error: perturbing the data by
    1e-16 of their values must not move the processed peak."""
    clean = (line(decay=2.0)[None, None] * np.array(gains)[:, None, None]
             * np.ones((1, 2, 1)))[None, None]  # (1, 1, 2 coils, 2 transients, T)
    pipeline = RawPipeline(SW, SF, ecc_without_water=False)
    peaks = []
    for seed in range(6):
        rng = np.random.default_rng(seed)
        result = pipeline.run(clean * (1 + 1e-16 * rng.normal(size=clean.shape)))
        peaks.append(peak_ppm(result))
    assert np.ptp(peaks) < 0.02 and abs(peaks[0] - 3.027) < 0.02
    assert ("coils weighted without noise whitening (the FIDs' last tenth holds no noise)"
            in result.steps)
    noisy = pipeline.run(clean + noise(clean.shape, 1, 1e-3))
    assert not any("whitening" in step for step in noisy.steps)
    assert abs(peak_ppm(noisy) - 3.027) < 0.02


def test_water_with_coils_is_combined_for_data_with_one_coil():
    data = ((line(2.01) + line(3.027, 0.8))[None, None, None, None]
            + noise((1, 1, 1, 1, N), 5))
    gains = np.array([0.02j, 1.0, -0.7j])  # the first coil sees next to nothing
    water = (1000 * line(4.65)[None, None] * gains[:, None, None])[None, None]
    water = water + noise(water.shape, 6)
    result = RawPipeline(SW, SF).run(data, water)
    assert "water reference: 3 coils combined with its own weights (wSVD)" in result.steps
    assert np.shape(result.fid) == (1, 1, 1, 1, N) and np.shape(result.water) == (1, 1, 1, 1, N)
    combined = np.asarray(result.water).reshape(-1)
    assert np.abs(combined[0]) > 0.9 * 1000 * np.linalg.norm(gains)  # every coil, in phase


def test_rows_of_data_with_coils_are_named_by_their_dimensions():
    increments = np.stack([fid() * (1 + k) for k in range(5)], axis=1)  # (T, 5)
    plain = RowsPage(dataset(increments, ("DIM_INDIRECT_0", None, None)), "ser")
    assert plain.mixed() == "" and "one row per increment" in plain.rows_pane()
    coils = increments[:, :, None] * np.array([1.0, 0.5, 0.25])
    page = RowsPage(dataset(coils, ("DIM_INDIRECT_0", "DIM_COIL", None)), "ser")
    assert page.dimensions() == [("increments", 5), ("coil", 3)]
    pane = page.rows_pane()
    assert "15 rows" in pane and "every FID (5 increments × 3 coil)" in pane
    assert "one row per increment" not in pane and "nothing combined" in pane
    assert "the rows are 5 increments × 3 coil" in page.why_not()
    assert "1024 points × 5 increments × 3 coil" in page.facts()
