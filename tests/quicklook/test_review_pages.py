####################################################################################################
#                                       test_review_pages.py                                       #
####################################################################################################
#                                                                                                  #
# Authors: J. P. Merkofer (j.p.merkofer@tue.nl)                                                    #
#                                                                                                  #
# Created: 02/12/26                                                                                #
#                                                                                                  #
# Purpose: Pages, views and summaries of unusual data: text from the file is escaped once, a dead  #
#          first coil still gets finite weights, data the pipeline cannot process keep their       #
#          spectrum and FID, non-finite samples are counted, basis sets of one spectrum and fits   #
#          with non-finite errors are viewed, an oversize file is named as such, and the JSON      #
#          summary holds no NaN.                                                                   #
#                                                                                                  #
####################################################################################################


#*************#
#   imports   #
#*************#
from __future__ import annotations

import json
import re

import numpy as np
import pytest

# own
import miox
from miox import quicklook
from miox.cli import main
from miox.data import MRSData, Protocol, Provenance, RelaxationData
from miox.meta import Meta
from miox.preview import preview
from miox.processing import RawPipeline
from miox.quicklook import Page
from miox.quicklook_pages import ProtocolPage, RelaxationPage, RowsPage
from miox.viewer import view
from tests.conftest import PUBLIC_DATA

SW, SF, N = 2000.0, 123.2, 1024
HOSTILE = "<img src=x onerror=alert(1)>"


def line(ppm=3.027, amplitude=1.0, sw=SW, sf=SF, n=N):
    """A decaying line in FSL-MRS's orientation (ppm = 4.65 + f / sf)."""
    t = np.arange(n) / sw
    return amplitude * np.exp(2j * np.pi * (ppm - 4.65) * sf * t - np.pi * 6.0 * t)


def fid(sw=SW, sf=SF, n=N):
    """NAA and creatine as NIfTI-MRS stores them (the conjugate of FSL-MRS's orientation)."""
    return (line(2.01, 1.0, sw, sf, n) + line(3.027, 0.8, sw, sf, n)).conj()


def noise(shape, seed=0, scale=0.01):
    rng = np.random.default_rng(seed)
    return scale * (rng.normal(size=shape) + 1j * rng.normal(size=shape))


def dataset(data, tags=(None, None, None), dwell=1 / SW, sf=SF, meta=None):
    meta = meta if meta is not None else Meta({})
    meta.set("SpectrometerFrequency", [sf], "test")
    meta.set("ResonantNucleus", ["1H"], "test")
    return MRSData(data.reshape(1, 1, 1, *data.shape), dwell, np.eye(4), meta,
                   Provenance((), miox.Format.NIFTI_MRS, "test", {}), tuple(tags), name="test")


def coils(n=N, sw=SW, sf=SF):
    """4 coils x 8 transients of the same FID with noise, (T, C, D)."""
    return fid(sw, sf, n)[:, None, None] * np.ones((1, 4, 8)) + noise((n, 4, 8))


def tabs(page: str) -> list[str]:
    return re.findall(r"<label for=t\d+>([^<]+)</label>", page)


#*************************#
#   text from the file   #
#*************************#
def test_a_varied_list_and_dimension_names_are_escaped_on_the_rows_tab():
    meta = Meta({"acqus": {"VDLIST": f"vd{HOSTILE}list"}, "acqu2s": {"FnMODE": 1}})
    t = np.arange(256) / 4000
    data = np.exp(2j * np.pi * 300 * t)[:, None] * np.ones((1, 8))
    d = MRSData(data.reshape(1, 1, 1, 256, 8), 1 / 4000, np.eye(4), meta,
                Provenance((), miox.Format.TOPSPIN, "t", {}), ("DIM_INDIRECT_0", None, None),
                name="ser")
    d.meta.set("SpectrometerFrequency", [400.0, 100.0], "t")
    pane = RowsPage(d, "ser").rows_pane()
    assert HOSTILE not in pane
    assert "No 2-D spectrum: VDLIST vd&lt;img src=x onerror=alert(1)&gt;list" in pane
    mixed = dataset(np.ones((64, 2, 3), complex), ("DIM_INDIRECT_0", "DIM_<b>", None))
    pane = RowsPage(mixed, "ser").rows_pane()
    assert "<b>" not in pane and "top to bottom: 2 increments × 3 &lt;b&gt;, as stored" in pane


def test_the_fit_caption_is_markup_once():
    fit = {"time": [0.05], "amplitude": [2.0], "unit": "a<u>", "report": "fit & <report>"}
    d = RelaxationData(np.linspace(0, 0.2, 50), 2.0 * np.exp(-np.linspace(0, 0.2, 50) / 0.05),
                       "CPMG", Meta({}), Provenance((), miox.Format.UNKNOWN, "t", {}), "decay",
                       fit=fit)
    page = RelaxationPage(d, "decay").html()
    assert "<b class=fit>Red</b>: the vendor's fit as reported in fit &amp; &lt;report&gt;" in page
    assert "&lt;b class=fit&gt;" not in page and "a&lt;u&gt;" in page and "a<u>" not in page


def test_protocol_tabs_are_escaped_once():
    name = "T1 & T2 <fast> " + "x" * 30
    protocol = Protocol(name, (), Meta({}), Provenance((), miox.Format.UNKNOWN, "t", {}))
    page = ProtocolPage([protocol], "card").html()
    assert tabs(page) == ["T1 &amp; T2 &lt;fast&gt; xxxxxxxxxxxxx"]  # the first 28 letters


#*****************#
#   processing   #
#*****************#
def test_a_dead_first_coil_gets_finite_weights_and_drops_nothing():
    """A first coil that is all zero is weighted 0; the others keep what three coils keep."""
    data = coils()
    x = np.transpose(data * np.array([0, 1, 1, 1])[None, :, None], (1, 2, 0))[None, None].conj()
    result = RawPipeline(SW, SF).run(x)  # (1, 1, C, D, T)
    weights = np.asarray(result.weights)
    assert np.all(np.isfinite(weights)) and np.all(np.abs(weights[..., 0]) < 1e-12)
    three = RawPipeline(SW, SF).run(np.transpose(data[:, 1:], (1, 2, 0))[None, None].conj())
    assert np.array_equal(np.asarray(result.keep), np.asarray(three.keep))
    assert np.all(np.isfinite(np.asarray(result.fid)))


def test_a_spectrum_without_creatine_window_is_neither_shifted_nor_phased():
    x = fid(400.0, 400.0)[None, None, None, None].conj()  # 1H, 4.15-5.15 ppm
    result = RawPipeline(400.0, 400.0).run(x)
    assert result.shift_hz is None and result.phase is None
    assert not any("creatine at" in step or "zero-order" in step for step in result.steps)
    assert any("2.9-3.1 ppm" in step for step in result.steps)


UNUSUAL = {  # data the pipeline or the axis cannot take: their page keeps Spectrum and FID
    "NaN at one point, 4 coils x 8": lambda: dataset(
        np.where((np.arange(N) == 5)[:, None, None], np.nan, coils()),
        ("DIM_COIL", "DIM_DYN", None)),
    "dwell time 0": lambda: dataset(fid() + noise((N,)), dwell=0.0),
    "dwell time NaN": lambda: dataset(fid() + noise((N,)), dwell=float("nan")),
    "frequency NaN": lambda: dataset(fid() + noise((N,)), sf=float("nan")),
}


@pytest.mark.parametrize("label", UNUSUAL)
def test_unusual_data_keep_their_spectrum_and_fid(label):
    page = quicklook.page([UNUSUAL[label]()], "t")
    assert "could not be drawn" not in page
    assert tabs(page) == ["Spectrum", "FID", "Details"]


def test_a_processing_failure_is_named_beside_the_data_as_stored(monkeypatch):
    def fails(*args, **kwargs):
        raise RuntimeError("bad <input>")

    monkeypatch.setattr(RawPipeline, "run", fails)
    page = quicklook.page([dataset(fid() + noise((N,)))], "t")
    assert tabs(page) == ["Spectrum", "FID", "Details"]
    assert "Processing failed (RuntimeError: bad &lt;input&gt;): the spectrum on a Hz axis" in page


SHORT = {  # 1H data whose creatine window holds no point of the spectrum
    "SW 400 Hz at 400 MHz": lambda: dataset(fid(400.0, 400.0) + noise((N,)), dwell=1 / 400.0,
                                            sf=400.0),
    "SW 400 Hz at 400 MHz, 4 coils x 8": lambda: dataset(
        coils(sw=400.0, sf=400.0), ("DIM_COIL", "DIM_DYN", None), dwell=1 / 400.0, sf=400.0),
    "one point": lambda: dataset(np.ones((1,), complex)),
    "two points": lambda: dataset(np.ones((2,), complex)),
}


@pytest.mark.parametrize("label", SHORT)
def test_data_without_creatine_window_keep_their_spectrum(label):
    page = quicklook.page([SHORT[label]()], "t")
    assert "could not be drawn" not in page and tabs(page)[0] == "Spectrum"
    assert "FID" in tabs(page) or "2.9-3.1 ppm" in page


def test_non_finite_samples_are_counted():
    data = fid().copy()
    data[[5, 9]] = np.nan
    data[7] = np.inf
    assert "3 samples not finite (NaN or infinite)" in quicklook.page([dataset(data)], "t")
    assert "not finite" not in quicklook.page([dataset(fid())], "t")


def test_only_combined_coils_are_named_on_the_averages_tab():
    single = Page([dataset(coils()[:, 0], ("DIM_DYN", None, None))], "t").averages_pane()
    assert "8 transients, real part" in single and "coil combination" not in single
    several = Page([dataset(coils(), ("DIM_COIL", "DIM_DYN", None))], "t").averages_pane()
    assert "8 transients after coil combination, real part" in several


#********************************#
#   preview, view and summary   #
#********************************#
def test_preview_of_a_file_over_the_limit_says_so(tmp_path, monkeypatch):
    path = tmp_path / "big.SDAT"
    path.write_bytes(b"\0" * 200)
    monkeypatch.setattr(quicklook, "PREVIEW_LIMIT", 100)
    with pytest.raises(ValueError, match="big.SDAT is too large for a preview; to view it, run: "
                                         "miox view"):
        preview(path)


def test_info_json_has_no_nan(monkeypatch, capsys):
    meta = Meta({})
    meta.set("EchoTime", float("nan"), "test")
    meta.set("RepetitionTime", [2.0, float("inf")], "test")
    d = dataset(fid(), dwell=float("nan"), meta=meta)
    monkeypatch.setattr("miox.readers.Loader.load", lambda self, path: [d])
    assert main(["info", "--json", "anything"]) == 0
    summary = capsys.readouterr().out

    def strict(constant):
        raise ValueError(f"{constant} is not JSON")

    record = json.loads(summary, parse_constant=strict)
    assert record["dwelltime"] is None and record["meta"]["EchoTime"] is None
    assert record["meta"]["RepetitionTime"] == [2.0, None]
    assert record["meta"]["SpectrometerFrequency"] == [SF]


VIEWED = [  # one public file per kind of object
    "abcd_protocols/ABCD  V_EMS_20OCT2016_RawData.ExamCard",
    "agilent_fdf/MRI_FDF/0009.fdf",
    "spec2nii_test_data/philips/P3/SV_PRESS_sh_4_2_raw_act.SDAT",
    "fsl_mrs_testdata/fsl_mrs/tests/testdata/mrs_io/basisset_FSL/Mac.json",
    "basis_toolbox/sample_basis_sets/MARSS/basis_functions_metab_mm_mat/MM09.mat",
    "basis_toolbox/sample_basis_sets/GAVA/gava_priors.txt",
    "bidsphysio/bidsphysio.acq2bids/tests/data/acq_physio.tsv",
    "bmrb/17169/C13_hsqc.pipe",
    "bruker2nifti/test_data/bru_banana/1/spnam0",
    "bvbabel/test_data/sub-test01_hemisphere-left.srf.gz",
    "bvbabel/test_data/trf/sub-test06_fileversion-5_IA.trf",
    "komamri/KomaMRICore/test/test_files/jemris_signals_epi_brain_motion.h5",
    "komamri/KomaMRICore/test/test_files/phantom_sphere.h5",
    "komamri/KomaMRIFiles/test/test_files/pulseq/basic_tests/v1.2/epi_JEMRIS.seq",
    "suspect/tests/test_data/tarquin/tarquin_results.txt",
    "minispec/2024-10-08 T-21C/chitosan 100 mg-L_21_20241008130556.dps",
    "mrd/simple_gre_noise_covariance.mrd",
    "nibabel/nibabel/tests/data/complex.trk",
]


@pytest.mark.data
@pytest.mark.parametrize("relpath", VIEWED)
def test_every_kind_is_viewed(relpath, tmp_path):
    path = PUBLIC_DATA / relpath
    if not path.exists():
        pytest.skip("file not fetched")
    out = tmp_path / "view.png"
    view(miox.load(path)[0], out)
    assert out.stat().st_size > 0
