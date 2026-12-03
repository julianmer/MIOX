####################################################################################################
#                                          test_pages.py                                           #
####################################################################################################
#                                                                                                  #
# Authors: J. P. Merkofer (j.p.merkofer@tue.nl)                                                    #
#                                                                                                  #
# Created: 03/11/26                                                                                #
#                                                                                                  #
# Purpose: The Quick Look pages of the kinds beyond spectroscopy and images: every page builds     #
#          from a public sample with the tabs it should have, the dispatcher picks the page by     #
#          the datasets, and the pieces the pages share behave on synthetic input.                 #
#                                                                                                  #
####################################################################################################


#*************#
#   imports   #
#*************#
from __future__ import annotations

import re

import numpy as np
import pytest

# own
from miox import RawData, load
from miox.quicklook import Page, page
from miox.quicklook_pages import Panel, RawPage, RelaxationPage, SequencePage
from tests.conftest import PUBLIC_DATA
from tests.readers import test_kspace, test_mrd

SURF = "nitest_freesurfer/fsaverage/surf/"
PULSEQ = "komamri/KomaMRIFiles/test/test_files/pulseq/basic_tests/"
SAMPLES = [  # file, the tabs of its page
    ("gadgetron/T2W/meas_MID00057_T2w.dat", ["k-space", "Coils", "Readouts", "Waveforms",
                                             "Details"]),
    ("gadgetron/generic/meas_MID01095_FID40115/meas_MID01095_FID40115.mrd",
     ["k-space", "Coils", "Readouts", "Details"]),
    ("m4raw/multicoil_test/2022101103_T206.h5", ["k-space", "Coils", "Readouts", "Details"]),
    ("ge_to_ismrmrd/P20480_GRE.7", ["k-space", "Coils", "Readouts", "Details"]),
    ("spec2nii_test_data/bruker/PV-360.3.5/3/rawdata.job0",
     ["k-space", "Coils", "Readouts", "Details"]),
    (PULSEQ + "v1.4/epi.seq", ["Sequence", "Start", "Details"]),
    (PULSEQ + "v1.4/spiral.seq", ["Sequence", "Start", "Details"]),
    (PULSEQ + "v1.2/epi_JEMRIS.seq", ["Sequence", "Start", "Details"]),
    ("toppe/toppe0.entry", ["Details"]),
    ("bidsphysio/bidsphysio.physio2bids/tests/data/sample_VB15A.puls",
     ["Recording", "First 30 s", "Details"]),
    ("bidsphysio/bidsphysio.acq2bids/tests/data/sample.acq", ["Recording", "Details"]),
    ("niivue/packages/niivue/demos/images/TR_S_R.tt.gz", ["Views", "Details"]),
    ("nibabel/nibabel/tests/data/empty.tck", ["Details"]),
    (SURF + "lh.inflated", ["Views", "Details"]),
    (SURF + "lh.curv", ["Views", "Details"]),
    ("nibabel/nibabel/gifti/tests/data/ascii.gii", ["Views", "Details"]),
    ("bmrb/18465/o157_nhsqcv6.ucsf", ["Spectrum", "Details"]),
    ("bruker_data_test/data/flat/coffee/UV1010_M1-1003-1002_6268756_ErISKLIoeB/11/pdata/1/1r",
     ["Spectrum", "Details"]),
    ("nmrglue/bruker_2d/ser", ["Rows", "Details"]),  # FnMODE undefined: rows only
    ("bruker_data_test/data/zipped/cyclosporin/cyclosporin_cosy/cyclosporin_cosy/1/ser",
     ["Rows", "2-D", "Details"]),
    ("bruker_data_test/data/zipped/cyclosporin/inversionRecovery2D/inversionRecovery2D/1/ser",
     ["Rows", "Details"]),  # a varied delay list: no second frequency axis
    ("spant/inst/extdata/press_refocus.pta", ["Pulse", "Details"]),
    ("nitransforms/nitransforms/tests/data/affine-LAS.itk.tfm", ["Matrix", "Details"]),
    ("komamri/examples/2.phantoms/brain.h5", ["Maps", "Details"]),
    ("mrd/simple_gre_noise_covariance.mrd", ["Covariance", "Details"]),
    ("dicompare/dicompare/tests/fixtures/pro_files/C2P__cmrr_mbep2d_bold__p3_mb2.pro",
     ["C2P__cmrr_mbep2d_bold__p3_mb"]),
    ("basis_toolbox/sample_basis_sets/GAVA/gava_priors.txt",
     ["Lines", "Per metabolite", "Details"]),
    ("pyamares/tests/singlet.csv", ["Lines", "Per metabolite", "Details"]),
    ("pyamares/tests/Table1.csv", ["Lines", "Per metabolite", "Details"]),  # amplitudes by name
    ("pyamares/tests/FigS2A.csv", ["Lines", "Per metabolite", "Details"]),  # a phase by name
    ("lcmodel/test_lcm/out_ref_build.ps", ["Table", "Details"]),
    # the edges found by building every recorded sample's page
    ("bruker_data_test/data/zipped/cyclosporin/cyclosporin_hsqc/cyclosporin_hsqc/3/pdata/1/2rr",
     ["Spectrum", "Details"]),  # four components: the first shown
    ("nmrglue_repo/nmrglue/fileio/tests/data/nmrpipe_3d_freq.ft3", ["Spectrum", "Details"]),
    ("mrsimulator/tests/spectral_integration_tests/simpson_simulated_lineshapes/"
     "sideband_sideband/test00/test00.csdf", ["Spectrum", "Details"]),  # no f0: Hz axes
    ("jcamp_data_test/data/nmr/cytisine/hmbc.jdx", ["Spectrum", "Details"]),  # indirect index
    ("komamri/KomaMRICore/test/test_files/jemris_signals_epi_brain_motion.h5",
     ["k-space", "Coils", "Readouts", "Details"]),  # waveforms without a clock
    ("komamri/KomaMRIFiles/test/test_files/phantom/brain_mrilab.mat", ["Maps", "Details"]),
    ("niivue/packages/niivue/demos/images/mni152.SLF1_R.tsf", ["Details"]),  # no points
    ("nitest_freesurfer/fsaverage/label/lh.V1.label", ["Details"]),  # no faces
    ("nibabel/nibabel/gifti/tests/data/ascii_flat_data.gii", ["Details"]),  # faces beyond
    ("mrsi_bids/sub-01/mrs/sub-01_run-1_mrsi.nii.gz", None),  # TE as a list
    ("osi2one/OSIIONE_Reference_System_Data_v1/OSIIONE_Reference_System_Data_v1/"
     "2026-08-16_113205_simulation_tse_3d_T1-mapping_single_slice_CaliberMRI/ismrmrd_data.h5",
     ["k-space", "Coils", "Readouts", "Details"]),  # no recon matrix stated
]


def tabs(html: str) -> list[str]:
    return re.findall(r"<label for=t\d+>([^<]+)</label>", html)


@pytest.mark.data
@pytest.mark.parametrize("relpath,expected", SAMPLES, ids=[s[0].rsplit("/", 1)[-1]
                                                            for s in SAMPLES])
def test_page_has_its_tabs(relpath, expected):
    path = PUBLIC_DATA / relpath
    if not path.exists():
        pytest.skip("file not fetched")
    html = page(load(path), path.name, path)
    if expected is not None:  # None: the page builds, its tabs are the spectroscopy page's
        assert tabs(html) == expected
    assert "<svg" in html or "<img" in html or "<table" in html


@pytest.mark.data
def test_values_only_surface_is_drawn_on_the_inflated_surface_beside_it():
    path = PUBLIC_DATA / SURF / "lh.curv"
    if not path.exists():
        pytest.skip("file not fetched")
    html = page(load(path), path.name, path)
    assert "shown on lh.inflated beside it" in html
    assert "163842 vertices" in html


@pytest.mark.data
def test_sequence_blocks_add_up_to_the_stated_duration():
    path = PUBLIC_DATA / PULSEQ / "v1.4/epi.seq"
    if not path.exists():
        pytest.skip("file not fetched")
    [seq] = load(path)
    traces, adcs, total = SequencePage.expand(seq)
    assert abs(total - seq.duration) < 1e-9
    assert len(adcs) == sum(1 for b in seq.blocks if b["adc"])
    assert all(traces[g][0][-1] == total for g in ("gx", "gy", "gz"))
    assert traces["rf"][1].max() == pytest.approx(abs(seq.events["rf"][1]["amp"]), rel=1e-6)


def test_faces_are_filled_between_their_vertices():
    """A square of two triangles seen face-on covers every pixel between its corners, with
    one flat shade: no stipple, no holes."""
    from miox.data import Provenance, Surface
    from miox.meta import Meta
    from miox.quicklook_pages import SurfacePage
    from miox.sniffing import Format

    vertices = np.array([[0, 0, 0], [10, 0, 0], [10, 10, 0], [0, 10, 0]], dtype=float)
    faces = np.array([[0, 1, 2], [0, 2, 3]])
    square = Surface(vertices, faces, "test", {}, {}, Meta(),
                     Provenance((), Format.FREESURFER_SURFACE, "test", {}), "rh.test")
    image = SurfacePage(square, "square").render(((1, 0), (1, 1), (1, 2)))
    inside = image[3:-3, 3:-3]
    assert not np.isnan(inside).any()
    assert np.ptp(inside) == pytest.approx(0, abs=1e-9)
    assert np.isnan(image[0]).all() and np.isnan(image[:, 0]).all()


def test_plain_image_recovers_a_box_from_its_k_space():
    """A 32 x 48 box, phase encoded along 64 lines, read out over 128 samples with twofold
    oversampling: the plain image is the box, cropped to the 64-sample matrix."""
    from miox.data import Provenance, RawData
    from miox.meta import Meta
    from miox.sniffing import Format

    lines, samples = 64, 128
    box = np.zeros((lines, samples))
    box[16:48, 40:88] = 1.0
    k = np.fft.fftshift(np.fft.fft2(np.fft.ifftshift(box)))
    headers = np.zeros(lines, dtype=RawData.HEADER)
    headers["idx"]["kspace_encode_step_1"] = np.arange(lines)
    headers["center_sample"] = samples // 2
    headers["number_of_samples"] = samples
    data = k[:, None, :].astype(np.complex64)
    meta = Meta()
    meta.set("BaseResolution", 64, "test")
    raw = RawData(data, headers, meta, Provenance((), Format.SIEMENS_TWIX, "test", {}), "box")
    image, cropped = RawPage.plain_image(raw)
    assert cropped == "readout cropped to 64"
    assert image.shape == (lines, 64)
    inside = image[16:48, 8:56]
    assert inside.min() > 0.9 * inside.max()
    assert image[:8].max() < 0.05 * inside.max()


def test_scale_numbers_are_short():
    assert [Panel.number(v) for v in (0, 1090.4, -0.25, 3.14159, 240000, 0.000289)] == [
        "0", "1090", "-0.25", "3.14", "2.4e+05", "0.000289"]


def test_long_readouts_are_pooled_before_drawing():
    """A readout of 25000 samples draws as at most RawPage.COLUMNS columns, pooled by the
    maximum so an isolated peak survives; short readouts are untouched."""
    from miox.data import Provenance, RawData
    from miox.meta import Meta
    from miox.sniffing import Format

    lines, samples = 8, 25000
    headers = np.zeros(lines, dtype=RawData.HEADER)
    headers["idx"]["kspace_encode_step_1"] = np.arange(lines)
    headers["number_of_samples"] = samples
    data = np.zeros((lines, 2, samples), dtype=np.complex64)
    data[3, 1, 12345] = 7.0
    raw = RawData(data, headers, Meta(), Provenance((), Format.GE_PFILE, "test", {}), "long")
    page = RawPage(raw, "long")
    small = page.shrunk(page.rss)
    assert small.shape[0] == lines and small.shape[1] <= RawPage.COLUMNS
    assert small.max() == 7.0 and np.argmax(small[3]) == 12345 // (-(-samples // RawPage.COLUMNS))
    assert page.shrunk(np.ones((4, 100))).shape == (4, 100)
    assert len(page.coils_pane()) < 200000


def test_central_partition_of_a_3d_acquisition_is_shown():
    """Equally filled partitions: the central one (index N // 2) is drawn, not the first."""
    from miox.data import Provenance, RawData
    from miox.meta import Meta
    from miox.sniffing import Format

    lines, partitions = 6, 20
    headers = np.zeros(lines * partitions, dtype=RawData.HEADER)
    headers["idx"]["kspace_encode_step_1"] = np.tile(np.arange(lines), partitions)
    headers["idx"]["kspace_encode_step_2"] = np.repeat(np.arange(partitions), lines)
    headers["number_of_samples"] = 16
    data = np.zeros((lines * partitions, 1, 16), dtype=np.complex64)
    data[headers["idx"]["kspace_encode_step_2"] == 10] = 1.0
    raw = RawData(data, headers, Meta(), Provenance((), Format.ISMRMRD, "test", {}), "3d")
    k, acquired, chosen = RawPage.select(raw)
    assert chosen["partition"] == (10, 20) and acquired.all() and np.all(k == 1.0)
    assert RawPage.select(raw, {"partition": 3})[2]["partition"] == (3, 20)
    assert "partition 11 of 20" in RawPage(raw, "3d").html()


def test_noise_readouts_get_time_and_spectrum_panes():
    """Readouts that are all noise measurements draw as real and imaginary parts against time
    and as magnitude spectra over the acquisition band, not as k-space."""
    from miox.data import Provenance, RawData
    from miox.meta import Meta
    from miox.readers.ismrmrd import IsmrmrdReader
    from miox.sniffing import Format

    rng = np.random.default_rng(0)
    data = (rng.standard_normal((3, 2, 256)) + 1j * rng.standard_normal((3, 2, 256)))
    headers = np.zeros(3, dtype=RawData.HEADER)
    headers["flags"] = 1 << (IsmrmrdReader.NOISE_BIT - 1)
    headers["number_of_samples"] = 256
    headers["sample_time_us"] = 20.0
    raw = RawData(data, headers, Meta(), Provenance((), Format.MARGE_MAT, "test", {}),
                  "noise", flag_names=IsmrmrdReader.ACQUISITION_FLAGS)
    html = RawPage(raw, "noise").html()
    assert "Time" in html and "Spectrum" in html and "k-space" not in html
    assert "coil 2 imaginary" in html and "kHz" in html and "3 noise readouts" in html
    assert "root mean square over all readouts per coil" in html
    headers["flags"][0] = 0
    assert "k-space" in RawPage(raw, "mixed").html()


def _polyline(svg: str, group: str = "") -> np.ndarray:
    """The (x, y) pixels of the first polyline (of a group of that class)."""
    points = re.search(group + r'.*?points="([^"]+)"', svg, re.S).group(1)
    return np.array([p.split(",") for p in points.split()], dtype=float)


@pytest.mark.data
def test_relaxation_curves_run_with_time_to_the_right():
    files = sorted((PUBLIC_DATA / "minispec/New folder").glob("chitosan 5mgL_10_*.dps"))
    if not files:
        pytest.skip("file not fetched")
    [d] = load(files[0])
    view = RelaxationPage(d, "chitosan")
    decay = _polyline(view.decay_svg(), 'class="data"')
    assert decay[0, 0] < decay[-1, 0] and decay[0, 1] < decay[-1, 1]  # starts top left
    svg, _ = view.distribution_svg()
    times, amplitude = d.distribution
    keep = times >= d.times[0]
    curve = _polyline(svg)
    peak = np.log10(times[keep][amplitude[keep].argmax()] * 1e3)  # log10 of ms
    labels = {float(v): float(x) for x, v in re.findall(
        r'<text x="([\d.]+)" y="[\d.]+" text-anchor="middle">([\d.e+-]+)', svg)}
    decades = sorted(labels)  # the labelled decades, in ms
    assert len(decades) >= 2
    low, high = decades[0], decades[-1]
    expected = labels[low] + (peak - np.log10(low)) / (np.log10(high) - np.log10(low)) * \
        (labels[high] - labels[low])
    assert curve[curve[:, 1].argmin(), 0] == pytest.approx(expected, abs=2)


@pytest.mark.data
def test_the_suppressed_scan_is_shown_with_the_water_reference_of_the_file():
    path = PUBLIC_DATA / "spec2nii_test_data/philips/hyper/raw_226.list"
    if not path.exists():
        pytest.skip("file not fetched")
    given = {"SpectrometerFrequency": 127.74876, "ResonantNucleus": "1H", "DwellTime": 5e-4}
    view = Page(load(path, given=given), "hyper")  # short TE, edited, water reference, noise
    assert view.main.name.endswith("_hyper_short_te")
    assert view.water.name.endswith("_hyper_water_ref")
    assert any("not shown: raw_226_hyper_edited, raw_226_NOI" in note for note in view.notes)


def _packets(count_s: float, missing: int = 5) -> list:
    """Ten ECG packets of 40 samples at 2.5 ms (0.1 s each) that follow each other, one left
    out, their stamps in counts of ``count_s`` seconds written as ns; and one packet of a
    waveform id of the user's."""
    def packet(k: int, stamp: int, waveform_id: int) -> tuple:
        return ("waveformUint32", {
            "flags": 0, "measurementUid": 7, "scanCounter": k, "timeStampNs": stamp,
            "sampleTimeNs": 2_500_000, "waveformId": waveform_id,
            "data": np.full((1, 40), k, np.uint32)})
    start = 36_000.0  # s on the scanner's clock
    return [packet(k, round((start + 0.1 * k) / count_s), 0)
            for k in range(10) if k != missing] + [packet(0, 5, 1030)]


# stamps in ns, and in the 2.5 ms ticks ismrmrd_to_mrd takes for ms
@pytest.mark.parametrize("count_s", [1e-9, 2.5e-9])
def test_waveform_packets_lie_where_they_follow_each_other(tmp_path, count_s):
    items = [test_mrd._acquisition(line) for line in range(4)] + _packets(count_s)
    path = tmp_path / "waveforms.mrd"
    test_mrd.YardlWriter(test_mrd.MRD_SCHEMA).write(
        path, {"header": test_mrd._header(), "data": items})
    [raw] = load(path)
    shown = RawPage(raw, path.name)
    ecg = sorted((w for w in shown.timed if w["waveform_id"] == 0), key=shown.stamp)
    assert shown.clock(ecg) == pytest.approx(count_s, rel=1e-6)
    last = (shown.stamp(ecg[-1]) - shown.stamp(ecg[0])) * shown.clock(ecg)
    assert last == pytest.approx(0.9, abs=1e-6)  # the packet left out stays a gap
    assert shown.clock([w for w in shown.timed if w["waveform_id"] == 1030]) == 0.0
    html = page(load(path), path.name, source=path)
    assert tabs(html) == ["k-space", "Coils", "Readouts", "Waveforms", "Details"]
    pane = shown.waveforms_pane()
    assert re.findall(r'class="label">([^<]+)</text>', pane) == ["ECG", "waveform 1030"]
    assert "time stamps of waveform 1030 give no clock" in pane


def test_ismrmrd_waveform_is_named_by_its_id(tmp_path):
    test_kspace.test_two_dimensional_table_and_waveforms(tmp_path)  # writes old.h5, waveform id 1
    path = tmp_path / "old.h5"
    assert "Waveforms" in tabs(page(load(path), path.name, source=path))
    [raw] = load(path)
    assert 'class="label">pulse oximetry</text>' in RawPage(raw, path.name).waveforms_pane()


@pytest.mark.data
def test_twix_waveform_stamps_count_2_5_ms():
    """Siemens' clock: in every channel a packet's length over the step to the next packet's
    stamp is 2.5 ms."""
    [raw] = [d for d in load(PUBLIC_DATA / "gadgetron/T2W/meas_MID00057_T2w.dat")
             if isinstance(d, RawData) and d.waveforms]
    shown = RawPage(raw, "T2w")
    for name in ("ECG", "PULS", "RESP", "EXT1", "EXT2"):
        packets = sorted((w for w in shown.timed if w["name"] == name
                          and w["phase"] != "learning"), key=shown.stamp)
        assert len(packets) > 100 and shown.clock(packets) == pytest.approx(2.5e-3, rel=1e-9)

