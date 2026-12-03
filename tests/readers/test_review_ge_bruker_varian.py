####################################################################################################
#                                 test_review_ge_bruker_varian.py                                  #
####################################################################################################
#                                                                                                  #
# Authors: J. P. Merkofer (j.p.merkofer@tue.nl)                                                    #
#                                                                                                  #
# Created: 02/12/26                                                                                #
#                                                                                                  #
# Purpose: Bruker spectroscopy and raw data, GE P-files, jMRUI, VASF, UCSF DDF, FID-A and Varian   #
#          on modified copies of public samples and synthetic files: a working offset turned back, #
#          further acquisition jobs, lists of times, transients of a single voxel, 3-D CSI grids,  #
#          parameters the files do not state, damaged headers and other text encodings.            #
#                                                                                                  #
####################################################################################################


#*************#
#   imports   #
#*************#
from __future__ import annotations

import re
import shutil
import struct
from pathlib import Path

import nmrglue as ng
import numpy as np
import pytest
import scipy.io

# own
import miox
from miox.data import Provenance
from miox.readers import ge_rdb_fields
from miox.readers.base import ReaderError
from miox.readers.bruker_mrs import BrukerMrs
from miox.readers.bruker_raw import BrukerRaw

BRUKER = "spec2nii_test_data/bruker"
PFILE = "tarquin/data/ge/P1751_1.5T_030_2000.7"  # revision 9, PROBE-P, 16 water frames / nex 2
GE_PFILES = "spec2nii_test_data/ge/pFiles"
VASF = ("vespa_io/docs/user_manuals/files/tutorial_data_analysis/tutorial_analysis/"
        "tutorial_01_import-file/press_cp0")


#**************************************************************************************************#
#                                             helpers                                              #
#**************************************************************************************************#
def _sample(public_data: Path, name: str) -> Path:
    path = public_data / name
    if not path.exists():
        pytest.skip(f"{name} not fetched")
    return path


def _scan(public_data: Path, tmp_path: Path, scan: str, *names: str) -> Path:
    """A copy of the Bruker scan folder ``scan`` (e.g. PV-6.0.1/9), of its entries ``names``
    only where given."""
    source = _sample(public_data, f"{BRUKER}/{scan}")
    target = tmp_path / scan
    if not names:
        shutil.copytree(source, target)
        return target
    target.mkdir(parents=True)
    for name in names:
        copy = shutil.copytree if (source / name).is_dir() else shutil.copy
        copy(source / name, target / name)
    return target


def _set(path: Path, name: str, text: str | None) -> None:
    """The JCAMP-DX parameter ``name`` of ``path`` set to ``text`` (added before ##END where the
    file has none); None takes it out."""
    content = path.read_bytes().decode("latin-1")
    pattern = re.compile(rf"##\${re.escape(name)}=.*?(?=\n##|\n\$\$)\n?", re.S)
    new = "" if text is None else f"##${name}={text}\n"
    if pattern.search(content):
        content = pattern.sub(lambda _: new, content, count=1)
    else:
        assert text is not None, name
        content = content.replace("##END=", new + "##END=", 1)
    path.write_bytes(content.encode("latin-1"))


def _pfile(public_data: Path, tmp_path: Path, size: int | None = None, source: str = PFILE,
           **fields) -> Path:
    """A copy of a P-file (the revision 9 PROBE-P one unless ``source``) with the rdb header
    ``fields`` set, its first ``size`` bytes where given."""
    raw = bytearray(_sample(public_data, source).read_bytes())
    revision = struct.unpack_from("<f", raw)[0]
    layout = {name: (offset, fmt) for name, offset, fmt in ge_rdb_fields.layout(revision)}
    for name, value in fields.items():
        offset, fmt = layout[name]
        if fmt.endswith("s"):
            raw[offset:offset + int(fmt[:-1])] = value.encode().ljust(int(fmt[:-1]), b"\0")
        else:
            struct.pack_into("<" + fmt, raw, offset, value)
    path = tmp_path / "P00001.7"
    path.write_bytes(bytes(raw[:size]))
    return path


def _ddf(folder: Path, appended: str = "", **lines: str | None) -> Path:
    """A UCSF DDF pair of 3 voxels x 8 points (k + 1 at point k of voxel v, imaginary -v): its
    header ``lines`` replaced (None: left out), ``appended`` after it."""
    folder.mkdir()
    values = {"number of components": "2", "transmitter frequency(MHz)": "123.2", "isotope": "1H",
              "sweepwidth(Hz)": "2000.0", "dwelltime(ms)": "0.5", **lines}

    def section(*keys: str) -> str:
        return "".join(f"{key}: {values[key]}\n" for key in keys if values[key] is not None)

    text = ("DATA DESCRIPTOR FILE\nversion: 6.1\n" + section("number of components")
            + "number of dimensions: 2\ndimension 1: type: time npoints: 8\n"
            + "dimension 2: type: space npoints: 3 pixel spacing(mm): 2.000000\n"
            + "toplc(lps, mm): 0 0 0\ndcos0: 1 0 0\ndcos1: 0 1 0\ndcos2: 0 0 1\n"
            + "=" * 51 + "\nMR Parameters\n" + section("transmitter frequency(MHz)", "isotope")
            + "=" * 51 + "\nSpectroscopy Parameters\n" + section("sweepwidth(Hz)", "dwelltime(ms)"))
    (folder / "scan.ddf").write_text(text + appended)
    fid = (np.arange(8)[None, :] + 1) - 1j * np.arange(3)[:, None]  # (voxel, point)
    pairs = np.stack([fid.real, fid.imag], axis=-1).astype(">f4")
    pairs.tofile(folder / "scan.cmplx")
    return folder / "scan.ddf"


#**************************************************************************************************#
#                                              Bruker                                              #
#**************************************************************************************************#
def test_bruker_working_offset_turned_back_moves_the_reference(public_data):
    # MEGA sLASER at 2.8 ppm with a working offset of -1.9 ppm: once the offset is turned back the
    # water residual lies at the centre, which is 4.7 ppm, where the scanner's own reconstruction
    # of the same scan (centre 2.8 ppm, the offset kept) shows it
    scan = _sample(public_data, f"{BRUKER}/PV-360.1.1/12")
    [d] = miox.load(scan / "rawdata.job0")
    assert d.meta["TxOffset"] == -1.9 and d.meta["ReferencePPM"] == pytest.approx(4.7)
    assert d.meta["SpectrometerFrequency"] == [d.meta.vendor["acqp"]["BF1"]]
    # a signal at f Hz lies at ReferencePPM - f / SpectrometerFrequency (both data sets)
    n = d.shape[3]
    spectra = np.abs(np.fft.fftshift(np.fft.fft(d.data, axis=3), axes=3)).reshape(n, -1)
    hertz = np.fft.fftshift(np.fft.fftfreq(n, d.dwelltime))[np.argmax(spectra.sum(axis=1))]
    water = d.meta["ReferencePPM"] - hertz / d.meta["SpectrometerFrequency"][0]
    [image] = miox.load(scan / "pdata/1/2dseq")
    magnitude = np.asarray(image.data, float).reshape(image.shape[3], -1).sum(axis=1)
    points = magnitude.size
    hertz = (np.argmax(magnitude) - points // 2) * image.meta["SpectralWidth"] / points
    reconstruction = image.meta["ReferencePPM"] - hertz / image.meta["SpectrometerFrequency"][0]
    assert image.meta["ReferencePPM"] == 2.8
    assert water == pytest.approx(4.7, abs=0.1)
    assert water == pytest.approx(reconstruction, abs=0.03)


def test_bruker_further_acquisition_jobs(public_data, tmp_path):
    # the navigator job of a spectroscopy scan is laid out by its own entry, not replaced by the fid
    job1 = _sample(public_data, f"{BRUKER}/PV-6.0.1/9/rawdata.job1")
    [d] = miox.load(job1)
    assert d.name == "Rawdata_job1_9" and d.shape == (1, 1, 1, 136, 16)
    # the job file of an imaging method: its own entry of ACQ_jobs (272 values per scan) without
    # the 1 KiB blocks of a fid
    scan = _scan(public_data, tmp_path, "PV-6.0.1/9", "acqp", "method", "rawdata.job1")
    _set(scan / "method", "Method", "<Bruker:FLASH>")
    [raw] = miox.load(scan / "rawdata.job1")
    values = np.fromfile(job1, "<i4").reshape(16, 1, 136, 2)
    assert raw.data.shape == (16, 1, 136)
    assert np.array_equal(raw.data, values[..., 0] + 1j * values[..., 1])
    # ParaVision 360 labels its jobs
    provenance = Provenance((job1,), miox.Format.BRUKER, "BrukerReader", {}, ())
    labelled = [[272, 1, 1, 16, 36, 3000.0, 16, 1, "<job1>"], [4096, 1, 1, 16, 101, 3000.0, 16, 1,
                                                                "<job0>"]]
    for name, size in (("rawdata.job0", 4096), ("rawdata.job1", 272)):
        raw = BrukerRaw(Path(name), {"acqp": {"ACQ_jobs": labelled,
                                              "ACQ_sw_version": "<PV-360.3.5>"}}, provenance)
        assert raw._job()[0] == size


def test_bruker_lists_of_times_in_seconds(public_data, tmp_path):
    scan = _scan(public_data, tmp_path, "PV-6.0.1/11", "acqp", "method", "visu_pars", "pdata")
    _set(scan / "pdata/1/visu_pars", "VisuAcqEchoTime", "( 2 )\n3 6")
    [image] = miox.load(scan / "pdata/1/2dseq")
    assert image.meta["EchoTime"] == pytest.approx([0.003, 0.006])
    scan = _scan(public_data, tmp_path, "PV-6.0.1/9", "acqp", "method", "visu_pars", "pdata")
    _set(scan / "pdata/2/visu_pars", "VisuAcqEchoTime", "( 2 )\n3 6")
    [d] = miox.load(scan / "pdata/2/2dseq")
    assert d.meta["EchoTime"] == pytest.approx([0.003, 0.006])


def test_bruker_single_voxel_transients_keep_their_order(public_data, tmp_path):
    # brukerapi reads PVM_EncSteps1=( 1 ) 0 as the number 0; the transients are no lines
    original = _sample(public_data, f"{BRUKER}/PV-360.3.5/19/pdata/1/fid_proc.64")
    scan = _scan(public_data, tmp_path, "PV-360.3.5/19", "acqp", "method", "pdata")
    _set(scan / "method", "PVM_EncSteps1", "( 1 )\n0")
    [expected], [d] = miox.load(original), miox.load(scan / "pdata/1/fid_proc.64")
    assert d.shape == (1, 1, 1, 1972, 2) and not np.allclose(d.data[..., 0], d.data[..., 1])
    assert np.array_equal(d.data, expected.data)
    # CSI lines in the order of the steps
    lines = np.arange(12, dtype=complex).reshape(3, 4)
    mrs = BrukerMrs(Path("5/fid"), {"method": {"PVM_EncSteps1": [1, 0, 3, 2]}})
    assert mrs._reorder_lines(lines).real.tolist() == lines[:, [1, 0, 3, 2]].real.tolist()
    mrs = BrukerMrs(Path("5/fid"), {"method": {"PVM_EncSteps1": 0}})
    assert np.array_equal(mrs._reorder_lines(lines[:, :1]), lines[:, :1])


@pytest.mark.parametrize("pdata", ["1", "2"])  # magnitude, complex
def test_bruker_csi_grid_of_three_dimensions(public_data, tmp_path, pdata):
    # the 16 x 16 grid of a CSI reconstruction stated as 16 x 4 x 4
    [flat] = miox.load(_sample(public_data, f"{BRUKER}/PV-6.0.1/5/pdata/{pdata}/2dseq"))
    scan = _scan(public_data, tmp_path, "PV-6.0.1/5", "acqp", "method", "visu_pars", "pdata")
    visu = scan / f"pdata/{pdata}/visu_pars"
    for name, text in (("VisuCoreDim", "4"), ("VisuCoreSize", "( 4 )\n2048 16 4 4"),
                       ("VisuCoreDimDesc", "( 4 )\nspectroscopic spatial spatial spatial"),
                       ("VisuCoreExtent", "( 4 )\n10 40 40 40")):
        _set(visu, name, text)
    [grid] = miox.load(scan / f"pdata/{pdata}/2dseq")
    assert flat.shape[:3] == (16, 16, 1) and grid.shape[:3] == (16, 4, 4)
    assert grid.shape[3:] == flat.shape[3:]
    for y in range(4):
        for z in range(4):
            assert np.allclose(np.asarray(grid.data)[:, y, z], np.asarray(flat.data)[:, 4 * z + y,
                                                                                        0])
    assert np.linalg.norm(grid.affine[:3, :3], axis=0) == pytest.approx([2.5, 10.0, 10.0])
    # one spatial dimension has no layout
    for name, text in (("VisuCoreDim", "2"), ("VisuCoreSize", "( 2 )\n2048 256"),
                       ("VisuCoreDimDesc", "( 2 )\nspectroscopic spatial"),
                       ("VisuCoreExtent", "( 2 )\n10 40")):
        _set(visu, name, text)
    with pytest.raises(ReaderError, match="1 spatial dimensions"):
        miox.load(scan / f"pdata/{pdata}/2dseq")


def test_bruker_parameters_the_files_do_not_state(public_data, tmp_path):
    single = _sample(public_data, f"{BRUKER}/PV-6.0.1/9")
    # a working offset turned back with the dwell time of SW_h, PVM_SpecSWH not stated
    stated = _scan(public_data, tmp_path / "stated", "PV-6.0.1/9", "acqp", "method", "fid")
    _set(stated / "method", "PVM_FrqWorkOffsetPpm", "( 8 )\n-1.9 0 0 0 0 0 0 0")
    scan = _scan(public_data, tmp_path / "unstated", "PV-6.0.1/9", "acqp", "method", "fid",
                 "rawdata.job0")
    _set(scan / "method", "PVM_FrqWorkOffsetPpm", "( 8 )\n-1.9 0 0 0 0 0 0 0")
    _set(scan / "method", "PVM_SpecSWH", None)
    [expected], [d] = miox.load(stated / "fid"), miox.load(scan / "fid")
    assert np.allclose(d.data, expected.data, rtol=1e-12, atol=0)
    assert d.meta["ReferencePPM"] == pytest.approx(4.7 + 1.9)
    # one receiver and one repetition where the method and acqp state none
    _set(scan / "method", "PVM_EncNReceivers", None)
    _set(scan / "acqp", "NR", None)
    for name in ("fid", "rawdata.job0"):
        [reference], [d] = miox.load(single / name), miox.load(scan / name)
        assert d.shape == reference.shape
    # what the layout needs
    for name, match in (("ACQ_jobs", "no acquisition job"),
                        ("ACQ_RxFilterInfo", "points before the echo")):
        scan = _scan(public_data, tmp_path / name, "PV-360.3.5/7", "acqp", "method",
                     "rawdata.job0")
        _set(scan / "acqp", name, None)
        with pytest.raises(ReaderError, match=match):
            miox.load(scan / "rawdata.job0")
    scan = _scan(public_data, tmp_path / "dims", "PV-6.0.1/9", "acqp", "method", "fid")
    _set(scan / "acqp", "ACQ_dim_desc", None)
    with pytest.raises(ReaderError, match="ACQ_dim_desc"):
        miox.load(scan / "fid")


#**************************************************************************************************#
#                                            GE P-file                                             #
#**************************************************************************************************#
def test_pfile_oslaser_with_other_than_eight_water_frames(public_data, tmp_path):
    path = _pfile(public_data, tmp_path, rhi_psdname="oslaser", rhr_rh_user19=2.0)
    ref, metab = miox.load(path)
    assert (ref.name, metab.name) == ("P00001_ref", "P00001")
    assert ref.shape == (1, 1, 1, 2048, 1, 2) and metab.shape == (1, 1, 1, 2048, 1, 22)
    assert ref.meta["WaterSuppressed"] is False and metab.meta["WaterSuppressed"] is True


def test_pfile_spectroscopic_imaging_time_points_and_single_voxels(public_data, tmp_path):
    [d] = miox.load(_pfile(public_data, tmp_path, rhr_rh_file_contents=1, rhr_xcsi=2,
                           rhr_ycsi=1, rhr_zcsi=1))
    assert np.prod(d.shape[:3]) == 2 and d.shape[3] == 2048 and d.shape[5] > 1
    assert d.dim_tags[:2] == ("DIM_COIL", "DIM_DYN")
    # a single voxel that states no metabolite frames (user4 0) is laid out as a single voxel
    expected = miox.load(_sample(public_data, PFILE))
    got = miox.load(_pfile(public_data, tmp_path, rhi_user4=0.0))
    assert [d.name for d in got] == ["P00001", "P00001_ref"]
    for d, reference in zip(got, expected, strict=True):
        assert np.array_equal(d.data, reference.data) and d.dim_tags == reference.dim_tags


@pytest.mark.parametrize("size, fields, match", [
    (None, {"rhi_nex": 0.0}, r"\(rhi_nex\) 0"),
    (None, {"rhr_spectral_width": 0.0}, r"spectral width 0.0 Hz"),
    (None, {"rhr_rh_point_size": 3}, r"samples of 3 bytes"),
    (None, {"rhr_rh_file_contents": 1, "rhr_xcsi": 0, "rhr_ycsi": 0, "rhr_zcsi": 0},
     "holds no voxel"),
    (None, {"rhr_rh_file_contents": 1, "rhr_xcsi": 5, "rhr_ycsi": 1, "rhr_zcsi": 1},
     "5 dummy scans"),
    (300000, {}, "truncated: the layout states 409600 data bytes, the file holds 239076"),
])
def test_pfile_damaged(public_data, tmp_path, size, fields, match):
    with pytest.raises(ReaderError, match=match):
        miox.load(_pfile(public_data, tmp_path, size, **fields))


@pytest.mark.parametrize("source, field", [
    ("big_gaba/S01_GABA_68.7", "rhr_rh_navs"), ("big_gaba/S01_GABA_68.7", "rhr_rh_nechoes"),
    ("MRSI/P13824.7", "rhr_rh_frame_size"),
])
def test_pfile_count_of_zero_is_named(public_data, tmp_path, source, field):
    path = _pfile(public_data, tmp_path, source=f"{GE_PFILES}/{source}", **{field: 0})
    with pytest.raises(ReaderError, match=rf"{path.name}: .*{field}\) 0"):
        miox.load(path)


def test_pfile_slaser_without_water_frames(public_data, tmp_path):
    """user19 0 states no water frames: the empty reference left out, noted."""
    path = _pfile(public_data, tmp_path, source=f"{GE_PFILES}/sLASER/"
                  "sub-01_ses-01_acq-slaser_svs_noID.7", rhr_rh_user19=0.0)
    [d] = miox.load(path)
    assert d.name == path.stem and d.shape[-1] == 66
    assert f"{path.stem}_ref_ecc left out: the header states no frames for it" in \
        d.provenance.notes


def test_pfile_truncated_with_a_stated_data_offset(public_data, tmp_path):
    source = _sample(public_data, "spec2nii_test_data/ge/pFiles/svMRS/P03072.7")
    path = tmp_path / source.name
    path.write_bytes(source.read_bytes()[:1000000])
    with pytest.raises(ReaderError, match=r"truncated: the layout states \d+ data bytes, the file "
                                          r"holds 842724"):
        miox.load(path)


#**************************************************************************************************#
#                                              jMRUI                                               #
#**************************************************************************************************#
def test_jmrui_encodings_spellings_and_unstated_values(public_data, tmp_path):
    source = _sample(public_data, "spec2nii_test_data/jmrui/P31rest_proc_jmrui.txt")
    text = source.read_text()
    for line in ("Name of Patient: \n", "AdditionalInfo: na\n", "TypeOfNucleus: 2E0\n",
                 "MagneticField: 3E0\n"):
        assert line in text
    [original] = miox.load(source)
    path = tmp_path / "latin.txt"
    path.write_bytes(text.replace("Name of Patient: ", "Name of Patient: Müller")
                     .encode("latin-1"))
    [d] = miox.load(path)
    assert d.meta["PatientName"] == "Müller" and d.meta.vendor["Name of Patient"] == "Müller"
    assert d.meta["AdditionalInformation"]["Value"] == "na"
    assert np.array_equal(d.data, original.data)
    path = tmp_path / "unstated.txt"
    path.write_text(text.replace("MagneticField: 3E0\n", ""))
    assert miox.load(path)[0].meta["ResonantNucleus"] == ["31P"]
    path.write_text(text.replace("TypeOfNucleus: 2E0", "TypeOfNucleus: "))
    assert miox.load(path)[0].meta["ResonantNucleus"] == ["31P"]  # 51.707 MHz at 3 T
    binary = _sample(public_data, "spec2nii_test_data/jmrui/press2.mrui")
    path = tmp_path / "trailer.mrui"
    path.write_bytes(binary.read_bytes() + "Müller".encode("latin-1"))
    [d] = miox.load(path)
    assert d.meta["AdditionalInformation"]["Value"].endswith("Müller")


@pytest.mark.parametrize("line", ["SamplingInterval: 0E0\n", ""])
def test_jmrui_without_a_sampling_interval(public_data, tmp_path, line):
    source = _sample(public_data, "spec2nii_test_data/jmrui/P31rest_proc_jmrui.txt")
    path = tmp_path / "interval.txt"
    path.write_text(re.sub(r"SamplingInterval:[^\n]*\n", line, source.read_text()))
    with pytest.raises(ReaderError, match=r"interval.txt: SamplingInterval (0.0|None): no dwell"):
        miox.load(path)


#**************************************************************************************************#
#                                               VASF                                               #
#**************************************************************************************************#
def test_vasf_sample_types_and_unstated_values(public_data, tmp_path):
    rsp = _sample(public_data, VASF + ".rsp")
    text = rsp.read_text()

    def variant(name: str, edited: str) -> Path:
        folder = tmp_path / name
        folder.mkdir()
        shutil.copy(rsp.with_suffix(".rsd"), folder / "press_cp0.rsd")
        (folder / "press_cp0.rsp").write_text(edited)
        return folder / "press_cp0.rsp"

    for key, value in (("data_type", "complex integer"), ("data_format", "vax")):
        edited, count = re.subn(rf"{key}=[^;\n]*", f"{key}= {value}", text)
        assert count == 1
        with pytest.raises(ReaderError, match=f"{key} '{value}' is not read"):
            miox.load(variant(key, edited))
    [original] = miox.load(rsp)
    edited, count = re.subn(r"\n(flip_angle|averages|echo_time_1|repetition_time_1)=[^\n]*", "",
                            text)
    assert count == 4
    [d] = miox.load(variant("unstated", edited))
    for key in ("ExcitationFlipAngle", "NumberOfAverages", "EchoTime", "RepetitionTime"):
        assert key in original.meta and key not in d.meta
    assert np.array_equal(d.data, original.data)


@pytest.mark.parametrize("cut", [4, 8, 32768])  # of one 4096-point FID: half a point, a point, all
def test_vasf_truncated_data(public_data, tmp_path, cut):
    rsp = _sample(public_data, VASF + ".rsp")
    shutil.copy(rsp, tmp_path / rsp.name)
    data = rsp.with_suffix(".rsd").read_bytes()
    (tmp_path / "press_cp0.rsd").write_bytes(data[:len(data) - cut])
    with pytest.raises(ReaderError, match="press_cp0.rsd: truncated: .* complex points"):
        miox.load(tmp_path / rsp.name)


#**************************************************************************************************#
#                                            UCSF DDF                                              #
#**************************************************************************************************#
def test_ddf_header_values(tmp_path):
    second = ("\nDATA DESCRIPTOR FILE\nnumber of dimensions: 4\n"
              "dimension 1: type: time npoints: 8\n"
              "dimension 2: type: k-space npoints: 12 pixel spacing(mm): 3.330000\n"
              "dimension 3: type: k-space npoints: 12 pixel spacing(mm): 3.330000\n"
              "dimension 4: type: epsi_flyback npoints: 16 pixel spacing(mm): 5.400000\n")
    [d] = miox.load(_ddf(tmp_path / "appended", appended=second))
    assert d.shape == (3, 1, 1, 8) and d.dwelltime == 5e-4
    assert d.data[2, 0, 0, 0] == 1 - 2j and d.data[0, 0, 0, 7] == 8
    [d] = miox.load(_ddf(tmp_path / "sweep", **{"dwelltime(ms)": None, "sweepwidth(Hz)": "4000"}))
    assert d.dwelltime == 2.5e-4 and d.meta["DwellTime"] == 2.5e-4
    [d] = miox.load(_ddf(tmp_path / "isotope", isotope=None))
    assert "ResonantNucleus" not in d.meta and d.meta["SpectrometerFrequency"] == [123.2]
    with pytest.raises(ReaderError, match="1 components per value"):
        miox.load(_ddf(tmp_path / "real", **{"number of components": "1"}))


#**************************************************************************************************#
#                                              FID-A                                               #
#**************************************************************************************************#
def test_fida_four_long_dimensions_and_no_frequency(tmp_path):
    fids = np.ones((8, 2, 2, 2, 2)) * (1 + 1j)
    dims = {"t": 1.0, "coils": 2.0, "averages": 3.0, "subSpecs": 4.0, "extras": 5.0}
    out = {"fids": fids, "dims": dims, "dwelltime": 2.5e-4, "txfrq": 123.2e6, "te": 30.0}
    scipy.io.savemat(tmp_path / "four.mat", {"out": out})
    with pytest.raises(ReaderError, match="coils, averages, subSpecs, extras all longer than 1"):
        miox.load(tmp_path / "four.mat")
    out = {"fids": fids[:, :, :, 0, 0], "dims": dict(dims, subSpecs=0.0, extras=0.0),
           "dwelltime": 2.5e-4}
    scipy.io.savemat(tmp_path / "unstated.mat", {"out": out})
    [d] = miox.load(tmp_path / "unstated.mat")
    assert d.shape == (1, 1, 1, 8, 2, 2) and "SpectrometerFrequency" not in d.meta
    assert d.dwelltime == 2.5e-4


#**************************************************************************************************#
#                                              Varian                                              #
#**************************************************************************************************#
def test_varian_console_without_comment_repetition_time_and_receivers(public_data, tmp_path):
    source = _sample(public_data, "spec2nii_test_data/varian/13C_spuls_01.fid")
    [original] = miox.load(source)
    folder = tmp_path / source.name
    shutil.copytree(source, folder)
    procpar = ng.varian.read_procpar(str(folder / "procpar"))
    assert {"comment", "tr", "rcvrs"} <= set(procpar)
    del procpar["comment"], procpar["tr"]
    procpar["rcvrs"]["values"] = ["n"]
    ng.varian.write_procpar(str(folder / "procpar"), procpar, overwrite=True)
    [d] = miox.load(folder)
    assert "PatientName" not in d.meta and "RepetitionTime" not in d.meta
    assert d.shape == original.shape and np.array_equal(d.data, original.data)


@pytest.mark.parametrize("removed, match", [
    (("seqfil",), None), (("sw",), "states no sw"), (("sfrq", "tn"), "states no sfrq, tn"),
])
def test_varian_console_without_sequence_width_or_frequency(public_data, tmp_path, removed,
                                                            match):
    """No sequence: no ProtocolName; no spectral width, frequency or nucleus: named."""
    source = _sample(public_data, "spec2nii_test_data/varian/13C_spuls_01.fid")
    folder = tmp_path / source.name
    shutil.copytree(source, folder)
    procpar = ng.varian.read_procpar(str(folder / "procpar"))
    for name in removed:
        del procpar[name]
    ng.varian.write_procpar(str(folder / "procpar"), procpar, overwrite=True)
    if match is not None:
        with pytest.raises(ReaderError, match=f"{source.name}: procpar {match}"):
            miox.load(folder)
        return
    [d] = miox.load(folder)
    assert "ProtocolName" not in d.meta and "ProtocolName" in miox.load(source)[0].meta
