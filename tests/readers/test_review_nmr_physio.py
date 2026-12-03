####################################################################################################
#                                    test_review_nmr_physio.py                                     #
####################################################################################################
#                                                                                                  #
# Authors: J. P. Merkofer (j.p.merkofer@tue.nl)                                                    #
#                                                                                                  #
# Created: 02/12/26                                                                                #
#                                                                                                  #
# Purpose: Edge cases of the NMR, physio, surface and transform readers on synthetic files: CSDM   #
#          spectra stored downfield first, TopSpin qf dwell times and ser files stopped early,     #
#          JCAMP-DX comments after data, XY pairs and pages of one value, FreeSurfer labels, LTA   #
#          files of two transforms, PMU sections without end, CMRR logs without CHANNEL, Philips   #
#          rows that are not read, RS2D indirect frequencies, JEOL units, ExamCard decimal         #
#          commas, minispec reports and Bruker gradient shapes.                                    #
#                                                                                                  #
####################################################################################################


#*************#
#   imports   #
#*************#
from __future__ import annotations

import base64
import json
from pathlib import Path

import numpy as np
import pytest

# own
import miox
from miox.meta import Meta
from miox.quicklook_pages import SpectrumPage
from miox.readers.base import ReaderError
from miox.readers.jcamp import JcampReader
from miox.readers.jeol import JeolReader
from miox.readers.minispec import Report
from miox.readers.philips_examcard import PhilipsExamCardReader
from miox.readers.rf_pulse import BrukerShapeReader
from miox.readers.rs2d import Rs2dReader
from miox.sniff import Format, Kind, Sniff
from tests.conftest import PUBLIC_DATA

SIDEBANDS = (PUBLIC_DATA / "mrsimulator/tests/spectral_integration_tests/"
             "simpson_simulated_lineshapes/sideband_sideband")


#**************************************************************************************************#
#                                               CSDM                                               #
#**************************************************************************************************#
def csdm(path: Path, values: np.ndarray, *dimensions: dict) -> Path:
    """A CSDM file of one complex64 variable, ``values`` with the fastest dimension first."""
    components = base64.b64encode(values.astype("<c8").T.tobytes()).decode()
    path.write_text(json.dumps({"csdm": {"version": "1.0", "dimensions": list(dimensions),
                                         "dependent_variables": [{
                                             "type": "internal", "numeric_type": "complex64",
                                             "quantity_type": "scalar", "encoding": "base64",
                                             "components": [components]}]}}))
    return path


def test_csdm_spectrum_is_stored_downfield_first(tmp_path):
    """Eight points at (index - 4) x 100 Hz, the peak at file index 5 (100 Hz): stored with the
    frequency falling, the page's axis puts the peak at 100 Hz."""
    values = np.zeros(8, complex)
    values[5] = 1
    path = csdm(tmp_path / "s.csdf", values, {"type": "linear", "count": 8, "increment": "100 Hz",
                                              "quantity_name": "frequency", "complex_fft": True})
    [image] = miox.load(path)
    stored = image.data[0, 0, 0]
    assert np.argmax(np.abs(stored)) == 2
    direct, _ = SpectrumPage(image, "s").axes()
    assert direct[np.argmax(np.abs(stored))] == pytest.approx(100.0)
    assert image.meta["SpectralWidth"] == pytest.approx(800.0)
    assert image.provenance.notes == ("no origin_offset, no chemical shift: point N / 2 at "
                                      "-100 Hz",)


def test_csdm_reference_shift_from_origin_offset(tmp_path):
    """origin_offset 100 MHz: point N / 2 of the stored (falling) axes over it in ppm."""
    direct = {"type": "linear", "count": 8, "increment": "100 Hz", "quantity_name": "frequency",
              "complex_fft": True, "origin_offset": "100 MHz"}
    indirect = {"type": "linear", "count": 4, "increment": "50 Hz", "quantity_name": "frequency",
                "coordinates_offset": "1 kHz", "origin_offset": "25 MHz"}
    values = np.zeros((8, 4), complex)
    values[5, 1] = 1
    [image] = miox.load(csdm(tmp_path / "s.csdf", values, direct, indirect))
    assert np.argwhere(np.abs(image.data[0, 0, 0]) == 1).tolist() == [[2, 2]]
    assert image.meta["ReferencePPM"] == pytest.approx(-1.0)  # -100 Hz at 100 MHz
    assert image.meta["IndirectReferencePPM"] == [pytest.approx(42.0)]  # 1050 Hz at 25 MHz
    assert image.meta["SpectrometerFrequency"] == [100.0, 25.0]
    assert image.provenance.notes == ()


@pytest.mark.data
def test_csdm_peak_lies_at_its_coordinate_in_the_file():
    """mrsimulator's test04: the tallest point of the direct axis, read from the file's own
    coordinates, lies where the page's axis puts the tallest stored point."""
    path = SIDEBANDS / "test04" / "test04.csdf"
    if not path.is_file():
        pytest.skip("mrsimulator samples absent")
    file = json.loads(path.read_text())["csdm"]
    dimension = file["dimensions"][0]
    n, step = dimension["count"], float(dimension["increment"].split()[0]) * 1e3
    raw = np.frombuffer(base64.b64decode(file["dependent_variables"][0]["components"][0]), "<c8")
    raw = raw.reshape(file["dimensions"][1]["count"], n)  # (slowest, fastest)
    coordinate = (np.argmax(np.abs(raw).max(axis=0)) - n // 2) * step
    [image] = miox.load(path)
    stored = np.abs(image.data[0, 0, 0]).max(axis=1)
    direct, _ = SpectrumPage(image, "test04").axes()
    assert direct[np.argmax(stored)] == pytest.approx(coordinate)


#**************************************************************************************************#
#                                             TopSpin                                              #
#**************************************************************************************************#
def acqus(path: Path, **values) -> None:
    lines = ["##TITLE= Parameter file, TopSpin 4.1.4", "##JCAMPDX= 5.0"]
    lines += [f"##${k}= {v}" for k, v in values.items()]
    path.write_text("\n".join(lines + ["##END="]) + "\n")


DIRECT = {"TD": 8, "SW_h": 5000.0, "SFO1": 400.13, "BF1": 400.13, "NUC1": "<1H>", "DTYPA": 0,
          "BYTORDA": 0, "NC": 0}


def test_topspin_qf_dwell_time_is_half_of_one_over_sw(tmp_path):
    """qf samples TD real points at twice SW_h: the dwell time is 1 / (2 SW_h)."""
    folder = tmp_path / "study" / "10"
    folder.mkdir(parents=True)
    acqus(folder / "acqus", **DIRECT, AQ_mod=0)
    np.arange(1, 9, dtype="<i4").tofile(folder / "fid")
    [d] = miox.load(folder / "fid")
    assert d.meta["DwellTime"] == pytest.approx(1e-4) and d.dwelltime == pytest.approx(1e-4)
    assert d.meta.source["DwellTime"] == "acqus: 1 / (2 SW_h)"


def test_topspin_ser_with_fewer_rows_than_acqu2s_td(tmp_path):
    """Three whole rows (4 complex points padded to 1024 bytes each) and part of a fourth of TD
    6: the whole rows are read, the part row is left out."""
    folder = tmp_path / "study" / "11"
    folder.mkdir(parents=True)
    acqus(folder / "acqus", **DIRECT, AQ_mod=3)
    acqus(folder / "acqu2s", TD=6, SW=10.0, SFO1=100.6, BF1=100.6, NUC1="<13C>", FnMODE=6)
    rows = np.arange(4)[:, None] * 1000 + np.arange(256)
    rows.astype("<i4").ravel()[:3 * 256 + 100].tofile(folder / "ser")
    [d] = miox.load(folder / "ser")
    expected = rows[:3, 0:8:2] - 1j * rows[:3, 1:8:2]  # conjugated
    assert np.array_equal(d.data[0, 0, 0], expected.T)
    assert "3 of acqu2s TD 6 rows stored, the part row after them left out" in d.provenance.notes
    assert not any("cannot be shaped" in n for n in d.provenance.notes)


def test_topspin_acqu2s_without_sw(tmp_path):
    folder = tmp_path / "study" / "12"
    folder.mkdir(parents=True)
    acqus(folder / "acqus", **DIRECT, AQ_mod=3)
    acqus(folder / "acqu2s", TD=2, SFO1=100.6, NUC1="<13C>", FnMODE=6)
    np.arange(512, dtype="<i4").tofile(folder / "ser")
    [d] = miox.load(folder / "ser")
    assert d.data.shape == (1, 1, 1, 4, 2)
    assert d.dim_info[5]["info"] == "acqu2s: 13C, no SW or SFO1, FnMODE 6, rows as acquired"


#**************************************************************************************************#
#                                             JCAMP-DX                                             #
#**************************************************************************************************#
SPECTRUM = """##TITLE= test
##JCAMP-DX= 5.01
##DATA TYPE= NMR SPECTRUM
##DATA CLASS= XYDATA
##.OBSERVE FREQUENCY= 100.0
##.OBSERVE NUCLEUS= ^1H
##XUNITS= HZ
##FIRSTX= 700
##LASTX= 0
##NPOINTS= 8
"""


def jcamp(path: Path, text: str) -> list:
    path.write_text(text)
    return JcampReader().read(Sniff(path, Format.JCAMP_NMR, Kind.SPECTROSCOPY))


def test_jcamp_comment_after_a_data_line(tmp_path):
    [d] = jcamp(tmp_path / "c.jdx", SPECTRUM + "##XYDATA= (X++(Y..Y))\n700AJJJ $$ checkpoint\n"
                "400DJJJJ\n##END=\n")
    assert d.data[0, 0, 0].tolist() == [1, 2, 3, 4, 5, 6, 7, 8]


@pytest.mark.parametrize("label", ["XYDATA", "XYPOINTS", "PEAK TABLE"])
def test_jcamp_xy_pairs(tmp_path, label):
    """(XY..XY) tables and peak tables hold X and Y pairs, X scaled by XFACTOR and Y by
    YFACTOR."""
    [d] = jcamp(tmp_path / "p.jdx", SPECTRUM + f"##XFACTOR= 10\n##YFACTOR= 2\n##{label}= (XY..XY)\n"
                "70, 1; 60, 2; 50, 3; 40, 4\n30, 5; 20, 6; 10, 7; 0, 8\n##END=\n")
    assert d.data[0, 0, 0].tolist() == [2, 4, 6, 8, 10, 12, 14, 16]
    assert d.meta["SpectralWidth"] == pytest.approx(800.0)
    assert d.meta["ReferencePPM"] == pytest.approx(3.0)  # 300 Hz at 100 MHz


@pytest.mark.parametrize("table, values, decimal", [
    ("(X++(Y..Y))\n700,0 1,5 2,5 3,5 4,5\n300,0 5,5 6,5 7,5 8,5\n",
     [1.5, 2.5, 3.5, 4.5, 5.5, 6.5, 7.5, 8.5], True),
    ("(XY..XY)\n" + "".join(f"{700 - 100 * k},0 {k + 1},5\n" for k in range(8)),
     [1.5, 2.5, 3.5, 4.5, 5.5, 6.5, 7.5, 8.5], True),
    ("(X++(Y..Y))\n700 1,2,3,4\n300 5,6,7,8\n", [1, 2, 3, 4, 5, 6, 7, 8], False),
])
def test_jcamp_decimal_commas(tmp_path, table, values, decimal):
    """Commas between digits are decimal points where only that reading gives the NPOINTS 8
    values; commas that separate 8 values stay separators."""
    [d] = jcamp(tmp_path / "d.jdx", SPECTRUM + f"##XYDATA= {table}##END=\n")
    assert d.data[0, 0, 0].tolist() == values
    noted = any("commas between digits read as decimal points" in n
                for n in d.provenance.notes)
    assert noted == decimal


def test_jcamp_pages_of_one_page_value_are_rows(tmp_path):
    """Two (R, I) pairs of pages under the same T1 value: two rows, not one replaced."""
    page = "##PAGE= T1=0\n##DATA TABLE= (T2++({0}..{0})), FID\n0 {1}\n"
    head = SPECTRUM.replace("NMR SPECTRUM", "nD NMR FID")
    [d] = jcamp(tmp_path / "f.jdx", head + """##NTUPLES= nD NMR FID
##VAR_NAME= TIME1, TIME2, FID/REAL, FID/IMAG
##SYMBOL= T1, T2, R, I
##VAR_DIM= 2, 4, 4, 4
##UNITS= SECONDS, SECONDS, ARBITRARY UNITS, ARBITRARY UNITS
##FACTOR= 1, 1, 1, 1
##FIRST= 0, 0, 0, 0
##LAST= 0, 0.003, 0, 0
""" + page.format("R", "1 2 3 4") + page.format("I", "0 0 0 0") + page.format("R", "5 6 7 8")
        + page.format("I", "1 1 1 1") + "##END NTUPLES= nD NMR FID\n##END=\n")
    assert d.data.shape == (1, 1, 1, 4, 2)
    assert d.data[0, 0, 0, :, 0].tolist() == [1, 2, 3, 4]
    assert d.data[0, 0, 0, :, 1].tolist() == [5 - 1j, 6 - 1j, 7 - 1j, 8 - 1j]  # conjugated


#**************************************************************************************************#
#                                     FreeSurfer labels, LTA                                       #
#**************************************************************************************************#
def test_freesurfer_label_spaces_and_empty_label(tmp_path):
    path = tmp_path / "lh.empty.label"
    path.write_text("#!ascii label  , from subject fsaverage vox2ras=TkReg\n0\n")
    [s] = miox.load(path)
    assert s.vertices.shape == (0, 3) and s.space == "FreeSurfer tkr RAS (mm)"
    assert "empty label: no vertices" in s.provenance.notes
    row = "5  128.000  130.000  90.000 0.0000000000\n"
    path = tmp_path / "lh.vox.label"
    path.write_text("#!ascii label  , from subject x vox2ras=Voxel\n1\n" + row)
    assert miox.load(path)[0].space == "FreeSurfer voxel coordinates"
    path = tmp_path / "lh.other.label"
    path.write_text("#!ascii label  , from subject x vox2ras=Other\n1\n" + row)
    [s] = miox.load(path)
    assert s.space == "not stated"
    assert "vox2ras=Other: coordinate space not known" in s.provenance.notes


def test_lta_with_two_transforms(tmp_path):
    matrix = "1 0 0 {}\n0 1 0 {}\n0 0 1 {}\n0 0 0 1\n"
    path = tmp_path / "two.lta"
    path.write_text("type      = 1 # LINEAR_RAS_TO_RAS\nnxforms   = 2\n"
                    "mean      = 0.0 0.0 0.0\nsigma     = 1.0\n1 4 4\n" + matrix.format(1, 2, 3)
                    + "mean      = 0.0 0.0 0.0\nsigma     = 1.0\n1 4 4\n" + matrix.format(4, 5, 6))
    first, second = miox.load(path)
    assert first.matrix[:3, 3].tolist() == [1, 2, 3] and second.matrix[:3, 3].tolist() == [4, 5, 6]


#**************************************************************************************************#
#                                              physio                                              #
#**************************************************************************************************#
def test_pmu_section_start_without_end(tmp_path):
    """A 5002 that no 6002 closes: its words up to the last one that is no integer are its text,
    the stated rate is read from it, the integers after it are samples."""
    path = tmp_path / "open.puls"
    path.write_text("1 2 40 280 5002 Logging PULSE signal: PULS_SAMPLES_PER_SECOND = 50; end "
                    "1653 1593 5000 1545 5003\nLogStartMDHTime: 1000\nLogStartMPCUTime: 1000\n"
                    "LogStopMPCUTime: 1100\n6003\n")
    [d] = miox.load(path)
    assert d.sampling_frequency == 50.0
    assert d.data[:, 0].tolist() == [1653, 1593, 1545] and d.events["trigger"].tolist() == [2]
    assert d.meta.vendor["text_sections"] == [
        "Logging PULSE signal: PULS_SAMPLES_PER_SECOND = 50; end"]
    assert any("5002 without its end 6002" in n for n in d.provenance.notes)
    assert not any("words outside" in n for n in d.provenance.notes)


def test_cmrr_logs_without_channel_column(tmp_path):
    """LogVersion 1: ACQ_TIME_TICS VALUE SIGNAL, the one signal named by LogDataType; the Info
    log has four columns."""
    head = "UUID        = a6df\nScanDate    = 20190114_143828\nLogVersion  = 1\n"
    (tmp_path / "Physio_1_a6df_PULS.log").write_text(
        head + "LogDataType = PULS\nSampleTime  = 2\n\nACQ_TIME_TICS  VALUE  SIGNAL\n\n"
        "     100   1834\n     102   1805\n     104   1782  PULS_TRIGGER\n     106   1758\n")
    (tmp_path / "Physio_1_a6df_Info.log").write_text(
        head + "LogDataType = ACQUISITION_INFO\nNumSlices   = 2\nNumVolumes  = 1\n\n"
        "VOLUME   SLICE   ACQ_START_TICS  ACQ_FINISH_TICS\n\n     0  0  101  110\n"
        "     0  1  111  120\n")
    [d] = miox.load(tmp_path / "Physio_1_a6df_PULS.log")
    assert d.channels == ("cardiac",) and d.data[:, 0].tolist() == [1834, 1805, 1782, 1758]
    assert d.events["puls_trigger"].tolist() == [2] and d.events["volume"].tolist() == [1]
    [info] = miox.load(tmp_path / "Physio_1_a6df_Info.log")
    assert info.channels == ("volume", "slice", "acq_start_tics", "acq_finish_tics")
    assert info.data.tolist() == [[0, 0, 101, 110], [0, 1, 111, 120]]


def test_philips_physlog_rows_not_read_are_counted(tmp_path):
    path = tmp_path / "SCANPHYSLOG20200101.log"
    path.write_text("## Physlog file version = 2\n# v1raw v2raw  v1 v2  ppu resp  gx gy gz mark\n"
                    "1 2 3 4 5 6 7 8 9 0000\n1 2 3 4 5 6 7 8 9 0002\n1 2 3\n"
                    "1 2 3 4 5 6 7 8 9 zz\n1 2 3 4 5 6 7 8 9 0200\n")
    [d] = miox.load(path)
    assert d.data.shape == (3, 9)
    assert d.events["ppu_trigger"].tolist() == [1] and d.events["volume"].tolist() == [2]
    assert "1 rows of another column count than 10, not read" in d.provenance.notes
    assert "1 rows with a value that is no number, not read" in d.provenance.notes


#**************************************************************************************************#
#                                        RS2D, JEOL, ExamCard                                      #
#**************************************************************************************************#
def rs2d_header(**values) -> dict:
    return {k: {"value": str(v)} for k, v in values.items()}


def test_rs2d_indirect_frequency_from_its_carrier():
    header = rs2d_header(OBSERVED_FREQUENCY=4.0013e8, BASE_FREQ_1=4.0012e8, NUCLEUS_1="1H",
                         NUCLEUS_2="13C")
    values = Rs2dReader()._keys(header, 1)
    assert values["SpectrometerFrequency"][0] == [400.13] and values["ResonantNucleus"][0] == ["1H"]
    header |= rs2d_header(TRANSMIT_FREQ_2=1.0062e8)
    values = Rs2dReader()._keys(header, 1)
    assert values["SpectrometerFrequency"][0] == [400.13, pytest.approx(100.62)]
    assert values["ResonantNucleus"][0] == ["1H", "13C"]


@pytest.mark.data
def test_rs2d_hsqc_gives_both_frequencies():
    folder = PUBLIC_DATA / "quadsystems_data_test/data/sample3/sample3-hsqc/hsqc/17"
    if not folder.is_dir():
        pytest.skip("RS2D samples absent")
    fid, spectrum = miox.load(folder / "data.dat")
    for d in (fid, spectrum):
        assert d.meta["SpectrometerFrequency"] == [pytest.approx(400.131386324),
                                                   pytest.approx(100.620663064)]


def jeol_info(**units: str) -> dict:
    return {field: {"units": [("none", 1, unit)] + [("none", 0, None)] * 4}
            for field, unit in units.items()}


def test_jeol_offset_and_temperature_in_their_stated_units():
    notes = []
    parameters = {"x_offset": 4.7, "temp_get": 22.1, "info": jeol_info(x_offset="ppm",
                                                                         temp_get="celsius")}
    values = JeolReader()._keys({}, parameters, 1, notes)
    assert values["ReferencePPM"][0] == 4.7 and values["SampleTemperature"][0] == 295.25
    parameters["info"] = jeol_info(x_offset="hertz", temp_get="kelvin")
    values = JeolReader()._keys({}, parameters, 1, notes)
    assert "ReferencePPM" not in values and values["SampleTemperature"][0] == 22.1
    assert notes == ["x_offset in hertz, not ppm: no ReferencePPM"]


def test_examcard_tr_and_te_with_decimal_commas():
    meta = Meta({})
    PhilipsExamCardReader()._keys(meta, {"IF_act_rep_time_echo_time": "6,4 / 2,9"}, {})
    assert meta["RepetitionTime"] == pytest.approx(0.0064)
    assert meta["EchoTime"] == pytest.approx(0.0029)


#**************************************************************************************************#
#                                         minispec, shapes                                         #
#**************************************************************************************************#
def report(time: str, separation: str) -> bytes:
    return ("------------------------\r\nT2 Curve Fit Results\r\n09.11.2026 10:00\r\n"
            f"{separation}Data Points   : 20\r\n------------------------\r\n"
            "SampleId: a\r\n------------------------\r\nTitle of this Data File:\r\na\r\n"
            "------------------------\r\nAmplitude  :   90.000  %\r\n         +/-    0.100  %\r\n"
            f"{time}         :    100.0 ms\r\n         +/-      1.0 ms\r\n").encode("latin-1")


def test_minispec_pulse_separation_in_microseconds():
    for unit in ("µs", "μs", "us"):
        assert Report.pulse_separation({"Pulse Separ.": f"500 {unit}"}) == pytest.approx(5e-4)


def test_minispec_t1_fit_and_report_without_pulse_separation(tmp_path):
    rows = "\n".join(f"{i}\t{2.0 + 2.0 * i:.10f}\t{90.0 * np.exp(-i / 50):.10f}" for i in range(20))
    (tmp_path / "a.dps").write_text(rows + "\n", newline="\r\n")
    (tmp_path / "r.mdt").write_bytes(report("T1", "Pulse Separ.  : 500 µs\r\n"))
    [d] = miox.load(tmp_path / "a.dps")
    assert d.sequence == "T1 (sequence not stated)" and d.meta["EchoTime"] == pytest.approx(1e-3)
    assert d.meta.source["RelaxationFitTime"] == "report r.mdt: T1"
    (tmp_path / "r.mdt").write_bytes(report("T2", ""))
    [d] = miox.load(tmp_path / "a.dps")
    assert d.sequence == "CPMG" and d.meta["EchoTime"] == pytest.approx(2e-3)
    assert d.provenance.notes == ("no pulse separation in the reports that name this file: echo "
                                  "time from the data",)


def test_bruker_gradient_shape_is_named(tmp_path):
    path = tmp_path / "gpnam1"
    path.write_text("##TITLE= SMSQ10.100\n##JCAMP-DX= 5.00 Bruker JCAMP library\n"
                    "##DATA TYPE= Shape Data\n##NPOINTS= 3\n##XYDATA= (X++(Y..Y))\n"
                    "0.0\n1.0\n0.5\n##END=\n")
    with pytest.raises(ReaderError, match="gpnam1: gradient shape \\(XYDATA\\), not an RF pulse"):
        BrukerShapeReader().read(Sniff(path, Format.BRUKER_SHAPE, Kind.SEQUENCE))
