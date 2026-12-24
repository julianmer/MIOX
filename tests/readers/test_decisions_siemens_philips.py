####################################################################################################
#                                test_decisions_siemens_philips.py                                 #
####################################################################################################
#                                                                                                  #
# Authors: J. P. Merkofer (j.p.merkofer@tue.nl)                                                    #
#                                                                                                  #
# Created: 03/12/26                                                                                #
#                                                                                                  #
# Purpose: Siemens twix noise streams without dwell time, every measurement of a multi-RAID twix   #
#          file (a copy of a public file with its measurement table rewritten), the keys of an     #
#          adjustment measurement from its own protocol, and a Philips data/list read by itself    #
#          whatever SPAR or DICOM lies beside it.                                                  #
#                                                                                                  #
####################################################################################################


#*************#
#   imports   #
#*************#
from __future__ import annotations

import shutil
import struct
import sys
import warnings
from pathlib import Path

import numpy as np
import pydicom
import pytest

# own
import miox
from miox.readers.siemens_twix import SiemensTwixReader
from miox.readers.siemens_twix_mrs import TwixMrs
from tests.readers.test_twix_items import Stream, measurement, signal

SIEMENS = "spec2nii_test_data/Siemens"
TWIX_VD = "suspect/tests/test_data/siemens/twix_vd.dat"  # [noise adjustment, svs_se scan]
XA20 = SIEMENS + "/XAData/XA20/twix/meas_MID00027_FID07653_svs_se_30_WS_on.dat"
VE_TWIX = SIEMENS + "/VEData/Twix/meas_MID00235_FID62740_svs_se_t_c15_s10_R10.dat"
GRE = "gadgetron/simple_gre/meas_MiniGadgetron_GRE.dat"
HYPER = "spec2nii_test_data/philips/hyper"
ACT = "HBCD_HYPER_r5712_Export_WIP_HYPER_5_2_raw_act.SPAR"
RAID_ENTRY = 152  # bytes of one measurement entry, after the 8-byte header


def _public(public_data: Path, name: str) -> Path:
    if not (public_data / name).exists():
        pytest.skip(f"{name} not fetched")
    return public_data / name


def _load(path: Path) -> list:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return miox.load(path)


#**************************************************************************************************#
#                                      twix noise dwell time                                       #
#**************************************************************************************************#
def test_a_noise_stream_has_no_dwell_time():
    """The noise scan's dwell time is not stated; a phase correction stream keeps the protocol's."""
    mrs = measurement(noise=Stream(signal(8, 4, 3), ["Col", "Cha", "Ave"]),
                      phasecor=Stream(signal(8, 4), ["Col", "Cha"]))
    [noise], [phasecor] = mrs.spectra("noise"), mrs.spectra("phasecor")
    assert noise.dwelltime is None and TwixMrs.NOISE_DWELL in noise.notes
    assert phasecor.dwelltime == 250e-6 and not phasecor.notes


def test_raw_twix_noise_has_no_dwell_time(public_data):
    image, noise = _load(_public(public_data, GRE))
    assert image.meta["DwellTime"] == pytest.approx(7.8e-6)
    assert "DwellTime" not in noise.meta and not noise.headers["sample_time_us"].any()
    assert any("dwell time of the noise scan is not stated" in n for n in noise.provenance.notes)


#**************************************************************************************************#
#                                         multi-RAID twix                                          #
#**************************************************************************************************#
def _measurements(source: Path, target: Path, order: list[int]) -> Path:
    """A copy of a multi-RAID twix file whose measurement table lists the source's entries in
    ``order`` (an entry may come more than once: the same measurement read again)."""
    shutil.copy(source, target)
    with open(target, "r+b") as fh:
        head = fh.read(8)
        assert struct.unpack("<II", head)[0] == 0
        count = struct.unpack("<II", head)[1]
        entries = [fh.read(RAID_ENTRY) for _ in range(count)]
        fh.seek(4)
        fh.write(struct.pack("<I", len(order)) + b"".join(entries[i] for i in order))
    return target


def test_every_measurement_of_noise_noise_scan_is_read(public_data, tmp_path):
    """[noise, noise, scan]: the scan first, as the file of [noise, scan] gives it, then each
    noise measurement, named and noted by its place in the file."""
    source = _public(public_data, TWIX_VD)
    copy = _measurements(source, tmp_path / "twix_vd.dat", [0, 0, 1])
    original, got = _load(source), _load(copy)
    assert [d.name for d in original] == ["twix_vd", "twix_vd_ref", "twix_vd_meas1_noise"]
    assert [d.name for d in got] == ["twix_vd", "twix_vd_ref", "twix_vd_meas1_noise",
                                     "twix_vd_meas2_noise"]
    for d, reference in zip(got[:2], original[:2], strict=True):
        np.testing.assert_array_equal(d.data, reference.data)
        assert d.meta["EchoTime"] == reference.meta["EchoTime"]
        assert "measurement 3 of 3 in the file (svs_se_breast_TE135P_18ch_2019DDMM_ID)" in \
            d.provenance.notes
    for number, d in enumerate(got[2:], 1):
        assert f"measurement {number} of 3 in the file (AdjCoilSens)" in d.provenance.notes
        np.testing.assert_array_equal(d.data, original[2].data)
        assert "DwellTime" not in d.meta


def test_the_adjustment_measurement_has_its_own_keys(public_data):
    """The Phoenix buffer of the coil sensitivity measurement before the scan is the scan's
    protocol (TE 30 ms, dwell 416.7 µs): its keys come from its own, MeasYaps."""
    scan, adjustment = (d for d in _load(_public(public_data, XA20))
                        if not d.name.endswith(("_ref", "_noise", "_rtfeedback")))
    assert scan.meta["EchoTime"] == 0.03 and adjustment.name.endswith("_meas1")
    assert adjustment.meta["DwellTime"] == pytest.approx(4e-6)
    assert adjustment.meta["EchoTime"] == pytest.approx(0.71e-3)
    assert adjustment.meta.source["EchoTime"] == "twix header: MeasYaps/alTE[0]"


def test_a_measurement_that_cannot_be_read_is_noted(public_data, tmp_path, monkeypatch):
    copy = _measurements(_public(public_data, TWIX_VD), tmp_path / "twix_vd.dat", [0, 0, 1])
    read = SiemensTwixReader._read

    def failing(self, sniff, twix, notes, scan=True):
        if not scan:
            raise ValueError("unreadable")
        return read(self, sniff, twix, notes, scan)

    monkeypatch.setattr(SiemensTwixReader, "_read", failing)
    scan, ref = _load(copy)
    assert ref.name == "twix_vd_ref"
    assert [n for n in scan.provenance.notes if n.endswith("not read: ValueError: unreadable")] \
        == [f"measurement {n} of 3 in the file (AdjCoilSens) not read: ValueError: unreadable"
            for n in (1, 2)]


def test_a_broken_pipe_is_not_a_measurement_that_cannot_be_read(public_data, monkeypatch):
    """A progress bar written to a closed pipe while an earlier measurement is read fails the
    file instead of dropping the measurement."""
    read = SiemensTwixReader._read

    def failing(self, sniff, twix, notes, scan=True):
        if not scan:
            raise BrokenPipeError(32, "Broken pipe")
        return read(self, sniff, twix, notes, scan)

    monkeypatch.setattr(SiemensTwixReader, "_read", failing)
    with pytest.raises(miox.ReaderError, match=r"not readable as siemens_twix \(BrokenPipeError"):
        _load(_public(public_data, TWIX_VD))


class ClosedPipe:
    def write(self, text: str) -> int:
        raise BrokenPipeError(32, "Broken pipe")

    def flush(self) -> None:
        raise BrokenPipeError(32, "Broken pipe")


def test_progress_bars_of_a_raw_measurement_stay_off_the_terminal(public_data, monkeypatch):
    """The noise adjustment before the scan is imaging raw data: pyMapVBVD's progress bars while
    it is read go into the notes, so a closed terminal does not fail the read."""
    path = _public(public_data, TWIX_VD)
    monkeypatch.setattr(sys, "stderr", ClosedPipe())
    names = [d.name for d in _load(path)]
    assert names == ["twix_vd", "twix_vd_ref", "twix_vd_meas1_noise"]


def test_a_single_measurement_file_is_read_as_one(public_data):
    for d in _load(_public(public_data, VE_TWIX)):
        assert not any(n.startswith("measurement ") for n in d.provenance.notes)
        assert "_meas" not in d.name


#**************************************************************************************************#
#                                       data/list by itself                                        #
#**************************************************************************************************#
def _data_list(public_data: Path, folder: Path, stem: str) -> Path:
    """The public HYPER data/list named ``stem`` in a new folder; the .data's path."""
    source = _public(public_data, HYPER)
    if not (source / "raw_226.data").exists():
        pytest.skip("HYPER .data not fetched")
    folder.mkdir(parents=True)
    for suffix in (".data", ".list"):
        (folder / f"{stem}{suffix}").symlink_to(source / f"raw_226{suffix}")
    return folder / f"{stem}.data"


def _same(got: list, alone: list) -> None:
    assert [d.name for d in got] == [d.name for d in alone]
    for d, reference in zip(got, alone, strict=True):
        np.testing.assert_array_equal(d.data, reference.data)
        np.testing.assert_array_equal(d.affine, np.diag([1e4, 1e4, 1e4, 1.0]))
        assert d.dwelltime is None and d.missing == reference.missing
        keys = {k: v for k, v in d.meta.items() if k != "ConversionTime"}
        assert keys == {k: v for k, v in reference.meta.items() if k != "ConversionTime"}
        assert d.meta["OriginalFile"] == ["raw_5.data", "raw_5.list"]
        assert d.provenance.notes == reference.provenance.notes
        assert set(d.meta.vendor) == {"list_header", "list_info", "list_vectors"}


def test_data_list_takes_nothing_from_a_spar_or_dicom_beside_it(public_data, tmp_path):
    """The scan's own SPAR by name, in its folder and the one beside it, and its DICOM change
    nothing: the datasets carry only what the .data/.list state."""
    alone = _load(_data_list(public_data, tmp_path / "alone", "raw_5"))
    data = _data_list(public_data, tmp_path / "scan" / "raw", "raw_5")
    source = public_data / HYPER
    (tmp_path / "scan" / "spar").mkdir()
    shutil.copy(source / ACT, tmp_path / "scan" / "spar" / "A_5_2_raw_act.SPAR")
    _same(_load(data), alone)
    shutil.copy(source / ACT, data.parent / "A_5_2_raw_act.SPAR")
    _same(_load(data), alone)
    pydicom.dcmread(source / "converted_dcm.dcm").save_as(data.parent / "a.dcm")
    _same(_load(data), alone)
    assert all(any("states neither frequency" in n for n in d.provenance.notes) for d in alone)
