####################################################################################################
#                                    test_dicom_bruker_items.py                                    #
####################################################################################################
#                                                                                                  #
# Authors: J. P. Merkofer (j.p.merkofer@tue.nl)                                                    #
#                                                                                                  #
# Created: 19/11/26                                                                                #
#                                                                                                  #
# Purpose: Siemens XA files of several frames, UIH series of several files, Bruker complex 2dseq   #
#          files of several frame groups, values given by the caller, and a ScanArchive whose      #
#          header layout states no frame count.                                                    #
#                                                                                                  #
####################################################################################################


#*************#
#   imports   #
#*************#
from __future__ import annotations

import re
import shutil
import struct
import warnings
from pathlib import Path

import numpy as np
import pydicom
import pytest

# own
import miox
from tests.readers import test_ge_raw as ge

SPEC2NII = "spec2nii_test_data"
XA_SVS = f"{SPEC2NII}/Siemens/XAData/XA30/meas_MID00479_FID106847_svs_se_135sws.dcm"
UIH_CSI = f"{SPEC2NII}/UIH/mrs_data/dicom/csi_hise_te144_CSI_1201/00000000.dcm"
BRUKER_SVS = f"{SPEC2NII}/bruker/PV-6.0.1/10"
BRUKER_CSI = f"{SPEC2NII}/bruker/PV-6.0.1/6"
DATA = (0x5600, 0x0020)


#**************************************************************************************************#
#                                             helpers                                              #
#**************************************************************************************************#
def _sample(public_data: Path, name: str) -> Path:
    path = public_data / name
    if not path.exists():
        pytest.skip(f"{name} not fetched")
    return path


def _load(path: Path) -> list:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return miox.load(path)


def _text_fid(tmp_path: Path) -> Path:
    """A text FID, which states no frequency, nucleus or dwell time."""
    path = tmp_path / "signal.txt"
    path.write_text("".join(f"{k + 1:15.6E}{-k:15.6E}\n" for k in range(8)))
    return path


#**************************************************************************************************#
#                                          Siemens XA                                              #
#**************************************************************************************************#
def _xa_frames(source: Path, target: Path, frames: int, instance: int) -> None:
    """A copy of a single-frame XA file with ``frames`` frames: frame k is k + 1 times the
    spectrum, its functional groups those of the first frame."""
    ds = pydicom.dcmread(source)
    spectrum = np.frombuffer(ds[DATA].value, dtype=np.single)
    ds[DATA].value = np.concatenate([spectrum * (k + 1) for k in range(frames)]).tobytes()
    ds.NumberOfFrames = frames
    group = ds.PerFrameFunctionalGroupsSequence[0]
    ds.PerFrameFunctionalGroupsSequence = pydicom.Sequence([group] * frames)
    ds.InstanceNumber = instance
    ds.SOPInstanceUID = f"{ds.SOPInstanceUID}.{instance}"
    ds.file_meta.MediaStorageSOPInstanceUID = ds.SOPInstanceUID
    ds.save_as(target)


def test_xa_frames_are_transients(public_data, tmp_path):
    source = _sample(public_data, XA_SVS)
    [single] = _load(source)
    assert single.shape == (1, 1, 1, 2048) and single.dim_tags == (None, None, None)
    folder = tmp_path / "series"
    folder.mkdir()
    _xa_frames(source, folder / "1.dcm", 3, 1)
    [d] = _load(folder / "1.dcm")
    assert d.shape == (1, 1, 1, 2048, 3) and d.dim_tags[0] == "DIM_DYN"
    for k in range(3):
        assert np.array_equal(d.data[0, 0, 0, :, k], single.data[0, 0, 0] * (k + 1))
    assert np.array_equal(d.affine, single.affine) and d.dwelltime == single.dwelltime
    _xa_frames(source, folder / "2.dcm", 3, 2)
    [series] = _load(folder)  # the transients of both files one after the other
    assert series.shape == (1, 1, 1, 2048, 6) and series.dim_tags[0] == "DIM_DYN"
    assert np.array_equal(series.data[..., 3:], d.data)
    assert series.meta["OriginalFile"] == ["1.dcm", "2.dcm"]


def test_xa_frames_that_do_not_divide_the_data(public_data, tmp_path):
    ds = pydicom.dcmread(_sample(public_data, XA_SVS))
    ds.NumberOfFrames = 3  # 2048 points
    ds.save_as(tmp_path / "1.dcm")
    with pytest.raises(miox.ReaderError, match="3 frames"):
        _load(tmp_path / "1.dcm")


#**************************************************************************************************#
#                                              UIH                                                 #
#**************************************************************************************************#
def test_uih_stacked_files_are_dynamics(public_data, tmp_path):
    source = _sample(public_data, UIH_CSI)
    [single] = _load(source)
    for name in ("1.dcm", "2.dcm"):
        shutil.copy(source, tmp_path / name)
    [d] = _load(tmp_path)
    assert d.shape == single.shape + (2,) and d.dim_tags[0] == "DIM_DYN"
    assert np.array_equal(d.data[..., 1], single.data)
    assert d.meta["OriginalFile"] == ["1.dcm", "2.dcm"]


def test_uih_files_that_do_not_combine_stand_alone(public_data, tmp_path):
    source = _sample(public_data, UIH_CSI)
    [single] = _load(source)
    shutil.copy(source, tmp_path / "1.dcm")
    ds = pydicom.dcmread(source)
    ds.SpectralWidth = float(ds.SpectralWidth) * 2  # another dwell time
    ds.save_as(tmp_path / "2.dcm")
    first, second = _load(tmp_path)
    assert first.name == single.name + "_000" and second.name == single.name + "_001"
    assert first.shape == second.shape == single.shape
    assert first.dwelltime == single.dwelltime and second.dwelltime == single.dwelltime / 2
    assert first.meta["OriginalFile"] == ["1.dcm"] and second.meta["OriginalFile"] == ["2.dcm"]
    assert any("kept file by file" in note for note in first.provenance.notes)
    assert not any("file by file" in note for note in single.provenance.notes)


#**************************************************************************************************#
#                                             Bruker                                               #
#**************************************************************************************************#
CYCLES, SLICES = 3, 2


def _frame_groups(public_data: Path, tmp_path: Path) -> Path:
    """A copy of the PV 6.0.1 STEAM scan whose complex reconstruction holds the frame groups
    cycle (fastest), complex and slice: the spectrum of cycle c and slice s is 1 + c + 10 s
    times the scan's."""
    source = _sample(public_data, BRUKER_SVS)
    scan = tmp_path / "study" / "10"
    processed = scan / "pdata" / "2"
    processed.mkdir(parents=True)
    for name in ("acqp", "method"):
        shutil.copy(source / name, scan / name)
    real, imaginary = np.fromfile(source / "pdata/2/2dseq", dtype="<i2").reshape(2, -1)
    order = [(c, k, s) for s in range(SLICES) for k in range(2) for c in range(CYCLES)]
    np.stack([(real, imaginary)[k] for _, k, _ in order]).tofile(processed / "2dseq")
    text = (source / "pdata/2/visu_pars").read_text()
    slope = float(re.search(r"##\$VisuCoreDataSlope=\( 2 \)\n(\S+)", text)[1])
    slopes = " ".join(repr(slope * (1 + c + 10 * s)) for c, _, s in order)
    count = len(order)
    for pattern, replacement in (
            (r"##\$VisuCoreFrameCount=2", f"##$VisuCoreFrameCount={count}"),
            (r"##\$VisuCoreDataSlope=\( 2 \)\n[^\n]*",
             f"##$VisuCoreDataSlope=( {count} )\n{slopes}"),
            (r"##\$VisuCoreDataOffs=\( 2 \)\n[^\n]*",
             f"##$VisuCoreDataOffs=( {count} )\n{' '.join('0' * count)}"),
            (r"##\$VisuFGOrderDescDim=1", "##$VisuFGOrderDescDim=3"),
            (r"##\$VisuFGOrderDesc=\( 1 \)\n[^\n]*",
             f"##$VisuFGOrderDesc=( 3 )\n({CYCLES}, <FG_CYCLE>, <>, 0, 0) "
             f"(2, <FG_COMPLEX>, <>, 0, 1) ({SLICES}, <FG_SLICE>, <>, 1, 0)")):
        text, found = re.subn(pattern, replacement, text)
        assert found == 1, pattern
    (processed / "visu_pars").write_text(text)
    return processed / "2dseq"


def test_bruker_complex_frames_paired_within_their_frame_groups(public_data, tmp_path):
    [single] = _load(_sample(public_data, BRUKER_SVS) / "pdata/2/2dseq")
    assert single.data.ndim == 4 and single.dim_tags == (None, None, None)
    [d] = _load(_frame_groups(public_data, tmp_path))
    assert d.shape == single.shape + (CYCLES, SLICES)
    assert d.dim_tags == ("DIM_DYN", "DIM_USER_0", None)
    assert d.dim_info[6]["info"] == "FG_SLICE"
    for c in range(CYCLES):
        for s in range(SLICES):
            np.testing.assert_allclose(d.data[..., c, s], single.data * (1 + c + 10 * s),
                                       rtol=1e-9, atol=1e-9)
    assert np.array_equal(d.affine, single.affine) and d.dwelltime == single.dwelltime


def _lying(public_data: Path, tmp_path: Path, sample: str, position: str) -> Path:
    """A copy of a Head_Supine scan (headers, fid and the complex reconstruction) that states
    another subject position."""
    source = _sample(public_data, sample)
    scan = tmp_path / position / source.name
    (scan / "pdata" / "2").mkdir(parents=True)
    for name in ("acqp", "method", "fid", "pdata/2/visu_pars", "pdata/2/2dseq"):
        if name == "fid" or name.endswith("2dseq"):
            shutil.copy(source / name, scan / name)
        else:
            text = (source / name).read_text()
            (scan / name).write_text(text.replace("Head_Supine", position))
    return scan


@pytest.mark.parametrize("position", ["Head_Prone", "Foot_Supine", "Tail_Left"])
def test_bruker_grid_of_any_subject_position_is_the_one_visu_pars_states(
        public_data, tmp_path, position):
    [supine] = _load(_sample(public_data, BRUKER_CSI) / "pdata/2/2dseq")
    [d] = _load(_lying(public_data, tmp_path, BRUKER_CSI, position) / "pdata/2/2dseq")
    assert d.shape[:3] == (16, 16, 1)
    np.testing.assert_array_equal(d.affine, supine.affine)
    assert np.allclose(np.linalg.norm(d.affine[:3, :3], axis=0), [2.5, 2.5, 2.0])


def test_bruker_voxel_of_another_subject_position_is_noted(public_data, tmp_path):
    [supine] = _load(_sample(public_data, BRUKER_SVS) / "fid")
    assert not any("subject position" in note for note in supine.provenance.notes)
    [d] = _load(_lying(public_data, tmp_path, BRUKER_SVS, "Foot_Prone") / "fid")
    np.testing.assert_array_equal(d.affine, supine.affine)
    assert any("subject position Foot_Prone" in note for note in d.provenance.notes)


def test_bruker_feet_first_position_as_the_dicom_code(public_data, tmp_path):
    source = _sample(public_data, f"{SPEC2NII}/bruker/PV-6.0.1/1")
    processed = tmp_path / "1" / "pdata" / "1"
    processed.mkdir(parents=True)
    for name in ("acqp", "method"):
        shutil.copy(source / name, tmp_path / "1" / name)
    shutil.copy(source / "pdata/1/2dseq", processed / "2dseq")
    text = (source / "pdata/1/visu_pars").read_text()
    (processed / "visu_pars").write_text(text.replace("Head_Supine", "Foot_Supine"))
    assert _load(source / "pdata/1/2dseq")[0].meta["PatientPosition"] == "HFS"
    assert _load(processed / "2dseq")[0].meta["PatientPosition"] == "FFS"


#**************************************************************************************************#
#                                         given values                                             #
#**************************************************************************************************#
def test_given_frequency_in_hz(tmp_path):
    given = {"SpectrometerFrequency": 123.25e6, "ResonantNucleus": "1H", "DwellTime": 2.5e-4}
    [d] = miox.load(_text_fid(tmp_path), given=given, complete=True)
    assert d.meta["SpectrometerFrequency"] == [pytest.approx(123.25)]
    assert "Hz" in d.meta.source["SpectrometerFrequency"]
    assert d.meta["FieldStrength"] == pytest.approx(2.895, abs=1e-3)


def test_given_numbers_as_text_and_values_of_the_wrong_kind(tmp_path):
    path = _text_fid(tmp_path)
    given = {"SpectrometerFrequency": "123.25", "DwellTime": "2.5e-4", "EchoTime": "0.03",
             "NumberOfAverages": "16", "PatientWeight": 70, "ScanDuration": 12}
    [d] = miox.load(path, given=given)
    assert d.meta["SpectrometerFrequency"] == [123.25] and d.dwelltime == 2.5e-4
    assert d.meta["EchoTime"] == 0.03 and d.meta["NumberOfAverages"] == 16
    assert d.meta["PatientWeight"] == 70 and type(d.meta["ScanDuration"]) is float
    for key, value in (("EchoTime", (0.03, 0.06)), ("EchoTime", "short"), ("DwellTime", None),
                       ("NumberOfAverages", 2.5), ("WaterSuppressed", "yes"),
                       ("ResonantNucleus", 1), ("SequenceName", 7), ("EchoTime", True)):
        with pytest.raises(ValueError, match=key):
            miox.load(path, given={key: value})


def test_given_dwell_time_and_spectral_width_must_agree(tmp_path):
    path = _text_fid(tmp_path)
    with pytest.raises(ValueError, match="DwellTime .* SpectralWidth .* contradict"):
        miox.load(path, given={"DwellTime": 2.5e-4, "SpectralWidth": 2000})
    with pytest.raises(ValueError, match="SpectralWidth"):
        miox.load(path, given={"SpectralWidth": 0})
    [d] = miox.load(path, given={"DwellTime": 2.5e-4, "SpectralWidth": 4000})
    assert d.dwelltime == 2.5e-4 and d.meta["SpectralWidth"] == 4000
    [d] = miox.load(path, given={"DwellTime": 2.5e-4})
    assert d.meta["SpectralWidth"] == pytest.approx(4000)
    assert d.meta.source["SpectralWidth"] == "derived: 1 / DwellTime"


def test_given_key_that_is_no_standard_key(tmp_path):
    with pytest.raises(ValueError, match="SpectrometerFrequncy is not a standard key"):
        miox.load(_text_fid(tmp_path), given={"SpectrometerFrequncy": 123.25})


#**************************************************************************************************#
#                                         GE ScanArchive                                           #
#**************************************************************************************************#
def test_scanarchive_without_a_stated_frame_count(tmp_path):
    frames = ge._frames()
    packets = [ge._packet(1, v - 1, v, view=v) for v in range(1, ge.VIEWS + 1)]
    elements = [ge._frame(v - 1, v, frames[:, 0, v]) for v in range(1, ge.VIEWS + 1)]
    stated = tmp_path / "ScanArchive_stated.h5"
    ge._archive(stated, packets, elements, ge._header())
    [image] = miox.load(stated)
    assert image.flags_of(ge.VIEWS - 1) == ["LAST_IN_SLICE"] and not image.provenance.notes
    header = bytearray(ge._header(slice_table=False))
    struct.pack_into("<f", header, 0, 21.0)  # a revision whose layout has no rh_nframes
    path = tmp_path / "ScanArchive_unstated.h5"
    ge._archive(path, packets, elements, bytes(header))
    [image] = miox.load(path)
    assert image.shape == (ge.VIEWS, ge.COILS, ge.SAMPLES)
    assert image.flags_of(0) == ["FIRST_IN_SLICE"]
    assert image.flags_of(ge.VIEWS - 1) == ["LAST_IN_SLICE"]
    assert not any("frame count" in note for note in image.provenance.notes)
