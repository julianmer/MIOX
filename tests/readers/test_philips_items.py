####################################################################################################
#                                      test_philips_items.py                                       #
####################################################################################################
#                                                                                                  #
# Authors: J. P. Merkofer (j.p.merkofer@tue.nl)                                                    #
#                                                                                                  #
# Created: 19/11/26                                                                                #
#                                                                                                  #
# Purpose: Philips spectroscopy: the edit conditions of a MEGA SDAT found in its rows, the order   #
#          of a data/list's datasets, its transient pairs with a transient missing, its auxiliary  #
#          file among several, the enhanced DICOM's shared echo time and the frames of a series    #
#          of files. Synthetic data, and public samples.                                           #
#                                                                                                  #
####################################################################################################


#*************#
#   imports   #
#*************#
from __future__ import annotations

import re
import warnings
from pathlib import Path

import numpy as np
import pydicom
import pytest
from pydicom.uid import generate_uid

# own
import miox
from miox.readers import PhilipsSparSdatReader
from miox.readers.philips_data_list import PhilipsDataListReader
from miox.readers.philips_dicom_mrs import PhilipsDicomMrs

OSPREY = "osprey/exampledata/sdat"
HYPER = "spec2nii_test_data/philips/hyper"
ACT = "HBCD_HYPER_r5712_Export_WIP_HYPER_5_2_raw_act.SPAR"
MULTI_FRAME = "spec2nii_test_data/philips/DICOM_enhanced_multi_dynamic/svsWSAntCing_S002/XX_0004"


def _load(path: Path) -> list:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return miox.load(path)


def _public(public_data: Path, name: str) -> Path:
    if not (public_data / name).exists():
        pytest.skip(f"{name} not fetched")
    return public_data / name


#**************************************************************************************************#
#                                     MEGA SDAT edit conditions                                    #
#**************************************************************************************************#
#                                                                                                  #
# Rows of creatine (3.03 ppm) and NAA (2.01 ppm), the NAA of every second row lowered as the       #
# editing pulse lowers it; the reader's rule finds these rows as ON whichever comes first.         #
#                                                                                                  #
#**************************************************************************************************#
HEADER = {"nucleus": "1H", "sample_frequency": 2000.0, "synthesizer_frequency": 127.75e6,
          "scan_id": "MEGA_PRESS_68"}


def _rows(naa: list[float], points: int = 1024) -> np.ndarray:
    """(1, 1, 1, points, rows) as the reader holds SDAT rows, NAA of each row at this height."""
    t = np.arange(points) / HEADER["sample_frequency"]
    hz = {ppm: (ppm - 4.65) * HEADER["synthesizer_frequency"] / 1e6 for ppm in (2.01, 3.03)}
    line = {ppm: np.exp(2j * np.pi * f * t - 8 * t) for ppm, f in hz.items()}
    fids = np.stack([line[3.03] + height * line[2.01] for height in naa], axis=-1)
    return fids.conj().reshape(1, 1, 1, points, -1).astype(np.complex64)


def _conditions(data: np.ndarray, **fields):
    notes: list[str] = []
    reader = PhilipsSparSdatReader()
    got, tags = reader._edit_conditions(data, ("DIM_DYN",), HEADER | fields, Path("scan.SDAT"),
                                        notes)
    return got, tags, notes


def _ratio(note: str) -> float:
    return float(re.search(r"rows is (\d+\.\d+)", note)[1])


@pytest.mark.parametrize(("naa", "on"), [([0.4, 1.0] * 3, 0), ([1.0, 0.4] * 3, 1)])
def test_interleaved_rows_are_split_with_the_lower_naa_as_on(naa, on):
    data = _rows(naa)
    got, tags, notes = _conditions(data)
    assert got.shape == (1, 1, 1, 1024, 3, 2)
    assert [tag[0] for tag in tags] == ["DIM_DYN", "DIM_EDIT"]
    assert tags[1][2] == {"EditCondition": ["ON", "OFF"]}
    np.testing.assert_array_equal(got[..., 0], data[..., on::2])
    np.testing.assert_array_equal(got[..., 1], data[..., 1 - on::2])
    assert len(notes) == 1 and "NAA" in notes[0]
    assert _ratio(notes[0]) == pytest.approx(0.4 if on == 0 else 2.5, rel=0.03)
    assert f"ON is the {('even', 'odd')[on]} rows" in notes[0]


def test_rows_that_do_not_differ_stay_dynamics_with_a_note():
    data = _rows([1.0, 0.9] * 3)  # 1.11: within 0.8 to 1.25
    got, tags, notes = _conditions(data)
    assert got is data and tags == ("DIM_DYN",)
    assert len(notes) == 1 and "could not be told apart" in notes[0]
    assert _ratio(notes[0]) == pytest.approx(1 / 0.9, rel=0.03)


def test_only_edited_proton_scans_with_an_even_number_of_rows_are_split():
    for data, fields in ((_rows([0.4, 1.0] * 3), {"scan_id": "PRESS_35"}),
                         (_rows([0.4, 1.0] * 3), {"nucleus": "31P"}),
                         (_rows([0.4, 1.0, 0.4]), {})):
        got, tags, notes = _conditions(data, **fields)
        assert got is data and tags == ("DIM_DYN",) and notes == []
    got, _, _ = _conditions(_rows([0.4, 1.0] * 3), scan_id="GABA PAR 68")
    assert got.shape[4:] == (3, 2)


@pytest.mark.parametrize(("subject", "ratio"), [("sub-01", "3.27"), ("sub-02", "3.81")])
def test_public_mega_sdat_is_split_off_first(public_data, subject, ratio):
    folder = f"{OSPREY}/MEGA/{subject}/ses-01/mrs/{subject}_ses-01_megapress"
    sdat = _public(public_data, f"{folder}/{subject}_megapress_act.sdat")
    [d] = _load(sdat)
    rows = PhilipsSparSdatReader.read_sdat(sdat, 2048, 320).conj()
    assert d.data.shape == (1, 1, 1, 2048, 160, 2)
    assert d.dim_tags == ("DIM_DYN", "DIM_EDIT", None)
    assert d.dim_info[6]["header"] == {"EditCondition": ["ON", "OFF"]}
    np.testing.assert_array_equal(d.data[0, 0, 0, :, :, 0], rows[:, 1::2])  # ON: the odd rows
    np.testing.assert_array_equal(d.data[0, 0, 0, :, :, 1], rows[:, 0::2])
    assert any(f"is {ratio}; ON is the odd rows" in note for note in d.provenance.notes)


@pytest.mark.parametrize(("name", "rows", "note"), [
    (f"{OSPREY}/MEGA/sub-01/ses-01/mrs/sub-01_ses-01_megapress-ref/sub-01_megapress_ref.sdat",
     8, True),  # the edited scan's water references
    ("spec2nii_test_data/philips/spar_sdat_anon/manual_anon.SDAT", 16, True),  # GABA by name
    ("spec2nii_test_data/philips/spar_multi_avg/multi_avg.sdat", 10, False),
    ("spec2nii_test_data/philips/HERCULES_spar_sdat/HERCULES_Example_noID.sdat", 320, False),
])
def test_public_sdat_without_edit_conditions_in_its_rows_is_unchanged(public_data, name, rows,
                                                                      note):
    sdat = _public(public_data, name)
    [d] = _load(sdat)
    assert d.data.shape[4:] == (rows,) and d.dim_tags == ("DIM_DYN", None, None)
    assert any("could not be told apart" in n for n in d.provenance.notes) == note


#**************************************************************************************************#
#                                            data/list                                             #
#**************************************************************************************************#
def _hyper(public_data: Path, folder: Path, stem: str = "raw_226") -> Path:
    """Links to the public HYPER data/list in a new folder; the .data's path."""
    source = _public(public_data, HYPER)
    if not (source / "raw_226.data").exists():
        pytest.skip("HYPER .data not fetched")
    folder.mkdir(parents=True)
    for suffix in (".data", ".list"):
        (folder / f"{stem}{suffix}").symlink_to(source / f"raw_226{suffix}")
    return folder / f"{stem}.data"


def test_data_list_gives_the_scan_first_and_the_noise_after(public_data, tmp_path):
    data = _hyper(public_data, tmp_path / "raw")
    assert [d.name for d in _load(data)] == [
        "raw_226_hyper_short_te", "raw_226_hyper_edited", "raw_226_hyper_water_ref",
        "raw_226_NOI"]


def _mega_list(folder: Path, zeroed: int | None = None, absent: int | None = None) -> Path:
    """A data/list of six transients (extr1) of two coils, even ones ON (extr2 1), every readout
    the value 1 + extr1 + 10 x coil; one transient all zero, or not in the .list."""
    values, lines, offset = [], [], 0
    for extr1 in range(6):
        for coil in range(2):
            if extr1 == absent:
                continue
            value = 0 if extr1 == zeroed else 1 + extr1 + 10 * coil
            values.append(np.full(8, value, "<f4"))
            lines.append(f"  STD  0  0  0  0  0  {coil}  {extr1}  {1 - extr1 % 2}  0  0  0  0  1"
                         f"  0  0  0  0  0  32  {offset}")
            offset += 32
    folder.mkdir()
    (folder / "raw_001.list").write_text(
        "# === DATA DESCRIPTION FILE ===\n" + "\n".join(lines) + "\n# END OF DATA\n")
    (folder / "raw_001.data").write_bytes(np.concatenate(values).tobytes())
    return folder / "raw_001.data"


@pytest.mark.parametrize("missing", ["zeroed", "absent"])
def test_a_missing_transient_takes_its_pair_out_and_no_other(tmp_path, missing):
    [d] = _load(_mega_list(tmp_path / "raw", **{missing: 2}))
    assert d.data.shape == (1, 1, 1, 4, 2, 2, 2)  # points, coils, pairs, conditions
    assert d.dim_tags == ("DIM_COIL", "DIM_DYN", "DIM_EDIT")
    values = np.asarray(d.data)[0, 0, 0, 0, 0].real  # first coil: (pairs, conditions)
    np.testing.assert_array_equal(values, [[1, 2], [5, 6]])  # transients (0, 1) and (4, 5)
    assert any("transients 3 (extr1) left out" in note for note in d.provenance.notes)


def test_edit_pairs_do_not_count_a_coil_without_data():
    data = np.zeros((1, 1, 1, 4, 2, 4, 2), np.complex64)
    for extr1 in range(4):
        data[..., 0, extr1, 1 - extr1 % 2] = 1 + extr1
    tags = ("DIM_COIL", ("DIM_USER_0", "data/list dim extr1", None),
            ("DIM_USER_1", "data/list dim extr2", None))
    notes: list[str] = []
    pairs, tags = PhilipsDataListReader._edit_pairs(data, tags, [0, 1, 2, 3], notes)
    assert pairs.shape == (1, 1, 1, 4, 2, 2, 2) and tags[2][0] == "DIM_EDIT" and notes == []


def test_data_list_does_not_take_one_of_several_spars_of_a_folder_beside(public_data, tmp_path):
    """Two exports of scan 5 in the folder beside the data/list, one with another echo time."""
    data = _hyper(public_data, tmp_path / "raw", stem="raw_5")
    text = (public_data / HYPER / ACT).read_text()
    assert "\necho_time : 80\n" in text
    (tmp_path / "spar").mkdir()
    (tmp_path / "spar" / "A_5_2_raw_act.SPAR").write_text(text)
    one = _load(data)
    assert all(d.meta["EchoTime"] > 0 for d in one if "water_ref" not in d.name)
    assert one[0].meta["OriginalFile"][2:] == ["A_5_2_raw_act.SPAR"]
    (tmp_path / "spar" / "B_5_3_raw_act.SPAR").write_text(
        text.replace("\necho_time : 80\n", "\necho_time : 144\n"))
    (tmp_path / "spar" / "C_6_2_raw_act.SPAR").write_text(text)  # another scan number
    for d in _load(data):
        assert d.dwelltime == one[0].dwelltime
        assert d.meta["OriginalFile"][2:] == ["A_5_2_raw_act.SPAR", "B_5_3_raw_act.SPAR"]
        note = next(n for n in d.provenance.notes if "several SPAR" in n)
        assert "EchoTime" in note
        assert "EchoTime" not in d.meta or "hyper" in d.name  # HYPER's own echo times


def test_data_list_takes_none_of_the_dicoms_of_several_series(public_data, tmp_path):
    data = _hyper(public_data, tmp_path / "raw")
    ds = pydicom.dcmread(public_data / HYPER / "converted_dcm.dcm")
    ds.save_as(tmp_path / "raw" / "a.dcm")
    one = _load(data)
    assert one[0].dwelltime is not None and one[0].meta["OriginalFile"][2:] == ["a.dcm"]
    ds.SOPInstanceUID = ds.file_meta.MediaStorageSOPInstanceUID = generate_uid()
    ds.save_as(tmp_path / "raw" / "b.dcm")  # a second file of the series
    assert _load(data)[0].meta["OriginalFile"][2:] == ["a.dcm"]
    ds.SeriesInstanceUID = generate_uid()
    ds.save_as(tmp_path / "raw" / "b.dcm")  # another series
    for d in _load(data):
        assert d.dwelltime is None and d.meta["OriginalFile"] == ["raw_226.data", "raw_226.list"]
        assert any("DICOMs of 2 series" in note for note in d.provenance.notes)


#**************************************************************************************************#
#                                              DICOM                                               #
#**************************************************************************************************#
def test_enhanced_echo_time_is_read_from_the_shared_groups(public_data, tmp_path):
    source = _public(public_data, MULTI_FRAME)
    expected = _load(source)[0].meta["EchoTime"]
    ds = pydicom.dcmread(source)
    shared = ds.SharedFunctionalGroupsSequence[0]
    assert "MREchoSequence" not in shared
    shared.MREchoSequence = ds.PerFrameFunctionalGroupsSequence[0].MREchoSequence
    for frame in ds.PerFrameFunctionalGroupsSequence:
        del frame.MREchoSequence
    ds.save_as(tmp_path / "shared.dcm")
    d = _load(tmp_path / "shared.dcm")[0]
    assert d.meta["EchoTime"] == expected > 0
    assert d.meta.fields["EchoTime"].startswith("dicom/SharedFunctionalGroupsSequence/0/")


def test_files_of_multi_frame_series_follow_along_one_dim_dyn(public_data, tmp_path):
    source = _public(public_data, MULTI_FRAME)
    ds = pydicom.dcmread(source)
    ds.save_as(tmp_path / "a.dcm")
    spectra = np.frombuffer(ds.SpectroscopyData, "<f4") * 2
    ds.SpectroscopyData = spectra.astype("<f4").tobytes()
    ds.save_as(tmp_path / "b.dcm")
    philips = PhilipsDicomMrs()
    single = philips.read([tmp_path / "a.dcm"])
    stacked = philips.read([tmp_path / "a.dcm", tmp_path / "b.dcm"])
    assert [s.name for s in stacked] == [s.name for s in single]
    for one, both in zip(single, stacked, strict=True):
        frames = one.data.shape[4]
        assert one.tags == ("DIM_DYN",) and both.tags == ("DIM_DYN",)
        assert both.data.shape == one.data.shape[:4] + (2 * frames,)
        np.testing.assert_array_equal(both.data[..., :frames], one.data)
        np.testing.assert_array_equal(both.data[..., frames:], 2 * one.data)
        assert both.values["OriginalFile"][0] == ["a.dcm", "b.dcm"]
