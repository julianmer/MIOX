####################################################################################################
#                                   test_review_philips_uih.py                                     #
####################################################################################################
#                                                                                                  #
# Authors: J. P. Merkofer (j.p.merkofer@tue.nl)                                                    #
#                                                                                                  #
# Created: 02/12/26                                                                                #
#                                                                                                  #
# Purpose: Edge cases of the Philips and UIH spectroscopy readers on synthetic and edited public   #
#          files: the SPAR of a data/list, vectors that share their counters, truncated .data,     #
#          HYPER water references, the file order of DICOM series, gzipped series files,           #
#          enhanced CSI series, reference frames, classic spectra of several rows, edited SDAT     #
#          with all-zero rows, UIH files without optional elements and BIDS sidecars that name     #
#          only some dimensions.                                                                   #
#                                                                                                  #
####################################################################################################


#*************#
#   imports   #
#*************#
from __future__ import annotations

import gzip
import json
import shutil
import warnings
from pathlib import Path

import nibabel as nib
import numpy as np
import pydicom
import pytest

# own
import miox
from miox.readers.base import ReaderError
from miox.readers.philips_list_raw import PhilipsListRaw
from miox.readers.philips_spar_sdat import PhilipsSparSdatReader

HYPER = "spec2nii_test_data/philips/hyper"
ACT = "HBCD_HYPER_r5712_Export_WIP_HYPER_5_2_raw_act.SPAR"
PHILIPS_SVS = "spec2nii_test_data/philips/DICOM/SV_phantom_center/IM-0018-0002-0001.dcm"
PHILIPS_CSI = "nema_wg16/Philips/Philips MR Spectroscopy/DICOM/XX_0020"
PHILIPS_CLASSIC = "spec2nii_test_data/philips/spar_dcm_orientation_tests/classic/XX_0179"
UIH_SVS = "spec2nii_test_data/UIH/mrs_data/dicom/svs_press_te144_SVS_801/00000001.dcm"
MEGA = "osprey/exampledata/sdat/MEGA/sub-01/ses-01/mrs/sub-01_ses-01_megapress/sub-01_megapress_act"
SIDECAR = "dcm_qa_spec/Ref/svs_se_30"


def _load(path: Path) -> list:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return miox.load(path)


def _public(public_data: Path, name: str) -> Path:
    if not (public_data / name).exists():
        pytest.skip(f"{name} not fetched")
    return public_data / name


#**************************************************************************************************#
#                                            data/list                                             #
#**************************************************************************************************#
def _data_list(folder: Path, vectors: list[dict], head: str = "", cut: int = 0) -> Path:
    """A data/list of ``vectors`` (the columns each sets, the others 0, sign 1), each of four
    complex points of the value 1 + its index; ``cut`` bytes short of what the .list addresses."""
    lines, blobs = [], []
    for index, columns in enumerate(vectors):
        row = dict.fromkeys(PhilipsListRaw.COLUMNS[1:-2], 0) | {"sign": 1} | columns
        lines.append("  ".join(["", columns.get("typ", "STD")]
                               + [str(row[c]) for c in PhilipsListRaw.COLUMNS[1:-2]]
                               + ["32", str(32 * index)]))
        blobs.append(np.full(8, 1 + index, "<f4"))
    folder.mkdir()
    (folder / "raw_001.list").write_text(
        "# === DATA DESCRIPTION FILE ===\n" + head + "\n".join(lines) + "\n# END OF DATA\n")
    blob = np.concatenate(blobs).tobytes()
    (folder / "raw_001.data").write_bytes(blob[: len(blob) - cut])
    return folder / "raw_001.data"


def _hyper(public_data: Path, folder: Path, stem: str, spars: dict[str, str]) -> Path:
    """Links to the public HYPER data/list named ``stem`` in a new folder, with SPARs of the
    given names and texts beside them; the .data's path."""
    source = _public(public_data, HYPER)
    if not (source / "raw_226.data").exists():
        pytest.skip("HYPER .data not fetched")
    folder.mkdir()
    for suffix in (".data", ".list"):
        (folder / f"{stem}{suffix}").symlink_to(source / f"raw_226{suffix}")
    for name, text in spars.items():
        (folder / name).write_text(text)
    return folder / f"{stem}.data"


def test_data_list_spar_of_another_scan_does_not_unseat_the_scans_own(public_data, tmp_path):
    """raw_5 beside its own SPAR and one of scan 6 with another dwell time: its own is taken."""
    text = (_public(public_data, HYPER) / ACT).read_text()
    assert "\nsample_frequency : 2000\n" in text
    other = text.replace("\nsample_frequency : 2000\n", "\nsample_frequency : 5000\n")
    data = _hyper(public_data, tmp_path / "raw", "raw_5",
                  {"A_5_2_raw_act.SPAR": text, "C_6_2_raw_act.SPAR": other})
    for d in _load(data):
        assert d.dwelltime == 0.0005 and d.meta["OriginalFile"][2:] == ["A_5_2_raw_act.SPAR"]


def test_data_list_spar_without_frequency_does_not_refuse_the_file(public_data, tmp_path):
    text = (_public(public_data, HYPER) / ACT).read_text()
    broken = "\n".join(line for line in text.splitlines()
                       if not line.startswith("synthesizer_frequency"))
    assert broken != text
    data = _hyper(public_data, tmp_path / "raw", "raw_226",
                  {ACT: text, "notes_7_2_raw_act.SPAR": broken})
    got = _load(data)
    assert got[0].meta["OriginalFile"][2:] == [ACT] and got[0].dwelltime == 0.0005
    assert any("notes_7_2_raw_act.SPAR" in note for note in got[0].provenance.notes)


def test_data_list_vectors_told_apart_by_another_column_keep_each(tmp_path):
    """Three transients that differ only in rf: rf becomes a counter."""
    [d] = _load(_data_list(tmp_path / "raw", [{"rf": rf} for rf in range(3)]))
    assert d.data.shape == (1, 1, 1, 4, 3) and d.dim_tags[0] == "DIM_USER_0"
    assert d.dim_info[5]["info"] == "data/list dim rf"
    np.testing.assert_array_equal(np.asarray(d.data)[0, 0, 0, 0].real, [1, 2, 3])


def test_data_list_vectors_that_share_everything_are_refused(tmp_path):
    vectors = [{"extr1": 0}, {"extr1": 1}, {"extr1": 1}]
    with pytest.raises(ReaderError, match=r"share every counter.*extr1 1"):
        _load(_data_list(tmp_path / "raw", vectors))


def test_truncated_data_names_its_size(tmp_path):
    data = _data_list(tmp_path / "raw", [{"extr1": n} for n in range(3)], cut=8)
    with pytest.raises(ReaderError, match="raw_001.data holds 88 bytes, the .list addresses 96"):
        _load(data)


def test_no_voxel_affine_is_not_shared(tmp_path):
    [d] = _load(_data_list(tmp_path / "raw", [{"extr1": n} for n in range(2)]))
    assert not np.shares_memory(d.affine, PhilipsSparSdatReader.NO_VOXEL)
    assert not np.shares_memory(PhilipsSparSdatReader.voxel({}), PhilipsSparSdatReader.NO_VOXEL)


def test_hyper_water_references_are_not_water_suppressed(public_data, tmp_path):
    text = (_public(public_data, HYPER) / ACT).read_text()
    data = _hyper(public_data, tmp_path / "raw", "raw_226", {ACT: text})
    ref = next(d for d in _load(data) if d.name == "raw_226_hyper_water_ref")
    assert ref.meta["WaterSuppressed"] is False


def test_hyper_of_one_coil_has_no_coil_dimension(tmp_path):
    head = "# Scan name   : RawExp - HYPER\n"
    data = _data_list(tmp_path / "raw", [{"extr1": n} for n in range(36)], head)
    short = next(d for d in _load(data) if d.name == "raw_001_hyper_short_te")
    assert short.data.shape == (1, 1, 1, 4, 32) and short.dim_tags == ("DIM_DYN", None, None)


def test_list_raw_readouts_of_equal_counters_stay_apart(tmp_path):
    """Two imaging readouts of two coils each with the same counters."""
    head = ".    0    0    0  kx_range                           :    -2      1\n"
    [d] = _load(_data_list(tmp_path / "raw", [{"chan": c} for c in (0, 1, 0, 1)], head))
    assert d.data.shape == (2, 2, 4)
    np.testing.assert_array_equal(np.asarray(d.data)[:, :, 0].real, [[1, 2], [3, 4]])


def test_list_raw_truncated_data_names_its_size(tmp_path):
    head = ".    0    0    0  kx_range                           :    -2      1\n"
    data = _data_list(tmp_path / "raw", [{"chan": c} for c in (0, 1, 0, 1)], head, cut=8)
    with pytest.raises(ReaderError, match="raw_001.data holds 120 bytes, the .list addresses 128"):
        _load(data)


#**************************************************************************************************#
#                                          DICOM series                                            #
#**************************************************************************************************#
def _copy(source: Path, target: Path, instance: int | None = None, scale: float = 1.0,
          change=None) -> pydicom.Dataset:
    """``source`` saved as ``target`` with another InstanceNumber, its spectrum scaled."""
    ds = pydicom.dcmread(source, force=True)
    if scale != 1.0:
        tag = (0x5600, 0x0020)
        ds[tag].value = (np.frombuffer(ds[tag].value, "<f4") * scale).astype("<f4").tobytes()
    if instance is not None:
        ds.InstanceNumber = instance
        ds.SOPInstanceUID = f"{ds.SOPInstanceUID}.{instance}"
    if change is not None:
        change(ds)
    target.parent.mkdir(exist_ok=True)
    ds.save_as(target)
    return ds


@pytest.mark.parametrize("name", [PHILIPS_SVS, UIH_SVS])
def test_series_files_follow_their_instance_numbers(public_data, tmp_path, name):
    source = _public(public_data, name)
    _copy(source, tmp_path / "s" / "IM_2.dcm", 2)
    _copy(source, tmp_path / "s" / "IM_10.dcm", 10, scale=1000.0)
    first = _load(tmp_path / "s")[0]
    if "DIM_DYN" in first.dim_tags:  # Philips: the files stacked
        assert first.meta["OriginalFile"] == ["IM_2.dcm", "IM_10.dcm"]
        amplitude = np.abs(np.asarray(first.data)[0, 0, 0]).sum(axis=0)
        assert amplitude[0] < amplitude[-1]
    else:  # UIH: kept file by file
        assert first.meta["OriginalFile"] == ["IM_2.dcm"]


def test_series_folder_reads_gzipped_and_preamble_less_files(public_data, tmp_path):
    source = _public(public_data, UIH_SVS)
    folder = tmp_path / "gz"
    folder.mkdir()
    (folder / "00000001.dcm.gz").write_bytes(gzip.compress(source.read_bytes()))
    assert [d.meta["OriginalFile"] for d in _load(folder)] == [["00000001.dcm.gz"]] * 2
    _copy(source, tmp_path / "bare" / "a.dcm", 1)
    _copy(source, tmp_path / "bare" / "full.dcm", 2)
    (tmp_path / "bare" / "b.dcm").write_bytes((tmp_path / "bare" / "full.dcm").read_bytes()[132:])
    (tmp_path / "bare" / "full.dcm").unlink()
    files = {name for d in _load(tmp_path / "bare") for name in d.meta["OriginalFile"]}
    assert files == {"a.dcm", "b.dcm"}


def test_enhanced_csi_series_stacks_its_files(public_data, tmp_path):
    source = _public(public_data, PHILIPS_CSI)
    _copy(source, tmp_path / "s" / "a.dcm")
    _copy(source, tmp_path / "s" / "b.dcm", 99)
    one = _load(source)[0]
    both = _load(tmp_path / "s")[0]
    assert both.meta["OriginalFile"] == ["a.dcm", "b.dcm"]
    frames = one.data.shape[4] if one.data.ndim > 4 else 1
    assert both.data.shape == one.data.shape[:4] + (2 * frames,)
    assert "DIM_DYN" in both.dim_tags


def _single(ds: pydicom.Dataset, reference: bool) -> None:
    """The file cut to its first frame, flagged as reference or not."""
    points = int(ds.SpectroscopyAcquisitionDataColumns)
    ds.SpectroscopyData = ds.SpectroscopyData[: 8 * points]
    ds.NumberOfFrames = 1
    ds[0x2005, 0x140F].value = ds[0x2005, 0x140F].value[:1]
    ds[0x2005, 0x140F].value[0][0x2005, 0x1304].value = int(reference)
    ds[0x0018, 0x9199].value = "NO"


@pytest.mark.parametrize("instances", [(1, 2), (2, 1)])
def test_reference_stacks_over_the_files_that_have_one(public_data, tmp_path, instances):
    """File a holds a scan and a reference frame, file b a scan frame alone, in either order."""
    source = _public(public_data, PHILIPS_SVS)
    _copy(source, tmp_path / "s" / "a.dcm", instances[0])
    _copy(source, tmp_path / "s" / "b.dcm", instances[1],
          change=lambda ds: _single(ds, reference=False))
    got = {d.name: d for d in _load(tmp_path / "s")}
    main = next(d for name, d in got.items() if not name.endswith("_ref"))
    ref = next(d for name, d in got.items() if name.endswith("_ref"))
    assert main.data.shape == (1, 1, 1, 1024, 2) and main.meta["WaterSuppressed"] is True
    assert ref.data.shape == (1, 1, 1, 1024) and ref.meta["OriginalFile"] == ["a.dcm"]
    assert ref.meta["WaterSuppressed"] is False
    assert any("b.dcm" in note for note in ref.provenance.notes)


@pytest.mark.parametrize("frames", [1, 2])
def test_a_file_of_reference_frames_gives_no_scan(public_data, tmp_path, frames):
    def flag(ds):
        if frames == 1:
            _single(ds, reference=True)
        for item in ds[0x2005, 0x140F].value:
            item[0x2005, 0x1304].value = 1

    _copy(_public(public_data, PHILIPS_SVS), tmp_path / "a.dcm", change=flag)
    [ref] = _load(tmp_path / "a.dcm")
    assert ref.name.endswith("_ref") and ref.meta["WaterSuppressed"] is False
    assert ref.data.shape == (1, 1, 1, 1024) + ((frames,) if frames > 1 else ())


@pytest.mark.parametrize("factor", [2, 1.5])
def test_classic_spectrum_longer_than_stated(public_data, tmp_path, factor):
    source = _public(public_data, PHILIPS_CLASSIC)
    [one] = _load(source)

    def longer(ds):
        value = ds[0x2005, 0x1270].value
        ds[0x2005, 0x1270].value = value + value[: int(len(value) * (factor - 1))]

    _copy(source, tmp_path / "a.dcm", change=longer)
    [d] = _load(tmp_path / "a.dcm")
    if factor == 2:
        assert d.data.shape == one.data.shape + (2,) and d.dim_tags[0] == "DIM_DYN"
        np.testing.assert_array_equal(np.asarray(d.data)[..., 0], one.data)
    else:
        np.testing.assert_array_equal(d.data, one.data)
    assert any("(2005,1270)" in note for note in d.provenance.notes)


def test_no_localisation_slabs_names_the_file(public_data, tmp_path):
    _copy(_public(public_data, PHILIPS_SVS), tmp_path / "a.dcm",
          change=lambda ds: ds.__delitem__("VolumeLocalizationSequence"))
    with pytest.raises(ReaderError, match="a.dcm: no localisation slabs"):
        _load(tmp_path / "a.dcm")


@pytest.mark.parametrize("element", [(0x0065, 0xFF07), (0x0065, 0xFF06), "InstitutionAddress",
                                     "DeviceSerialNumber", "FlipAngle", "SeriesDescription"])
def test_uih_file_without_an_optional_element(public_data, tmp_path, element):
    _copy(_public(public_data, UIH_SVS), tmp_path / "a.dcm",
          change=lambda ds: ds.__delitem__(element))
    got = _load(tmp_path / "a.dcm")
    if element == (0x0065, 0xFF07):
        assert not any(d.name.endswith("_wref") for d in got)
    if element == (0x0065, 0xFF06):
        assert any("(0065,FF06)" in note for note in got[0].provenance.notes)
    keys = {"InstitutionAddress": "InstitutionAddress", "FlipAngle": "ExcitationFlipAngle",
            "DeviceSerialNumber": "DeviceSerialNumber"}
    if element in keys:
        assert keys[element] not in got[0].meta


#**************************************************************************************************#
#                                            SPAR/SDAT                                             #
#**************************************************************************************************#
@pytest.mark.parametrize("zeroed", [[10], [10, 100]])
def test_edited_sdat_pairs_rows_by_their_place_in_the_file(public_data, tmp_path, zeroed):
    """All-zero rows take their pair out and leave the others as they are."""
    source = _public(public_data, MEGA + ".sdat")
    header = PhilipsSparSdatReader.read_spar(source.with_suffix(".spar"))
    samples = int(header["samples"])
    raw = bytearray(source.read_bytes())
    for row in zeroed:
        raw[8 * samples * row: 8 * samples * (row + 1)] = bytes(8 * samples)
    shutil.copy(source.with_suffix(".spar"), tmp_path / "a_act.spar")
    (tmp_path / "a_act.sdat").write_bytes(raw)
    [whole] = _load(source)
    [d] = _load(tmp_path / "a_act.sdat")
    assert whole.dim_tags[:2] == d.dim_tags[:2] == ("DIM_DYN", "DIM_EDIT")
    kept = np.delete(np.asarray(whole.data), [row // 2 for row in zeroed], axis=4)
    np.testing.assert_array_equal(d.data, kept)


#**************************************************************************************************#
#                                          BIDS sidecar                                            #
#**************************************************************************************************#
def _sidecar(public_data: Path, folder: Path, shape: tuple | None, change: dict,
             drop: tuple = ()) -> Path:
    source = _public(public_data, SIDECAR + ".nii")
    img = nib.load(source)
    sidecar = json.loads(source.with_suffix(".json").read_text())
    sidecar = {k: v for k, v in sidecar.items() if k not in drop} | change
    data = np.asanyarray(img.dataobj)
    folder.mkdir()
    nib.save(nib.Nifti1Image(data.reshape(shape or data.shape), img.affine, img.header),
             folder / "x.nii")
    (folder / "x.json").write_text(json.dumps(sidecar))
    return folder / "x.nii"


def test_sidecar_naming_only_dim_6_keeps_it_on_dim_6(public_data, tmp_path):
    path = _sidecar(public_data, tmp_path / "s", (1, 1, 1, 1024, 8, 8), {"dim_6": "DIM_DYN"},
                    drop=("dim_5",))
    assert _load(path)[0].dim_tags == ("DIM_COIL", "DIM_DYN", None)


def test_sidecar_naming_no_dimension(public_data, tmp_path):
    path = _sidecar(public_data, tmp_path / "s", None, {}, drop=("dim_5",))
    assert _load(path)[0].dim_tags == ("DIM_COIL", None, None)


def test_sidecar_spectral_width_zero_is_no_value(public_data, tmp_path):
    path = _sidecar(public_data, tmp_path / "s", None, {"SpectralWidth": 0})
    assert _load(path)[0].dwelltime == pytest.approx(0.0005)
