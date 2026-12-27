####################################################################################################
#                                   test_spec2nii_reference.py                                     #
####################################################################################################
#                                                                                                  #
# Authors: J. P. Merkofer (j.p.merkofer@tue.nl)                                                    #
#                                                                                                  #
# Created: 16/11/26                                                                                #
#                                                                                                  #
# Purpose: Formats MIOX converts itself, checked against spec2nii's conversion of the same files:  #
#          data, affine, dimension tags, dwell time and keys equal, apart from the differences     #
#          named here (each one a spec2nii defect MIOX corrects); in every format an empty text    #
#          spec2nii writes is no value in MIOX.                                                    #
#                                                                                                  #
####################################################################################################


#*************#
#   imports   #
#*************#
from __future__ import annotations

import argparse
import contextlib
import ctypes
import io
import re
import struct
import warnings
from pathlib import Path

import numpy as np
import pydicom
import pytest
from mapvbvd import mapVBVD

# own
import miox
from miox import Format, Sniffer
from miox.readers import ge_rdb_fields
from miox.readers.base import ReaderError
from miox.readers.bruker import BrukerReader
from miox.readers.ge_pfile_mrs import GePfileMrs
from miox.readers.ge_rdb import GeRdbHeader
from miox.readers.philips_data_list import PhilipsDataListReader
from miox.readers.philips_dicom_mrs import PhilipsDicomMrs
from miox.readers.philips_list_raw import PhilipsListRaw
from miox.readers.philips_spar_sdat import PhilipsSparSdatReader
from miox.readers.siemens_dicom_mrs import SiemensDicomMrs
from miox.readers.siemens_twix import SiemensTwixReader, TwixCsi
from miox.readers.uih_dicom_mrs import UihDicomMrs
from tests.conftest import SUBSET

with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    from spec2nii.bruker import read_bruker
    from spec2nii.GE import ge_pfile
    from spec2nii.GE.ge_hdr_fields import get_pfile_hdr_fields
    from spec2nii.GE.ge_read_pfile import Pfile
    from spec2nii.jmrui import jmrui_format
    from spec2nii.Philips import philips, philips_data_list, philips_dcm
    from spec2nii.Siemens.dicomfunctions import multi_file_dicom as siemens_multi_file_dicom
    from spec2nii.Siemens.rda import convert_rda
    from spec2nii.Siemens.twixfunctions import process_twix
    from spec2nii.spec2nii import remove_zero_higher_dim_indices
    from spec2nii.uih import multi_file_dicom as uih_multi_file_dicom
    from spec2nii.varian_importer import read_varian

KEYS = ("EchoTime", "RepetitionTime", "SpectrometerFrequency", "ResonantNucleus", "TxOffset",
        "ProtocolName", "SoftwareVersions", "PatientName", "PatientDoB", "Manufacturer",
        "EditPulse", "WaterSuppressed", "kSpace", "OriginalFile")
HYPER_REF_SHORT_TE = "_hyper_ref_short_te"  # spec2nii writes 80 ms on it; the block is 35 ms


def _stated(reference):
    """spec2nii's value as MIOX states it: an empty text is no value."""
    return None if isinstance(reference, str) and not reference.strip() else reference


def _pairs(root: Path) -> list[Path]:
    return sorted(p for p in root.rglob("*") if p.suffix.lower() == ".sdat"
                  and not p.name.startswith("._") and ".git" not in p.parts
                  and any(q.exists() for q in (p.with_suffix(".SPAR"), p.with_suffix(".spar"))))


def _spec2nii(sdat: Path) -> list:
    """spec2nii's conversion as its command line runs it, given MIOX's parse of the SPAR (spec2nii's
    own fails on indented comments and placeholder values)."""
    spar = next(q for q in (sdat.with_suffix(".SPAR"), sdat.with_suffix(".spar")) if q.exists())
    original = philips.read_spar
    philips.read_spar = lambda path: {"spectrum_inversion_time": 0,
                                      **PhilipsSparSdatReader.read_spar(Path(path))}
    try:
        with contextlib.redirect_stdout(io.StringIO()), warnings.catch_warnings():
            warnings.simplefilter("ignore")
            images, _ = philips.read_sdat_spar_pair(sdat, spar, None, [None, None, None])
    finally:
        philips.read_spar = original
    return [remove_zero_higher_dim_indices(image, remove=True)[0] for image in images]


def _compare(sdat: Path) -> None:
    header = PhilipsSparSdatReader.read_spar(next(
        q for q in (sdat.with_suffix(".SPAR"), sdat.with_suffix(".spar")) if q.exists()))
    if header.get("phase_encoding_enable") == "yes":
        pytest.skip("spectroscopic imaging: MIOX puts the rows on their grid, spec2nii does not")
    try:
        expected = _spec2nii(sdat)
    except ValueError as e:
        pytest.skip(f"spec2nii cannot convert it: {e}")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        got = miox.load(sdat)
    assert len(got) == len(expected)
    for image, d in zip(expected, got, strict=True):
        reference = np.asarray(image[:]).conj()  # image[:] conjugates
        if "DIM_EDIT" in d.dim_tags and "DIM_EDIT" not in image.dim_tags:
            # MIOX finds the edit conditions of interleaved rows in the data; spec2nii keeps rows
            assert list(d.dim_tags) == ["DIM_DYN", "DIM_EDIT", None]
            assert list(image.dim_tags) == ["DIM_DYN", None, None]
            on = 0 if np.array_equal(d.data[..., 0], reference[..., 0::2]) else 1
            np.testing.assert_array_equal(d.data[..., 0], reference[..., on::2])
            np.testing.assert_array_equal(d.data[..., 1], reference[..., 1 - on::2])
        else:
            np.testing.assert_array_equal(d.data, reference)
            assert list(d.dim_tags) == list(image.dim_tags)
        np.testing.assert_allclose(d.affine, image.getAffine("voxel", "world"), atol=1e-9)
        assert d.dwelltime == pytest.approx(image.dwelltime, abs=1e-12)
        header_ext = image.hdr_ext.to_dict()
        for key in KEYS:
            if key == "EchoTime" and d.name.endswith(HYPER_REF_SHORT_TE):
                assert d.meta[key] == PhilipsSparSdatReader.HYPER_SHORT_TE
                continue
            value, reference = d.meta.get(key), header_ext.get(key)
            reference = _stated(reference)
            if isinstance(reference, float):
                assert value == pytest.approx(reference, abs=1e-12), key
            else:
                assert value == reference, key


def test_spar_sdat_equals_spec2nii(public_data):
    pairs = _pairs(public_data)
    if not pairs:
        pytest.skip("no SPAR/SDAT fetched")
    assert 0 <= len(pairs) - _compare_all(pairs) <= 10 < len(pairs)  # 10 of 56 passed over


@pytest.mark.data
def test_private_spar_sdat_equals_spec2nii(private_roots):
    pairs = [sdat for root in private_roots for sdat in _pairs(root)]
    compared = _compare_all(pairs)
    assert len(pairs) - compared <= 14 and compared >= 185  # spectroscopic imaging passed over


def _compare_all(pairs: list[Path], compare=_compare, reasons: list[str] | None = None) -> int:
    """The number of pairs compared; those that cannot be (see _compare) are passed over, their
    reasons added to ``reasons``."""
    compared = 0
    for path in pairs:
        try:
            compare(path)
        except pytest.skip.Exception as e:
            if reasons is not None:
                reasons.append(e.msg)
            continue
        compared += 1
    return compared


#**************************************************************************************************#
#                                            data/list                                             #
#**************************************************************************************************#
#                                                                                                  #
# MIOX reads the data/list by itself; spec2nii needs the scan's SPAR (raw_<n>.data's               #
# <name>_<n>_<m>_raw_act.SPAR in its folder or one beside it, else the folder's one act SPAR) or   #
# DICOM, given here. Compared: the datasets by name, their data and dimension tags; MIOX states no #
# frequency, nucleus or dwell time and has a 10 m voxel. Differences named: the order of the       #
# datasets: MIOX gives the scan first and the noise after, spec2nii the noise first. Edited (MEGA) #
# scans: spec2nii keeps extr1 x extr2, MIOX pairs the transients; checked transient by transient,  #
# ON being the transients the .list puts at extr2 1.                                               #
#                                                                                                  #
#**************************************************************************************************#
MIOX_UNREAD = "MIOX cannot read it"
DATA_LIST_EXPORT = re.compile(r"_(\d+)_\d+_raw_act$", re.IGNORECASE)  # <name>_<scan>_<n>_raw_act


def _data_lists(root: Path) -> list[Path]:
    return sorted(p for p in root.rglob("*") if p.suffix.lower() == ".data"
                  and not p.name.startswith("._") and p.with_suffix(".list").exists())


def _spec2nii_aux(data: Path) -> Path | None:
    """The SPAR spec2nii is given: raw_<n>.data's <name>_<n>_<m>_raw_act.SPAR in its folder or a
    folder beside it, else the one act SPAR of its folder."""
    def spars(folder: Path) -> list[Path]:
        return sorted(p for p in folder.iterdir() if p.suffix.lower() == ".spar"
                      and not p.name.startswith("._"))

    scan = re.fullmatch(r"raw_(\d+)", data.stem, re.IGNORECASE)
    if scan:
        folders = [data.parent] + sorted(p for p in data.parent.parent.iterdir()
                                         if p.is_dir() and p != data.parent)
        for folder in folders:
            own = [p for p in spars(folder) if (m := DATA_LIST_EXPORT.search(p.stem))
                   and int(m[1]) == int(scan[1])]
            if len(own) == 1:
                return own[0]
    acts = [p for p in spars(data.parent) if p.stem.lower().endswith("_act")]
    return acts[0] if len(acts) == 1 else None


def _spec2nii_data_list(data: Path, aux: Path) -> dict:
    """spec2nii's conversion by name, as its command line runs it, given MIOX's parse of a SPAR."""
    parse = lambda path: {"spectrum_inversion_time": 0,  # noqa: E731
                          **PhilipsSparSdatReader.read_spar(Path(path))}
    originals = philips.read_spar, philips_data_list.read_spar
    philips.read_spar = philips_data_list.read_spar = parse
    try:
        with contextlib.redirect_stdout(io.StringIO()), warnings.catch_warnings():
            warnings.simplefilter("ignore")
            images, names = philips_data_list.read_data_list_pair(
                data, data.with_suffix(".list"), aux, None)
    finally:
        philips.read_spar, philips_data_list.read_spar = originals
    return {name: remove_zero_higher_dim_indices(image, remove=True)[0]
            for image, name in zip(images, names, strict=True)}


def _compare_data_list(data: Path, aux: Path | None = None) -> None:
    reader = PhilipsDataListReader()
    parsed = reader._list(data.with_suffix(".list"))
    rows = PhilipsListRaw.vectors(parsed["list_vectors"])
    if PhilipsListRaw.imaging(parsed["list_info"], rows):
        pytest.skip("imaging k-space, read as RawData")
    aux = aux or _spec2nii_aux(data)
    if aux is None:
        pytest.skip("no SPAR of the scan: spec2nii needs one")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            got = miox.load(data)
        except ReaderError as e:
            pytest.skip(f"{MIOX_UNREAD}: {e}")
    expected = _spec2nii_data_list(data, aux)
    names = [d.name.removeprefix(f"{data.stem}_") for d in got]
    assert sorted(names) == sorted(expected)
    assert names == sorted(expected, key=lambda name: name == "NOI")  # the noise last
    expected = {name: expected[name] for name in names}
    extr2 = {r["extr1"]: r["extr2"] for r in rows if r["typ"] == "STD" and r["mix"] == 0}
    for d, (name, image) in zip(got, expected.items(), strict=True):
        reference = np.asarray(image[:]).conj()  # image[:] conjugates
        if "DIM_EDIT" in d.dim_tags and not name.startswith("hyper"):
            _compare_edit_pairs(d, reference, extr2)
        else:
            np.testing.assert_array_equal(d.data, reference)
            assert list(d.dim_tags) == list(image.dim_tags)
        assert d.missing == ("SpectrometerFrequency", "ResonantNucleus", "DwellTime")
        np.testing.assert_array_equal(d.affine, np.diag([1e4, 1e4, 1e4, 1.0]))


def _compare_edit_pairs(d, reference: np.ndarray, extr2: dict[int, int]) -> None:
    """MIOX's pairs (ON, OFF) against spec2nii's (x, y, z, points, coils, extr1, extr2 slot): each
    transient is the one of its extr1 whose .list extr2 is 1 (ON) or 0 (OFF), in extr1 order, over
    the pairs spec2nii holds complete in every coil."""
    assert d.dim_tags[:3] == ("DIM_COIL", "DIM_DYN", "DIM_EDIT")
    transients = reference.sum(axis=-1)  # one slot of the two is filled
    present = (np.abs(transients) > 0).any(axis=3).all(axis=(0, 1, 2, 3))  # every coil
    pairs = [j for j in range(transients.shape[-1] // 2) if present[2 * j] and present[2 * j + 1]]
    for condition, value in ((0, 1), (1, 0)):
        indices = [next(i for i in (2 * j, 2 * j + 1) if extr2[i] == value) for j in pairs]
        np.testing.assert_array_equal(np.asarray(d.data)[..., condition],
                                      transients[..., indices])


def test_data_list_equals_spec2nii(public_data):
    files = _data_lists(public_data)
    if not files:
        pytest.skip("no data/list fetched")
    assert len(files) - _compare_all(files, _compare_data_list) <= 1  # the imaging scan


def test_data_list_with_dicom_equals_spec2nii(public_data, tmp_path):
    """The HYPER data/list, spec2nii given the scan's DICOM."""
    folder = public_data / "spec2nii_test_data" / "philips" / "hyper"
    names = ("raw_226.data", "raw_226.list", "converted_dcm.dcm")
    if not all((folder / name).exists() for name in names):
        pytest.skip("spec2nii test data not fetched")
    for name in names:
        (tmp_path / name).symlink_to(folder / name)
    _compare_data_list(tmp_path / "raw_226.data", tmp_path / "converted_dcm.dcm")


@pytest.mark.data
def test_private_data_list_equals_spec2nii(private_roots):
    files, reasons = [data for root in private_roots for data in _data_lists(root)], []
    compared = _compare_all(files, _compare_data_list, reasons)
    assert len(files) - compared <= 7 and compared >= 28
    unread = [reason for reason in reasons if reason.startswith(MIOX_UNREAD)]
    assert len(unread) <= 6  # spectroscopic imaging k-space, which MIOX does not reconstruct
    assert all("spectroscopic imaging k-space" in reason for reason in unread)


#**************************************************************************************************#
#                                          Philips DICOM                                           #
#**************************************************************************************************#
#                                                                                                  #
# Against spec2nii's philips_dicom (multi_file_dicom with its default tag DIM_DYN), one file or    #
# one series of files. Differences named: spec2nii tags a 5th dimension on single spectra, which   #
# have none; classic files: echo time ((2005,1310)) and repetition time in s (spec2nii: ms), the   #
# flip angle from FlipAngle (spec2nii: the repetition time where per-frame groups exist). Files    #
# spec2nii cannot convert (newer software's frame flags, one slab, spectroscopic imaging) are      #
# passed over; the imaging grids are checked against the SPAR/SDAT in test_philips_spectroscopy.   #
#                                                                                                  #
#**************************************************************************************************#
DICOM_KEYS = KEYS + ("ExcitationFlipAngle", "ManufacturersModelName", "DeviceSerialNumber",
                     "InstitutionName", "InstitutionAddress", "SequenceName", "PatientPosition",
                     "PatientWeight", "PatientSex")


def _philips_dicoms(roots: list[Path]) -> list[list[Path]]:
    """Philips spectroscopy DICOM series: [file] each, and the files of a folder that share one
    series as one list."""
    sniffer, series = Sniffer(), {}
    for root in roots:
        for path in sorted(root.rglob("*")):
            if not path.is_file() or path.name.startswith(".") or path.suffix.lower() in (
                    ".spar", ".sdat", ".data", ".list", ".dat", ".nii", ".gz", ".json", ".txt"):
                continue
            with contextlib.suppress(Exception):
                sniff = sniffer.sniff(path)
                if sniff.format == Format.DICOM_MRS and sniff.vendor == "philips":
                    uid = pydicom.dcmread(path, stop_before_pixels=True).SeriesInstanceUID
                    series.setdefault((path.parent, uid), []).append(path)
    singles = [[p] for paths in series.values() for p in paths]
    return singles + [paths for paths in series.values() if len(paths) > 1]


def _compare_philips_dicom(paths: list[Path], tmp_path: Path) -> None:
    try:
        with contextlib.redirect_stdout(io.StringIO()), warnings.catch_warnings():
            warnings.simplefilter("ignore")
            images, names = philips_dcm.multi_file_dicom(paths, None, "DIM_DYN", False)
    except Exception as e:  # noqa: BLE001  any failure of spec2nii's own reading
        pytest.skip(f"spec2nii cannot convert it: {type(e).__name__}")
    expected = [remove_zero_higher_dim_indices(image, remove=True)[0] for image in images]
    if any(np.asarray(image[:]).size == 0 for image in expected):
        pytest.skip("spec2nii's edit split leaves no frames (numeric edit flags)")
    target = paths[0]
    if len(paths) > 1:  # the series alone in a folder
        target = tmp_path / f"series_{abs(hash(tuple(paths)))}"
        target.mkdir()
        for path in paths:
            (target / path.name).symlink_to(path.resolve())
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        got = miox.load(target)
    ds = pydicom.dcmread(paths[0], stop_before_pixels=True)
    classic = ds.file_meta.MediaStorageSOPClassUID != PhilipsDicomMrs.ENHANCED
    datas = [np.asarray(image[:]).conj() for image in expected]  # image[:] conjugates
    items, split = ds.get((0x2005, 0x140F)), False
    if len(expected) == 1 and len(got) == 2 and items is not None and (0x2005, 0x1004) in \
            items.value[0] and (0x2005, 0x1304) not in items.value[0]:
        # newer software flags the water references in (2005,1004); spec2nii keeps them as data
        reference = np.array([int(item[0x2005, 0x1004].value) == 1 for item in items.value])
        datas = [datas[0][..., ~reference], datas[0][..., reference]]
        expected, names, split = expected * 2, [names[0], names[0] + "_ref"], True
    assert [d.name for d in got] == list(names)
    for d, image, data in zip(got, expected, datas, strict=True):
        np.testing.assert_array_equal(d.data, data)
        np.testing.assert_allclose(d.affine, image.getAffine("voxel", "world"), atol=1e-9)
        assert d.dwelltime == pytest.approx(image.dwelltime, abs=1e-12)
        tags = list(image.dim_tags)
        if d.data.ndim == 4:  # spec2nii tags a 5th dimension the data do not have
            tags = [None, None, None]
        assert list(d.dim_tags) == tags, (d.name, d.dim_tags, tags)
        header_ext = image.hdr_ext.to_dict()
        for key in DICOM_KEYS:
            value, reference = d.meta.get(key), header_ext.get(key)
            reference = _stated(reference)
            if classic and key in ("EchoTime", "RepetitionTime") and reference is not None:
                reference = float(reference) * 1e-3
            elif key == "WaterSuppressed" and split and d.name.endswith("_ref"):
                reference = False
            elif classic and key == "ExcitationFlipAngle":
                assert value == float(ds.FlipAngle)
                continue
            if isinstance(reference, float):
                assert value == pytest.approx(reference, abs=1e-12), key
            else:
                assert value == reference, key


def _compare_all_dicoms(series: list[list[Path]], tmp_path: Path) -> int:
    compared = 0
    for paths in series:
        with contextlib.suppress(pytest.skip.Exception):
            _compare_philips_dicom(paths, tmp_path)
            compared += 1
    return compared


def test_philips_dicom_equals_spec2nii(public_data, tmp_path):
    roots = [public_data / name for name in ("spec2nii_test_data", "nema_wg16", "suspect",
                                              "tarquin") if (public_data / name).is_dir()]
    series = _philips_dicoms(roots)
    if not series:
        pytest.skip("no Philips DICOM fetched")
    passed_over = len(series) - _compare_all_dicoms(series, tmp_path)
    assert 0 <= passed_over <= 5 and passed_over < len(series)  # 5 of 104 passed over


@pytest.mark.data
def test_private_philips_dicom_equals_spec2nii(private_roots, tmp_path):
    series = _philips_dicoms(private_roots)
    compared = _compare_all_dicoms(series, tmp_path)
    assert len(series) - compared <= 14 and compared >= 48  # spec2nii cannot convert them


#**************************************************************************************************#
#                                            GE P-file                                             #
#**************************************************************************************************#
#                                                                                                  #
# Against spec2nii's own Pfile and processing (svs or mrsi), every spectroscopy P-file. HBCD PRESS #
# is split by the header's water (user19) and metabolite (user4) counts in MIOX, at 16 / nex in    #
# spec2nii: the frames of both splits, references first, are checked equal. Files spec2nii cannot  #
# read (revisions before 12, protocol names it does not map) are passed over. The header layouts   #
# (ge_rdb_fields) are checked against spec2nii's ctypes structures for every revision it knows,    #
# and the header values of every P-file, spectroscopy or not, against its reading. Differences     #
# named: no InversionTime where the header holds 0 and no PatientSex where none was entered        #
# (spec2nii: 0.0 and "O"), and of two edit conditions the one whose pulse lies lower ON (spec2nii: #
# user20's, also where it is the OFF pulse above water). A psd name stated as a path is read by    #
# its last part; spec2nii, which shortens only a path ending in gaba, is given that part (FID-A's  #
# MEGA-PRESS example, /usr/g/bin/repress7).                                                        #
#                                                                                                  #
#**************************************************************************************************#
SPEC2NII_REVISIONS = (7, 8, 9, 10, 11, 14.0, 14.1, 14.2, 14.3, 15.000, 15.001, 16.000, 20.001,
                      20.002, 20.003, 20.004, 20.005, 20.006, 20.007, 24.000, 25.001, 25.002,
                      25.003, 25.004, 26.000, 26.001, 26.002, 27.000, 27.001, 28.000, 28.002,
                      28.003, 29.1, 30.0, 30.1, 31.0)  # Pfile._version's known revisions


def test_ge_rdb_layouts_equal_spec2nii():
    for version in SPEC2NII_REVISIONS:
        if version == 10:  # spec2nii gives it the 21/22 layout (a fall-through), MIOX none
            assert ge_rdb_fields.layout(version) is None
            continue
        fields = get_pfile_hdr_fields(version)
        structure = type("Hdr", (ctypes.LittleEndianStructure,), {"_pack_": 1, "_fields_": fields})
        expected = {name: (getattr(structure, name).offset, ctypes.sizeof(kind), kind)
                    for name, kind in fields if not name.startswith("pad")}
        got = {name: (offset, struct.calcsize("<" + fmt), fmt)
               for name, offset, fmt in ge_rdb_fields.layout(version)}
        for name, (offset, size, kind) in expected.items():
            assert got[name][:2] == (offset, size), (version, name)
            if hasattr(kind, "_length_"):
                assert got[name][2] == f"{kind._length_}s", (version, name)
            else:  # the same signedness: a negative value reads back the same
                assert kind(-1).value < 0 if got[name][2].islower() else kind(-1).value > 0


def _all_pfiles(roots: list[Path]) -> list[Path]:
    return [path for root in roots for path in sorted(root.rglob("*.7"))
            if path.is_file() and not path.name.startswith("._")]


def _compare_ge_header(path: Path) -> None:
    try:
        with contextlib.redirect_stdout(io.StringIO()), warnings.catch_warnings():
            warnings.simplefilter("ignore")
            pfile = Pfile.__new__(Pfile)
            pfile.file_name, pfile.endian = str(path), "little"
            pfile.read_header()
    except Exception as e:  # noqa: BLE001  any failure of spec2nii's own reading
        pytest.skip(f"spec2nii cannot read the header: {type(e).__name__}")
    header = GeRdbHeader.from_file(path)
    assert header.version == pytest.approx(pfile.version, abs=5e-4)
    assert header.endian == pfile.endian
    for name, _ in pfile.hdr._fields_:
        if not name.startswith("pad"):
            assert getattr(header.hdr, name) == getattr(pfile.hdr, name), name


def test_ge_rdb_header_equals_spec2nii(public_data):
    files = _all_pfiles([public_data])
    if not files:
        pytest.skip("no GE P-files fetched")
    passed_over = len(files) - _compare_all(files, _compare_ge_header)
    assert 0 <= passed_over <= 8 < len(files)  # 8 of 62 passed over


@pytest.mark.data
def test_private_ge_rdb_header_equals_spec2nii(private_roots):
    files = _all_pfiles(private_roots)
    assert _compare_all(files, _compare_ge_header) == len(files) >= 100


GE_KEYS = KEYS + ("ExcitationFlipAngle", "InversionTime", "ManufacturersModelName",
                  "DeviceSerialNumber", "InstitutionName", "RxCoil", "SequenceName",
                  "PatientSex")


def _ge_pfiles(roots: list[Path]) -> list[Path]:
    files = []
    for root in roots:
        for path in sorted(root.rglob("*.7")):
            if path.is_file() and not path.name.startswith("._"):
                with contextlib.suppress(Exception):
                    if GePfileMrs.recognises(GeRdbHeader.from_file(path).hdr):
                        files.append(path)
    return files


def _compare_ge(path: Path, pfile_type: type = Pfile) -> None:
    try:
        with contextlib.redirect_stdout(io.StringIO()), warnings.catch_warnings():
            warnings.simplefilter("ignore")
            pfile = pfile_type(str(path))
            process = ge_pfile._process_svs_pfile if pfile.is_svs else ge_pfile._process_mrsi_pfile
            images, suffixes = process(pfile)
    except Exception as e:  # noqa: BLE001  any failure of spec2nii's own reading
        pytest.skip(f"spec2nii cannot convert it: {type(e).__name__}")
    expected = [remove_zero_higher_dim_indices(image, remove=True)[0] for image in images]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        got = miox.load(path)
    assert [d.name for d in got] == [path.stem + suffix for suffix in suffixes]
    datas = [np.asarray(image[:]).conj() for image in expected]  # image[:] conjugates
    hbcd_press = pfile.hdr.rhi_psdname.lower().startswith(b"hbcd") and b"press" in \
        pfile.hdr.rhs_se_desc.lower()
    if hbcd_press:  # [metabolites, references]: frames in file order, references first
        ours = np.concatenate([np.asarray(got[1].data), np.asarray(got[0].data)], axis=-1)
        np.testing.assert_array_equal(ours, np.concatenate([datas[1], datas[0]], axis=-1))
    for d, image, data in zip(got, expected, datas, strict=True):
        if not hbcd_press:
            np.testing.assert_array_equal(d.data, data)
        np.testing.assert_allclose(d.affine, image.getAffine("voxel", "world"), atol=1e-9)
        assert d.dwelltime == pytest.approx(image.dwelltime, abs=1e-12)
        assert list(d.dim_tags) == list(image.dim_tags), (d.name, d.dim_tags, image.dim_tags)
        header_ext = image.hdr_ext.to_dict()
        for key in GE_KEYS:
            value, reference = d.meta.get(key), header_ext.get(key)
            reference = _stated(reference)
            if key == "SequenceName" and pfile_type is not Pfile:
                reference = pfile.stated_psd  # spec2nii was given its last part
            if key == "EditPulse" and set(reference or ()) == {"ON", "OFF"} and \
                    reference["ON"]["PulseOffset"] > reference["OFF"]["PulseOffset"]:
                reference = {"ON": reference["OFF"], "OFF": reference["ON"]}  # by frequency
            if (key, reference) in (("InversionTime", 0.0), ("PatientSex", "O")):
                reference = None  # the header states neither: MIOX leaves the key out
            if isinstance(reference, float):
                assert value == pytest.approx(reference, abs=1e-12), key
            else:
                assert value == reference, key


def test_ge_pfile_equals_spec2nii(public_data):
    files = _ge_pfiles([public_data / name for name in ("spec2nii_test_data", "tarquin")
                        if (public_data / name).is_dir()])
    if not files:
        pytest.skip("no GE P-files fetched")
    passed_over = len(files) - _compare_all(files, _compare_ge)
    assert 0 <= passed_over <= 20 < len(files)  # 20 of 52: spec2nii cannot read them


@pytest.mark.data
def test_private_ge_pfile_equals_spec2nii(private_roots):
    files, reasons = _ge_pfiles(private_roots), []
    compared = _compare_all(files, _compare_ge, reasons)
    assert len(files) - compared <= 1 and compared >= 107  # HBCD named PRESS HBCD: UnknownPfile
    assert all(reason.endswith("UnknownPfile") for reason in reasons)


class LastPartPfile(Pfile):
    """spec2nii's Pfile given only the last part of a psd name stated as a path (spec2nii
    shortens only a path ending in gaba); the stated name is kept as stated_psd."""

    def read_header(self):
        super().read_header()
        name = self.hdr.rhi_psdname
        self.stated_psd = name.decode("latin-1")
        self.hdr.rhi_psdname = name.rsplit(b"/", 1)[-1]


def test_ge_psd_path_read_by_its_last_part(public_data):
    files = sorted((public_data / "fida" / "exampleData" / "GE").rglob("*.7"))
    if not files:
        pytest.skip("FID-A's GE examples not fetched")
    for path in files:  # PRESS (PROBE-P) and MEGA-PRESS (/usr/g/bin/repress7)
        _compare_ge(path, LastPartPfile)


#**************************************************************************************************#
#                                               RDA                                                #
#**************************************************************************************************#
#                                                                                                  #
# Against spec2nii's convert_rda, every RDA file. Differences named: text values without the       #
# padding spaces the scanner writes after them, and fields the header leaves empty not set         #
# (spec2nii: an empty text).                                                                       #
#                                                                                                  #
#**************************************************************************************************#
RDA_KEYS = KEYS + ("InversionTime", "MixingTime", "ExcitationFlipAngle",
                   "ManufacturersModelName", "DeviceSerialNumber", "InstitutionName", "TxCoil",
                   "SequenceName", "PatientPosition", "PatientID", "PatientWeight", "PatientSex")


def _rdas(roots: list[Path]) -> list[Path]:
    return sorted(p for root in roots for p in root.rglob("*") if p.suffix.lower() == ".rda"
                  and not p.name.startswith("._") and p.is_file())


def _compare_rda(path: Path) -> None:
    with contextlib.redirect_stdout(io.StringIO()):
        images, names = convert_rda(path, None, False)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        got = miox.load(path)
    assert [d.name for d in got] == list(names)
    for d, image in zip(got, images, strict=True):
        np.testing.assert_array_equal(d.data, np.asarray(image[:]).conj())  # image[:] conjugates
        np.testing.assert_allclose(d.affine, image.getAffine("voxel", "world"), atol=1e-9)
        assert d.dwelltime == pytest.approx(image.dwelltime, abs=1e-12)
        assert list(d.dim_tags) == list(image.dim_tags)
        header_ext = image.hdr_ext.to_dict()
        for key in RDA_KEYS:
            value, reference = d.meta.get(key), header_ext.get(key)
            reference = _stated(reference)
            if isinstance(reference, str):
                reference = reference.strip() or None
            if isinstance(reference, float):
                assert value == pytest.approx(reference, abs=1e-12), key
            else:
                assert value == reference, key


def test_rda_equals_spec2nii(public_data):
    files = _rdas([public_data])
    if not files:
        pytest.skip("no RDA fetched")
    assert _compare_all(files, _compare_rda) == len(files)


@pytest.mark.data
def test_private_rda_equals_spec2nii(private_roots):
    files = _rdas(private_roots)
    assert _compare_all(files, _compare_rda) == len(files) > 0


#**************************************************************************************************#
#                                              twix                                                #
#**************************************************************************************************#
#                                                                                                  #
# Against spec2nii's process_twix (oversampling kept, no dimension overrides), every stream of the #
# scan (the last measurement) of every spectroscopy twix file; the datasets of the other           #
# measurements are left out. Differences named: DeviceSerialNumber and PatientDoB without the '.0' #
# of a float, coil names without quotes, the inversion time from MeasYaps alTI[0] in s, none where #
# it is 0 (spec2nii: µs on XA, none or TI_Time unscaled on VB to VE), Meas PatientSex 1 as F and 2 #
# as M, none but for 1 to 3 (spec2nii: 1 M, 2 F, any other O on VB to VE), XA product reference    #
# scans not water suppressed (spec2nii: they are; test_xa_reference_scans_are_unsuppressed), the   #
# two MEGA conditions of WIP 859 on Ide DIM_EDIT (spec2nii: DIM_USER_0) and the edit pulses of WIP #
# 859, eja_svs_mslaser and eja_svs_mpress (spec2nii: none;                                         #
# test_private_named_mega_conditions_edit_where_their_pulse_lies), Columbia's sLASER               #
# (svs_slaser_cu*) split into the scan (Phs 1) and _ref (Phs 0 without its all-zero transients;    #
# spec2nii: one dataset, Phs on DIM_USER_0); the order of the datasets: MIOX gives the scan first  #
# and what is stored with it after, spec2nii a reference first; they are compared by name. Grids   #
# hold data where spec2nii's are empty (zeros, _empty): reconstructed (TwixCsi), or the k-space as #
# stored (_kspace, kSpace true, the dwell time of the oversampled readout); there only the         #
# geometry and the other keys are compared. A phase correction stream is laid out as (points,      #
# coils, frames) for every sequence: one spec2nii cannot lay out by the sequence's rules has no    #
# counterpart, and no other dataset may lack one. A noise stream has no dwell time (the noise      #
# scan's is not stated).                                                                           #
#                                                                                                  #
#**************************************************************************************************#
TWIX_KEYS = KEYS + ("ExcitationFlipAngle", "ManufacturersModelName", "DeviceSerialNumber",
                    "InstitutionName", "InstitutionAddress", "RxCoil", "TxCoil", "SequenceName",
                    "PatientPosition", "PatientWeight", "PatientSex", "PulseSequenceFile",
                    "IceProgramFile")
NO_OVERRIDES = {"dims": (None, None, None), "tags": (None, None, None)}


def _twix_measurement(path: Path):
    """The scan: the last measurement of a multi-RAID file."""
    twix = mapVBVD(str(path), quiet=True)
    return twix[-1] if isinstance(twix, list) else twix


def _twixes(roots: list[Path]) -> list[Path]:
    """Spectroscopy twix files."""
    sniffer, files = Sniffer(), []
    for root in roots:
        for path in sorted(root.rglob("*.dat")):
            if not path.is_file() or path.name.startswith("._"):
                continue
            with contextlib.suppress(Exception):
                if sniffer.sniff(path).format == Format.SIEMENS_TWIX:
                    with contextlib.redirect_stdout(io.StringIO()), warnings.catch_warnings():
                        warnings.simplefilter("ignore")
                        if SiemensTwixReader.is_spectroscopy(_twix_measurement(path)):
                            files.append(path)
    return files


def _spec2nii_twix(path: Path) -> list[tuple[str, object]]:
    """spec2nii's datasets of every stream it can lay out, named as MIOX names them."""
    with contextlib.redirect_stdout(io.StringIO()), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        twix = _twix_measurement(path)
        out = []
        streams = [s for s in twix.keys() if s != "hdr"]
        for stream in ["image"] + [s for s in streams if s != "image"]:
            try:
                images, names = process_twix(twix, None, path.name, stream, NO_OVERRIDES,
                                             quiet=True, remove_os=False)
                images = [remove_zero_higher_dim_indices(i, remove=True)[0] for i in images]
                np.asarray(images[0][:])  # a header spec2nii writes but cannot validate fails here
            except Exception:  # noqa: BLE001  any failure of spec2nii's own layout
                if stream == "image":
                    raise
                continue
            suffix = "" if stream == "image" else f"_{stream}"
            out += [(name + suffix, image) for name, image in zip(names, images, strict=True)]
    return out


def _compare_twix(path: Path) -> None:
    try:
        expected = _spec2nii_twix(path)
    except Exception as e:  # noqa: BLE001
        pytest.skip(f"spec2nii cannot convert it: {type(e).__name__}")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        got = [d for d in miox.load(path)  # the other measurements of a multi-RAID file left out
               if not re.match(re.escape(path.stem) + r"_meas\d", d.name)]
    reconstructed = any(TwixCsi.NOTE in d.provenance.notes for d in got)
    main = path.stem + "_empty"  # spec2nii's empty grid: reconstructed, or the k-space
    expected = {path.stem if reconstructed and name == main else name.replace("_empty", "_kspace"):
                (name, image) for name, image in expected}
    assert "_ref" not in got[0].name.removeprefix(path.stem)
    header = _twix_measurement(path)["hdr"]
    alti, sex = header["MeasYaps"].get(("alTI", "0")), header["Meas"].get("PatientSex")
    sequence = str(header["Meas"].get("tSequenceFileName", "")).lower()
    columbia = "svs_slaser_cu" in sequence  # spec2nii keeps the reference scans in Phs 0
    if columbia:
        reference = next(d for d in got if d.name == path.stem + "_ref")
        stored = np.asarray(expected[path.stem][1][:])[..., 0].conj()
        stored = stored.reshape(stored.shape[:5] + (-1,))
        stored = stored[..., stored.any(axis=(0, 1, 2, 3, 4))].squeeze(-1)  # one transient left
        np.testing.assert_array_equal(reference.data, stored)
        got.remove(reference)
    assert {d.name for d in got if not d.name.endswith("_phasecor")} <= set(expected)
    assert set(expected) <= {d.name for d in got}
    named = re.search(r"edit_859|eja_svs_m(slaser|press)", sequence) and header["Meas"].get(
        "tSequenceString") != "mgs_svs_ed"  # MEGA conditions MIOX names
    for d in got:
        if d.name not in expected:
            continue
        name, image = expected[d.name]
        empty = "_empty" in name
        if empty:
            assert not np.any(image[:]) and np.any(d.data)
            kspace = [n for n in d.provenance.notes if n.startswith("k-space, not reconstructed")]
            assert len(kspace) == (0 if reconstructed and d.name == path.stem else 1)
        else:
            stored, tags = np.asarray(image[:]).conj(), list(image.dim_tags)  # [:] conjugates
            if columbia:  # the scan: Phs (DIM_USER_0) 1
                stored, tags = stored[..., 1], tags[:2] + [None]
            np.testing.assert_array_equal(d.data, stored)
            index = list(d.dim_tags).index("DIM_EDIT") if "DIM_EDIT" in d.dim_tags else None
            if "edit_859" in sequence and index is not None and \
                    tags[index] == "DIM_USER_0":  # Ide, a user counter
                tags[index] = "DIM_EDIT"
            assert list(d.dim_tags) == tags, (d.name, d.dim_tags)
        np.testing.assert_allclose(d.affine, image.getAffine("voxel", "world"), atol=1e-9)
        oversampled = 2 if empty and d.meta["kSpace"] != [False, False, False] else 1
        if d.name.endswith("_noise"):  # the noise scan's dwell time is not stated
            assert d.dwelltime is None
        else:
            assert d.dwelltime * oversampled == pytest.approx(image.dwelltime, abs=1e-15)
        header_ext = image.hdr_ext.to_dict()
        for key in TWIX_KEYS:
            if key == "kSpace" and oversampled == 2:
                continue
            value, reference = d.meta.get(key), header_ext.get(key)
            reference = _stated(reference)
            if key in ("DeviceSerialNumber", "PatientDoB") and isinstance(reference, str):
                reference = reference.removesuffix(".0")
            elif key in ("RxCoil", "TxCoil") and isinstance(reference, str):
                reference = reference.strip('"')
            elif key == "TxCoil" and reference is None:  # spec2nii names it on XA only
                reference = header["Dicom"].get("TransmittingCoil") or None
            elif key == "WaterSuppressed" and name.endswith("_ref"):
                reference = False  # XA product reference scans: unsuppressed water
            elif key == "EditPulse" and named and reference is None:
                reference = value  # test_private_named_mega_conditions_edit_where_their_pulse_lies
            elif key == "PatientSex" and isinstance(reference, str):  # spec2nii: 1 M, 2 F
                reference = {"M": "F", "F": "M"}.get(reference, "O" if sex == 3.0 else None)
            if isinstance(reference, float):
                assert value == pytest.approx(reference, abs=1e-12), key
            else:
                assert value == reference, key
        inversion = alti * 1e-6 if isinstance(alti, (int, float)) and alti > 0 else None
        assert d.meta.get("InversionTime") == inversion


def test_twix_equals_spec2nii(public_data):
    files = _twixes([public_data])
    if not files:
        pytest.skip("no twix fetched")
    assert _compare_all(files, _compare_twix) == len(files)


@pytest.mark.data
def test_private_twix_equals_spec2nii(private_roots):
    files = _twixes(private_roots)
    assert _compare_all(files, _compare_twix) == len(files) > 0


@pytest.mark.data
def test_private_named_mega_conditions_edit_where_their_pulse_lies(private_roots):
    """WIP 859, eja_svs_mslaser and eja_svs_mpress: the condition named ON keeps less than half
    the OFF one's signal around the edit pulse (1.6 to 2.15 ppm) per that of 2.8 to 3.4 ppm, and
    its stated pulse lies lower. Paths are not recorded."""
    found = 0
    for path in _twixes(private_roots):
        sequence = str(_twix_measurement(path)["hdr"]["Meas"].get("tSequenceFileName", "")).lower()
        if not re.search(r"edit_859|eja_svs_m(slaser|press)", sequence):
            continue
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            d = miox.load(path)[0]
        index = list(d.dim_tags).index("DIM_EDIT")
        conditions = d.dim_info[5 + index]["header"]["EditCondition"]
        if sorted(conditions) != ["OFF", "ON"]:  # HERMES of the universal sequence
            continue
        fids = np.moveaxis(d.data[0, 0, 0], 1 + index, -1)  # (time, coil, transients, condition)
        mean = fids.reshape(fids.shape[0], fids.shape[1], -1, 2).mean(axis=2)
        n = mean.shape[0]
        ppm = 4.68 - np.fft.fftshift(np.fft.fftfreq(n, d.dwelltime)) / d.spectrometer_frequency
        spectra = abs(np.fft.fftshift(np.fft.fft(mean, axis=0), axes=0)).sum(axis=1)
        pulse, reference = (spectra[(ppm > low) & (ppm < high)].sum(axis=0)
                            for low, high in ((1.6, 2.15), (2.8, 3.4)))
        ratio = pulse / reference
        assert ratio[conditions.index("ON")] < 0.5 * ratio[conditions.index("OFF")]
        edit = d.meta.get("EditPulse")
        assert edit is None or edit["ON"]["PulseOffset"] < edit["OFF"]["PulseOffset"]
        found += 1
    if not found:
        pytest.skip("no WIP 859, eja_svs_mslaser or eja_svs_mpress twix in the private data")


def test_xa_reference_scans_are_unsuppressed(public_data):
    """The reference transients of a water-suppressed XA svs_se scan carry the full water signal
    (hundreds of times the scan's), those of the same protocol without suppression as much as its
    own transients."""
    folder = public_data / "spec2nii_test_data" / "Siemens" / "XAData" / "XA20" / "twix"
    on, off = (folder / f"meas_MID000{n}_svs_se_30_WS_{s}.dat" for n, s in
               (("27_FID07653", "on"), ("33_FID07659", "off")))
    if not on.exists() or not off.exists():
        pytest.skip("spec2nii test data not fetched")
    ratios = []
    for path in (on, off):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            scan, ref = miox.load(path)[:2]
        assert ref.name.endswith("_ref") and ref.meta["WaterSuppressed"] is False
        ratios.append(np.abs(ref.data[0, 0, 0, :8]).mean() / np.abs(scan.data[0, 0, 0, :8]).mean())
    assert ratios[0] > 100 and 0.8 < ratios[1] < 1.25


#**************************************************************************************************#
#                                       Siemens and UIH DICOM                                      #
#**************************************************************************************************#
#                                                                                                  #
# Against spec2nii's Siemens and UIH multi_file_dicom (tag DIM_DYN, which the stacked files of a   #
# series are in MIOX), one file or one series of files. Differences named: OriginalFile holds the  #
# file names (spec2nii's Siemens converter: the paths as given); no tag on a 5th dimension the     #
# data lack (spec2nii tags one on single spectra); the frames of an XA single voxel file as        #
# transients along DIM_DYN (spec2nii: one FID of every frame's points; no such file is public,     #
# test_dicom_bruker_items checks a made one);                                                      #
# the CSA inversion time in s (spec2nii: ms), left out where the header states 0 (no inversion;    #
# spec2nii writes the 0); the echo time the CSA header states, alTE[0]                             #
# (spec2nii adds up every alTE entry, stale ones too); PulseSequenceFile the protocol's            #
# tSequenceFileName, as the twix files state it (spec2nii: the CSA SequenceName); the references   #
# of svs_slaser_dkd2 (scan                                                                         #
# mode 2) by instance numbers counted from 1 (spec2nii counts them from 0 and moves one transient: #
# only the transients as a whole are compared, test_agreement checks the split against the twix    #
# files). Files spec2nii cannot convert (syngo VA, an orientation of fewer than six values) are    #
# passed over.                                                                                     #
#                                                                                                  #
#**************************************************************************************************#
SIEMENS_DICOM_KEYS = tuple(k for k in KEYS if k != "OriginalFile") + (
                             "ExcitationFlipAngle", "ManufacturersModelName",
                             "DeviceSerialNumber", "InstitutionName", "InstitutionAddress",
                             "TxCoil", "RxCoil", "SequenceName", "PatientPosition", "PatientID",
                             "PatientWeight", "PatientSex", "PulseSequenceFile", "VOI")


def _vendor_dicoms(roots: list[Path], vendors: tuple[str, ...]) -> list[list[Path]]:
    """DICOM spectroscopy series of these vendors: [file] each, and the files of a folder that
    share one series as one list."""
    sniffer, series = Sniffer(), {}
    for root in roots:
        for path in sorted(root.rglob("*")):
            if not path.is_file() or path.name.startswith(".") or ".git" in path.parts or \
                    path.suffix.lower() in (".spar", ".sdat", ".data", ".list", ".dat", ".nii",
                                            ".gz", ".json", ".txt", ".rda", ".7"):
                continue
            with contextlib.suppress(Exception):
                sniff = sniffer.sniff(path)
                if sniff.format == Format.DICOM_MRS and sniff.vendor in vendors:
                    uid = pydicom.dcmread(path, stop_before_pixels=True).SeriesInstanceUID
                    series.setdefault((path.parent, uid, sniff.vendor), []).append(path)
    singles = [[p] for paths in series.values() for p in paths]
    return singles + [paths for paths in series.values() if len(paths) > 1]


def _compare_vendor_dicom(paths: list[Path], tmp_path: Path) -> None:
    uih = Sniffer().sniff(paths[0]).vendor == "uih"
    try:
        with contextlib.redirect_stdout(io.StringIO()), warnings.catch_warnings():
            warnings.simplefilter("ignore")
            convert = uih_multi_file_dicom if uih else siemens_multi_file_dicom
            images, names = convert(paths, None, "DIM_DYN", False)
    except Exception as e:  # noqa: BLE001  any failure of spec2nii's own reading
        pytest.skip(f"spec2nii cannot convert it: {type(e).__name__}")
    expected = [remove_zero_higher_dim_indices(image, remove=True)[0] for image in images]
    target = paths[0]
    if len(paths) > 1:  # the series alone in a folder
        target = tmp_path / f"series_{abs(hash(tuple(paths)))}"
        target.mkdir()
        for path in paths:
            (target / path.name).symlink_to(path.resolve())
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        got = miox.load(target)
    if any(name.endswith("_vapor_ovs_rfoff") for name in [d.name for d in got] + list(names)):
        mine = {t.tobytes() for d in got for t in d.data.reshape(d.data.shape[3], -1).T}
        theirs = {t.tobytes() for image in expected
                  for t in np.asarray(image[:]).conj().reshape(image.shape[3], -1).T}
        assert mine == theirs
        return
    assert [d.name for d in got] == list(names)
    for d, image in zip(got, expected, strict=True):
        np.testing.assert_array_equal(d.data, np.asarray(image[:]).conj())  # [:] conjugates
        affine = image.getAffine("voxel", "world")
        if uih and d.data.shape[:3] == (1, 1, 1):  # UIH single voxel: the slice axis rule,
            # (0065,FF06) signs the slice axis and the position lies half a voxel in along it
            ds = pydicom.dcmread(paths[0], stop_before_pixels=True)
            if float(ds[UihDicomMrs.SLICE_SIGN].value[2]) < 0.0:
                affine[:3, 2] *= -1
            affine[:3, 3] += affine[:3, :3] @ [0.0, 0.0, 0.5]
        np.testing.assert_allclose(d.affine, affine, atol=1e-9)
        assert d.dwelltime == pytest.approx(image.dwelltime, abs=1e-15)
        tags = list(image.dim_tags)
        if d.data.ndim == 4:  # spec2nii tags a 5th dimension the data do not have
            tags = [None, None, None]
        assert list(d.dim_tags) == tags, (d.name, d.dim_tags, tags)
        header_ext = image.hdr_ext.to_dict()
        assert d.meta["OriginalFile"] == [Path(f).name for f in header_ext["OriginalFile"]]
        for key in SIEMENS_DICOM_KEYS:
            value, reference = d.meta.get(key), header_ext.get(key)
            reference = _stated(reference)
            if key == "PatientID" and reference is None:
                continue  # MIOX adds it from the element (syngo VB to VE: spec2nii does not)
            if key == "EchoTime" and not uih and value != pytest.approx(reference, abs=1e-12):
                csa = SiemensDicomMrs.csa(pydicom.dcmread(paths[0]))  # spec2nii: sum of alTE
                reference = float(csa["EchoTime"][0]) * 1e-3
            if key == "PulseSequenceFile" and not uih and isinstance(reference, dict):
                protocol = SiemensDicomMrs().protocol(pydicom.dcmread(paths[0]))
                if protocol is not None:  # spec2nii: the CSA SequenceName
                    file = str(protocol[("tSequenceFileName",)]).strip('"')
                    reference = dict(reference, Value=file)
            if isinstance(reference, float):
                assert value == pytest.approx(reference, abs=1e-12), key
            elif key == "VOI" and reference is not None:
                np.testing.assert_allclose(value, reference, atol=1e-9)
            else:
                assert value == reference, key
        reference = header_ext.get("InversionTime")
        scale = 1 if uih else 1e-3  # the CSA value in ms
        assert d.meta.get("InversionTime") == (None if not reference else  # 0: no inversion
                                               pytest.approx(reference * scale, abs=1e-12))


def _compare_all_vendor_dicoms(series: list[list[Path]], tmp_path: Path) -> int:
    compared = 0
    for paths in series:
        with contextlib.suppress(pytest.skip.Exception):
            _compare_vendor_dicom(paths, tmp_path)
            compared += 1
    return compared


def test_siemens_uih_dicom_equals_spec2nii(public_data, tmp_path):
    series = _vendor_dicoms([public_data], ("siemens", "uih"))
    if not series:
        pytest.skip("no Siemens or UIH DICOM fetched")
    assert _compare_all_vendor_dicoms(series, tmp_path) == len(series) - 4  # 3 VA, 1 orientation


@pytest.mark.data
def test_private_siemens_dicom_equals_spec2nii(private_roots, tmp_path):
    series = _vendor_dicoms(private_roots, ("siemens", "uih"))
    assert _compare_all_vendor_dicoms(series, tmp_path) == len(series) > 0


#**************************************************************************************************#
#                                             Bruker                                               #
#**************************************************************************************************#
#                                                                                                  #
# Against spec2nii's read_bruker (brukerapi with spec2nii's property files), every spectroscopy    #
# fid, fid_proc.64, rawdata.job0 and complex 2dseq; a scan whose method file is renamed is given   #
# to spec2nii as a folder of links with the name it expects. Differences named: OriginalFile from  #
# the scan folder on (spec2nii: the path as given); rawdata transients of averages x repetitions   #
# DIM_DYN (spec2nii: DIM_USER_0); complex 2dseq spectra as FIDs (test_bruker checks them against   #
# the scan's fid), a single voxel's reconstruction in the method's voxel (spec2nii: identity) and  #
# its echo time from the method where visu_pars states 0; the voxel centre as the method file      #
# states it (spec2nii: its three values in the order of the box axes), and a CSI reconstruction    #
# on the grid of visu_pars (spec2nii: the excited box divided over the matrix, at the box centre;  #
# test_bruker checks both against the data). Magnitude reconstructions (MRImage) and files         #
# neither can read are passed over.                                                                #
#                                                                                                  #
#**************************************************************************************************#
BRUKER_KEYS = ("EchoTime", "RepetitionTime", "SpectrometerFrequency", "ResonantNucleus",
               "TxOffset", "SoftwareVersions", "PatientName", "Manufacturer", "SequenceName",
               "kSpace")
BRUKER_MODES = {"fid": "FID", "fid_proc.64": "FID", "2dseq": "2DSEQ", "rawdata.job0": "RAWDATA"}


def _bruker_files(roots: list[Path]) -> list[Path]:
    sniffer, files = Sniffer(), []
    for root in roots:
        for path in sorted(root.rglob("*")):
            if path.name in BRUKER_MODES and path.is_file() and ".git" not in path.parts:
                with contextlib.suppress(Exception):
                    if sniffer.sniff(path).format == Format.BRUKER:
                        files.append(path)
    return files


def _spec2nii_bruker(path: Path, tmp_path: Path) -> tuple[list, list]:
    reader = BrukerReader()
    scan = path.parents[2] if path.name in reader.PROCESSED else path.parent
    method = reader.method_file(scan)
    given = path
    if method is not None and method.name != "method":  # spec2nii reads the method by its name
        links = tmp_path / f"links_{abs(hash(str(scan)))}" / scan.name
        if not links.exists():  # made once per scan: its fid and rawdata share it
            links.mkdir(parents=True)
            for entry in scan.iterdir():
                (links / entry.name).symlink_to(entry.resolve())
            (links / "method").symlink_to(method.resolve())
        given = links / path.relative_to(scan)
    args = argparse.Namespace(file=str(given), mode=BRUKER_MODES[path.name], query=[],
                              dump_headers=False, zeropad=False, nospectrum=False, fileout=None)
    with contextlib.redirect_stdout(io.StringIO()), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        images, names = read_bruker(args)
    return [remove_zero_higher_dim_indices(i, remove=True)[0] for i in images], list(names)


def _compare_bruker(path: Path, tmp_path: Path) -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            got = miox.load(path)
        except ReaderError as e:
            pytest.skip(f"MIOX cannot read it: {e}")
    if not all(isinstance(d, miox.MRSData) for d in got):
        pytest.skip("magnitude reconstruction or imaging: not spec2nii's")
    try:
        expected, names = _spec2nii_bruker(path, tmp_path)
    except Exception as e:  # noqa: BLE001  any failure of spec2nii's own reading
        pytest.skip(f"spec2nii cannot convert it: {type(e).__name__}")
    assert [d.name for d in got] == names
    header = BrukerReader()._header(path)
    transients = header["method"].get("PVM_NAverages", 0) * header["acqp"].get("NR", 0)
    reconstruction = path.name == "2dseq"
    for d, image in zip(got, expected, strict=True):
        tags = [("DIM_DYN" if t and t.startswith("DIM_USER") and image.shape[4 + i] == transients
                 else t) for i, t in enumerate(image.dim_tags)]
        assert list(d.dim_tags) == tags, (d.name, d.dim_tags, tags)
        if not reconstruction:
            np.testing.assert_array_equal(d.data, np.asarray(image[:]).conj())  # [:] conjugates
        if not reconstruction:  # the voxel: spec2nii's, with the centre it permutes as stated
            reference = image.getAffine("voxel", "world")
            reference[:3, 3] = reference[[2, 0, 1], 3]
            np.testing.assert_allclose(d.affine, reference, atol=1e-9)
        assert d.dwelltime == pytest.approx(image.dwelltime, abs=1e-15)
        header_ext = image.hdr_ext.to_dict()
        assert d.meta["OriginalFile"] == [str(path.relative_to(
            (path.parents[2] if path.name in BrukerReader.PROCESSED else path.parent).parent))]
        for key in BRUKER_KEYS:
            value, reference = d.meta.get(key), _stated(header_ext.get(key))
            if key == "EchoTime" and reconstruction and not reference:
                reference = header["method"]["PVM_EchoTime"] * 1e-3
            if key == "PatientName" and reference is None:  # spec2nii names it for 2dseq only
                name = header.get("subject", {}).get("SUBJECT_name_string") or header.get(
                    "visu_pars", {}).get("VisuSubjectName", "")
                reference = str(name).strip("<>") or None
            if isinstance(reference, float):
                assert value == pytest.approx(reference, abs=1e-12), key
            else:
                assert value == reference, key


def _compare_all_bruker(files: list[Path], tmp_path: Path) -> int:
    compared = 0
    for path in files:
        with contextlib.suppress(pytest.skip.Exception):
            _compare_bruker(path, tmp_path)
            compared += 1
    return compared


def test_bruker_equals_spec2nii(public_data, tmp_path):
    files = _bruker_files([public_data])
    if not files:
        pytest.skip("no Bruker data fetched")
    fetched = 7 if SUBSET else 21  # every spectroscopy dataset fetched
    if (public_data / "cheshimp").is_dir():  # with --all: CheShImP's STEAM, raw and processed
        fetched += 2
    assert _compare_all_bruker(files, tmp_path) == fetched


@pytest.mark.data
def test_private_bruker_equals_spec2nii(private_roots, tmp_path):
    files = _bruker_files(private_roots)
    compared = _compare_all_bruker(files, tmp_path)
    assert len(files) - compared <= 20 and compared >= 17  # magnitude reconstructions, imaging


#**************************************************************************************************#
#                                              jMRUI                                               #
#**************************************************************************************************#
#                                                                                                  #
# Against spec2nii's jmrui_format, every jMRUI text and binary file: data, geometry, tags, dwell   #
# time and keys equal (a .mrui frequency stated in Hz in MHz, as spec2nii's command line leaves    #
# it for MIOX to correct; AdditionalInformation also from the AdditionalInfo the files write,      #
# which spec2nii does not read). Basis sets are compared as the data they hold.                    #
#                                                                                                  #
#**************************************************************************************************#
JMRUI_KEYS = ("SpectrometerFrequency", "ResonantNucleus", "ManufacturersModelName", "PatientName",
              "TxOffset", "AdditionalInformation", "SignalNames", "OriginalFile")


def _jmrui_files(roots: list[Path]) -> list[Path]:
    sniffer, files = Sniffer(), []
    for root in roots:
        for path in sorted(root.rglob("*")):
            if path.suffix.lower() in (".txt", ".mrui") and path.is_file() and \
                    not path.name.startswith(".") and ".git" not in path.parts:
                with contextlib.suppress(Exception):
                    if sniffer.sniff(path).format in (Format.JMRUI_TEXT, Format.JMRUI_BINARY):
                        files.append(path)
    return files


def _compare_jmrui(path: Path) -> None:
    try:
        with contextlib.redirect_stdout(io.StringIO()), warnings.catch_warnings():
            warnings.simplefilter("ignore")
            images, names = jmrui_format(argparse.Namespace(file=path, affine=None, fileout=None))
    except Exception as e:  # noqa: BLE001  any failure of spec2nii's own reading
        pytest.skip(f"spec2nii cannot convert it: {type(e).__name__}")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        got = miox.load(path)
    assert [d.name for d in got] == list(names)
    for d, image in zip(got, images, strict=True):
        np.testing.assert_array_equal(d.data, np.asarray(image[:]).conj())  # [:] conjugates
        np.testing.assert_allclose(d.affine, image.getAffine("voxel", "world"), atol=1e-9)
        assert list(d.dim_tags) == list(image.dim_tags)
        assert d.dwelltime == pytest.approx(image.dwelltime, abs=1e-15)
        header_ext = image.hdr_ext.to_dict()
        for key in JMRUI_KEYS:
            value, reference = d.meta.get(key), _stated(header_ext.get(key))
            if key == "SpectrometerFrequency" and reference[0] > 1e5:
                reference = [reference[0] / 1e6]
            if key == "AdditionalInformation" and reference is None and value is not None:
                assert d.meta.fields[key] == "AdditionalInfo"  # the spelling spec2nii misses
                continue
            assert value == reference, key


def test_jmrui_equals_spec2nii(public_data):
    files = _jmrui_files([public_data])
    if not files:
        pytest.skip("no jMRUI file fetched")
    assert _compare_all(files, _compare_jmrui) == len(files)


#**************************************************************************************************#
#                                             Varian                                               #
#**************************************************************************************************#
#                                                                                                  #
# Against spec2nii's read_varian (tag DIM_DYN), imaging-console spectroscopy (im1D...): data,      #
# geometry, tags, dwell time and keys equal. Differences named: the echo time te in s, else the    #
# pulse plus alfa from µs in s (spec2nii: the pulse plus alfa, unscaled, over te); several         #
# receivers follow each other block by block (spec2nii: every transient of the first receiver      #
# first), so spec2nii's array is put in that order before the comparison.                          #
#                                                                                                  #
#**************************************************************************************************#
VARIAN_KEYS = ("SpectrometerFrequency", "ResonantNucleus", "RepetitionTime", "Manufacturer",
               "ProtocolName", "PatientName", "SoftwareVersions", "TxCoil", "RxCoil",
               "InversionTime", "ExcitationFlipAngle", "OriginalFile", "kSpace")


def test_varian_console_equals_spec2nii(public_data):
    folders = sorted(p for p in public_data.rglob("*.fid") if p.is_dir() and
                     (p / "procpar").is_file() and "im1D" in (p / "procpar").read_text(
                         errors="replace").split("apptype", 1)[-1][:60])
    if not folders:
        pytest.skip("no imaging-console Varian spectroscopy fetched")
    for folder in folders:
        with contextlib.redirect_stdout(io.StringIO()), warnings.catch_warnings():
            warnings.simplefilter("ignore")
            images, names = read_varian(argparse.Namespace(file=str(folder), tag6="DIM_DYN",
                                                           dump_headers=False, fileout=None))
            got = miox.load(folder)
        assert [d.name for d in got] == list(names)
        for d, image in zip(got, images, strict=True):
            reference = np.asarray(image[:]).conj()  # [:] conjugates
            *head, receivers, transients = reference.shape  # spec2nii: receiver slowest
            reference = reference.reshape(*head, transients, receivers).swapaxes(-1, -2)
            np.testing.assert_array_equal(d.data, reference)
            np.testing.assert_allclose(d.affine, image.getAffine("voxel", "world"), atol=1e-9)
            assert list(d.dim_tags) == list(image.dim_tags)
            assert d.dwelltime == pytest.approx(image.dwelltime, abs=1e-15)
            header_ext = image.hdr_ext.to_dict()
            for key in VARIAN_KEYS:
                value, reference = d.meta.get(key), _stated(header_ext.get(key))
                assert value == reference, key
            procpar = d.meta.vendor["procpar"]
            pulse = "p1" if "p1" in procpar else "pw"
            assert header_ext["EchoTime"] == pytest.approx(
                float(procpar[pulse][0]) + float(procpar["alfa"][0]))
            assert d.meta["EchoTime"] == pytest.approx(
                float(procpar["te"][0]) if "te" in procpar else header_ext["EchoTime"] * 1e-6)
