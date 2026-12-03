####################################################################################################
#                                       test_review_core.py                                        #
####################################################################################################
#                                                                                                  #
# Authors: J. P. Merkofer (j.p.merkofer@tue.nl)                                                    #
#                                                                                                  #
# Created: 02/12/26                                                                                #
#                                                                                                  #
# Purpose: Edge cases of the sniffer, the loader, the shared reader machinery, the data objects    #
#          and the command line on synthetic files: unreadable and damaged files in folders and    #
#          zips, rules that claimed files of other formats, header values of the wrong shape,      #
#          values given out of range and paths that cannot be read among good ones.                #
#                                                                                                  #
####################################################################################################


#*************#
#   imports   #
#*************#
from __future__ import annotations

import bz2
import json
import os
import struct
import zipfile
from pathlib import Path

import nibabel as nib
import numpy as np
import pytest
import scipy.io

# own
import miox
from miox.cli import CLI, main
from miox.data import (
    MRSData,
    Phantom,
    Provenance,
    PulseSequence,
    Surface,
    Tractogram,
    Transform,
)
from miox.meta import Meta
from miox.meta.keys import KeyTable
from miox.readers.base import Reader, ReaderError
from miox.sniffing import Format, Sniff, Sniffer, sniff

SIVIC = Path(__file__).parents[1] / "data/i2nii/test/sivic.idf"
FID_ROWS = "".join(f"{np.cos(i / 5):.6f} {np.sin(i / 5):.6f}\n" for i in range(64))


def _provenance() -> Provenance:
    return Provenance((Path("x"),), Format.TEXT_FID, "Test", {})


def _dataset(values: dict, dwelltime: float | None = None, vendor: dict | None = None) -> MRSData:
    """A dataset built by the shared reader machinery from 16 points."""
    sniff = Sniff(Path("x.txt"), Format.TEXT_FID)
    data = np.ones((1, 1, 1, 16), complex)
    return Reader().dataset(sniff, data, dwelltime, values, vendor or {}, "", [], "test")


#**************************************************************************************************#
#                                        unreadable files                                          #
#**************************************************************************************************#
def test_folder_with_a_truncated_gzipped_dicom(tmp_path):
    folder = tmp_path / "scan"
    folder.mkdir()
    (folder / "scan.dcm.gz").write_bytes(b"\x1f\x8b")
    assert sniff(folder).format == Format.UNKNOWN
    with pytest.raises(ReaderError):
        miox.load(folder)
    with zipfile.ZipFile(tmp_path / "scan.zip", "w") as archive:
        archive.write(folder / "scan.dcm.gz", "scan/scan.dcm.gz")
    with pytest.raises(ReaderError):
        miox.load(tmp_path / "scan.zip")


def test_file_without_read_permission(tmp_path):
    path = tmp_path / "data.txt"
    path.write_text(FID_ROWS)
    path.chmod(0)
    try:
        if os.access(path, os.R_OK):
            pytest.skip("files stay readable for this user")
        s = sniff(path)
        assert s.format == Format.UNKNOWN and "PermissionError" in s.evidence[0]
        assert sniff(tmp_path).format == Format.UNKNOWN
    finally:
        path.chmod(0o644)


def _zip_member_changed(path: Path, change: str) -> None:
    """A zip of one deflated text member, then made encrypted, of compression method 99 or of
    damaged deflate data."""
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("a.txt", "hello world\n" * 100)
    raw = bytearray(path.read_bytes())
    central = raw.index(b"PK\x01\x02")
    if change == "encrypted":
        raw[6] |= 1
        raw[central + 8] |= 1
    elif change == "method":
        raw[8:10] = raw[central + 10:central + 12] = struct.pack("<H", 99)
    else:
        start = 30 + len("a.txt")
        raw[start:start + 8] = b"\xff" * 8
    path.write_bytes(bytes(raw))


@pytest.mark.parametrize("change", ["encrypted", "method", "deflate"])
def test_zip_member_that_cannot_be_extracted(tmp_path, change):
    path = tmp_path / "x.zip"
    _zip_member_changed(path, change)
    with pytest.raises(ReaderError):
        miox.load(path)


#**************************************************************************************************#
#                                         sniffer rules                                            #
#**************************************************************************************************#
def test_sivic_header_finds_its_int2_data(tmp_path):
    (tmp_path / "x.idf").write_text("IMAGE DESCRIPTOR FILE\nversion: 3\n")
    (tmp_path / "x.int2").write_bytes(bytes(16))
    assert sniff(tmp_path / "x.idf").companions == (tmp_path / "x.int2",)


@pytest.mark.data
def test_zip_of_a_sivic_pair_is_one_image(tmp_path):
    if not SIVIC.exists():
        pytest.skip("file not fetched")
    with zipfile.ZipFile(tmp_path / "sivic.zip", "w") as archive:
        for path in (SIVIC, SIVIC.with_suffix(".int2")):
            archive.write(path, path.name)
    assert len(miox.load(tmp_path / "sivic.zip")) == 1


def test_basis_folder_of_more_than_fifty_files(tmp_path):
    for i in range(60):
        (tmp_path / f"mm{i:02d}.txt").write_text(FID_ROWS)
    s = sniff(tmp_path)
    assert s.format == Format.BASIS_FOLDER and len(s.companions) == 60


def test_zero_filled_file_is_not_parsed_as_dicom(tmp_path, monkeypatch):
    forced = []
    read_dicom = Sniffer._read_dicom

    def spy(self, path, force=False):
        forced.append(force)
        return read_dicom(self, path, force)

    monkeypatch.setattr(Sniffer, "_read_dicom", spy)
    path = tmp_path / "zeros"
    path.write_bytes(bytes(1 << 16))
    assert sniff(path).format == Format.UNKNOWN and forced == []


def test_topspin_fid_that_starts_like_a_twix_header(tmp_path):
    (tmp_path / "acqus").write_text("##TITLE= Parameter file\n##JCAMPDX= 5.0\n##$TD= 4\n")
    (tmp_path / "fid").write_bytes(struct.pack("<8i", 0, 1, -2, 1, 3, 0, 2, 0) + bytes(4064))
    assert sniff(tmp_path / "fid").format == Format.TOPSPIN


def test_shell_script_naming_a_basis_variable(tmp_path):
    path = tmp_path / "run_fit.sh"
    path.write_text("#!/bin/sh\nbasis=/opt/lcm/3t.basis\nlcmodel < control  # uses $basis\n")
    assert sniff(path).format != Format.LCMODEL_BASIS
    control = tmp_path / "control.control"
    control.write_text(" $LCMODL\n title='x'\n $END\n")
    assert sniff(control).format == Format.LCMODEL_CONTROL


def test_folder_with_a_text_file_named_subject(tmp_path):
    (tmp_path / "subject").write_text("list of subjects\n")
    (tmp_path / "readme.txt").write_text("hi\n")
    assert sniff(tmp_path).format != Format.BRUKER


def test_stray_zarr_marker_above_a_folder(tmp_path):
    (tmp_path / "zarr.json").write_text("{}")
    folder = tmp_path / "a/b/c"
    folder.mkdir(parents=True)
    (folder / "x.SPAR").write_text("examination_name : x\nscan_id : y\n")
    assert sniff(folder / "x.SPAR").format == Format.PHILIPS_SPAR_SDAT
    store = tmp_path / "image.nii.zarr"
    (store / "0/1/0").mkdir(parents=True)
    (store / ".zgroup").write_text('{"zarr_format": 2}')
    (store / "0/.zarray").write_text('{"zarr_format": 2, "shape": [2, 1, 1]}')
    (store / "0/1/0/0").write_bytes(bytes(16))
    assert sniff(store / "0/1/0/0").evidence == ("inside the zarr store 0",)


def test_minispec_decay_with_brackets_in_its_name(tmp_path):
    (tmp_path / "sample [1].dps").write_text("1\t0.100\t100.0\n2\t0.200\t90.0\n3\t0.300\t80.0\n")
    contin = tmp_path / "sample [1]_CONTIN_1.txt"
    contin.write_text("0.1\t1.0\n0.2\t2.0\n")
    assert contin in sniff(tmp_path / "sample [1].dps").companions


@pytest.mark.parametrize("name", ["PPGData_x", "x.sdat", "procpar"])
def test_empty_file_is_unknown(tmp_path, name):
    (tmp_path / name).write_bytes(b"")
    assert sniff(tmp_path / name).format == Format.UNKNOWN


def test_matlab_variable_named_output(tmp_path):
    scipy.io.savemat(tmp_path / "results.mat", {"output": np.arange(4.0), "x": 1})
    assert sniff(tmp_path / "results.mat").format != Format.FIDA_MAT


def test_bzip2_nifti(tmp_path):
    nib.save(nib.Nifti1Image(np.arange(8, dtype=np.float32).reshape(2, 2, 2), np.eye(4)),
             tmp_path / "x.nii")
    (tmp_path / "x.nii.bz2").write_bytes(bz2.compress((tmp_path / "x.nii").read_bytes()))
    assert sniff(tmp_path / "x.nii.bz2").format == Format.NIFTI
    [image] = miox.load(tmp_path / "x.nii.bz2")
    assert image.shape == (2, 2, 2) and image.data[1, 1, 1] == 7


def test_sniff_is_hashable(tmp_path):
    (tmp_path / "x.txt").write_text(FID_ROWS)
    s = sniff(tmp_path / "x.txt")
    assert {s: 1}[s] == 1


#**************************************************************************************************#
#                                    shared reader machinery                                       #
#**************************************************************************************************#
def test_field_strength_derived_without_dwell_time():
    d = _dataset({"SpectrometerFrequency": ([123.2], None), "ResonantNucleus": (["1H"], None)})
    assert d.meta["FieldStrength"] == pytest.approx(2.894, abs=1e-3)


def test_header_keys_of_a_single_text_and_an_infinite_number():
    class TestReader(Reader):
        HEADER_KEYS = {"ImageTypeText": (("ImageType",), list),
                       "NumberOfAverages": (("Averages",), int)}

    d = _dataset({}, vendor={"ImageType": "ORIGINAL", "Averages": "inf"})
    TestReader()._header_keys(d)
    assert d.meta["ImageTypeText"] == ["ORIGINAL"] and "NumberOfAverages" not in d.meta


def test_dataset_geometry_is_its_own():
    d = _dataset({})
    d.affine[0, 0] = 123
    assert Reader.NO_GEOMETRY[0, 0] == 1e4


def test_basis_set_names_must_match_the_columns():
    sniff = Sniff(Path("x.basis"), Format.LCMODEL_BASIS)
    with pytest.raises(ReaderError, match="3 names for 2"):
        Reader().basis_set(sniff, np.ones((16, 2), complex), ["NAA", "Cr", "Cho"], 1e-4, {}, {},
                           "", [], "test")


#**************************************************************************************************#
#                                          data objects                                            #
#**************************************************************************************************#
@pytest.mark.parametrize("given", [
    {"SpectrometerFrequency": []},
    {"SpectrometerFrequency": float("nan")},
    {"SpectrometerFrequency": 0.0},
    {"DwellTime": float("inf")},
    {"EchoTime": -0.03},
])
def test_given_values_out_of_range(given):
    with pytest.raises(ValueError):
        _dataset({}).supply(given)


def test_stated_spectral_width_of_zero():
    d = _dataset({"SpectralWidth": (0.0, None)})
    d.supply({"SpectrometerFrequency": 123.2, "ResonantNucleus": "1H"})
    assert d.dwelltime is None and "DwellTime" in d.missing


def test_frequency_stated_as_nan_is_missing():
    d = _dataset({"SpectrometerFrequency": ([float("nan")], None),
                  "ResonantNucleus": (["1H"], None)}, dwelltime=1e-4)
    assert d.missing == ("SpectrometerFrequency",)
    d.supply({"SpectrometerFrequency": 123.2})
    assert d.spectrometer_frequency == 123.2 and d.missing == ()


def test_repr_of_one_dimension_and_an_untagged_fifth():
    flat = MRSData(np.ones(16, complex), 1e-4, np.eye(4), Meta(), _provenance())
    assert "x=16" in repr(flat)
    five = MRSData(np.ones((1, 1, 1, 16, 2), complex), 1e-4, np.eye(4), Meta(), _provenance())
    assert five.dims[4] == "dim_5" and "dim_5=2" in repr(five)


def test_key_set_again_without_a_field():
    meta = Meta()
    meta.set("EchoTime", 0.03, "header", "TE")
    meta.set("EchoTime", 0.035, "given")
    assert "EchoTime" not in meta.fields


def test_patient_position_is_the_standard_key():
    assert KeyTable()["PatientPosition"].origin == "nifti-mrs:standard"


def test_summaries_name_the_sources():
    meta = Meta()
    meta.set("Manufacturer", "x", "test")
    objects = (
        Phantom(np.zeros((1, 3)), {}, {}, [], meta, _provenance()),
        Tractogram(None, np.array([0]), "RAS", {}, {}, None, meta, _provenance()),
        Surface(None, None, "RAS", {}, {}, meta, _provenance()),
        Transform("affine", "RAS", np.eye(4), None, None, None, {"file": "a"}, {"file": "b"},
                  meta, _provenance()),
    )
    for d in objects:
        assert d.to_dict()["source"] == {"Manufacturer": "test"}
    assert objects[-1].to_dict()["source_space"] == {"file": "a"}
    assert objects[-1].to_dict()["target_space"] == {"file": "b"}


#**************************************************************************************************#
#                                          command line                                            #
#**************************************************************************************************#
@pytest.fixture
def fid(tmp_path) -> Path:
    path = tmp_path / "fid.txt"
    path.write_text(FID_ROWS)
    return path


def test_cli_info_and_json(fid, capsys):
    assert main(["info", str(fid)]) == 0
    assert "text_fid" in capsys.readouterr().out
    assert main(["info", "--json", str(fid)]) == 0
    assert json.loads(capsys.readouterr().out)["format"] == "text_fid"


def test_cli_sniff_audit_and_version(fid, capsys):
    assert main(["sniff", str(fid)]) == 0
    assert "text_fid" in capsys.readouterr().out
    assert main(["audit", str(fid)]) == 0
    assert "|" in capsys.readouterr().out
    with pytest.raises(SystemExit) as stop:
        main(["--version"])
    assert stop.value.code == 0 and capsys.readouterr().out.startswith("miox ")


@pytest.mark.parametrize("command", ["info", "sniff"])
def test_cli_missing_path_among_good_ones(fid, capsys, command):
    missing = fid.with_name("missing.txt")
    assert main([command, str(missing), str(fid)]) == 1
    out, err = capsys.readouterr()
    assert "text_fid" in out and "missing.txt" in err


def test_cli_view_goes_on_after_a_missing_path(fid, tmp_path, capsys):
    pytest.importorskip("matplotlib")
    missing = fid.with_name("missing.txt")
    assert main(["view", str(missing), str(fid), "--save", str(tmp_path / "v.png")]) == 1
    assert (tmp_path / "v.png").is_file() and "missing.txt" in capsys.readouterr().err


def test_cli_names_pulseq_only_for_pulseq_files():
    blocks = np.zeros(1, dtype=[("delay", int)])
    for fmt, version in ((Format.PULSEQ, "1.4.0"), (Format.TOPPE_MODULES, "")):
        provenance = Provenance((Path("x"),), fmt, "Test", {})
        sequence = PulseSequence(version, {}, blocks, {}, {}, {}, {}, Meta(), provenance)
        text = CLI()._describe(sequence)
        assert ("Pulseq" in text) == (fmt == Format.PULSEQ) and "1 blocks" in text
