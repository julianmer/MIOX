####################################################################################################
#                                     test_decisions_loader.py                                     #
####################################################################################################
#                                                                                                  #
# Authors: J. P. Merkofer (j.p.merkofer@tue.nl)                                                    #
#                                                                                                  #
# Created: 03/12/26                                                                                #
#                                                                                                  #
# Purpose: The loader on synthetic files: a folder of unknown format walked like a zip archive,    #
#          with notes naming what was passed over; a companion with a reader of its own returned   #
#          as its own dataset too; a MemoryError as a ReaderError naming the size; a zip unpacked  #
#          once per archive and modification time and removed with its datasets; Kind and Key      #
#          without the members nothing uses.                                                       #
#                                                                                                  #
####################################################################################################


#*************#
#   imports   #
#*************#
from __future__ import annotations

import dataclasses
import gc
import os
import tempfile
import zipfile
from pathlib import Path

import nibabel as nib
import numpy as np
import pytest

# own
import miox
from miox.meta import Key
from miox.readers.lcmodel_raw import LcmodelRawReader
from miox.sniffing import Kind
from tests.readers.test_archive import FID, RAW, archive, nested


def _folder(root: Path) -> Path:
    """Two readable FIDs (one in a nested zip), a text file, an LCModel printout (a format
    without a reader), a damaged JCAMP file and hidden clutter."""
    (root / "study" / "sample").mkdir(parents=True)
    (root / "study" / "notes.txt").write_text("nothing to read here\n")
    (root / "study" / "sample" / "fid.jdx").write_text(FID)
    (root / "inner.zip").write_bytes(nested({"second.jdx": FID.encode()}))
    (root / "out.print").write_text("LCModel (Version 6.3-1R)\nsome text\n")
    (root / "bad.jdx").write_text("##TITLE= x\n##JCAMP-DX= 5.01\n##DATA TYPE= NMR FID\n##END=\n")
    (root / ".DS_Store").write_bytes(b"\0\0\0\1Bud1")
    return root


def _notes(d) -> list[str]:
    return [n for n in d.provenance.notes if "zip archive" not in n]


#**************************************************************************************************#
#                                     a folder walked like a zip                                   #
#**************************************************************************************************#
def test_folder_of_unknown_format_is_walked_with_notes(tmp_path):
    folder = _folder(tmp_path / "export")
    assert miox.sniff(folder).format == miox.Format.UNKNOWN
    datasets = miox.load(folder)
    assert sorted(str(d.provenance.paths[0]) for d in datasets) == [
        str(folder / "inner.zip" / "second.jdx"), str(folder / "study" / "sample" / "fid.jdx")]
    notes = _notes(next(d for d in datasets if "inner.zip" not in str(d.provenance.paths[0])))
    assert any(n.startswith("bad.jdx not read: ") for n in notes)
    assert "passed over, no reader for lcmodel_print: out.print" in notes
    assert "passed over, format not recognised: study/notes.txt" in notes
    assert not any(".DS_Store" in n for n in notes)


def test_folder_and_zip_of_the_same_files_alike(tmp_path):
    folder = _folder(tmp_path / "export")
    path = tmp_path / "export.zip"
    with zipfile.ZipFile(path, "w") as zf:
        for file in sorted(folder.rglob("*")):
            if file.is_file():
                zf.write(file, file.relative_to(folder).as_posix())
    walked, unpacked = miox.load(folder), miox.load(path)
    assert [d.provenance.paths[0].relative_to(folder) for d in walked] == [
        d.provenance.paths[0].relative_to(path) for d in unpacked]
    assert [_notes(d) for d in walked] == [_notes(d) for d in unpacked]


def test_folder_with_nothing_readable_names_what_it_passed_over(tmp_path):
    (tmp_path / "readme.txt").write_text("hello\n")
    with pytest.raises(miox.ReaderError, match="nothing readable inside; passed over, format not "
                       "recognised: readme.txt"):
        miox.load(tmp_path)


#**************************************************************************************************#
#                                 companions with their own reader                                 #
#**************************************************************************************************#
REPORT = ("------------------------\r\nT2 Curve Fit Results\r\n09.11.2026 10:00\r\n"
          "Pulse Separ.  : 1.000 ms\r\nData Points   : 20\r\n------------------------\r\n"
          "SampleId: a\r\n------------------------\r\nTitle of this Data File:\r\na\r\n"
          "------------------------\r\nAmplitude  :   90.000  %\r\n         +/-    0.100  %\r\n"
          "T2         :    100.0 ms\r\n         +/-      1.0 ms\r\n"
          "Offset     :    0.000  %\r\n         +/-    0.001  %\r\n")


def _minispec(folder: Path) -> Path:
    """A decay read with its fit report (a format with a reader of its own, sorting after the
    decay) and its CONTIN export (read by the decay's reader, the same data again)."""
    folder.mkdir()
    rows = "\n".join(f"{i}\t{2.0 + 2.0 * i:.10f}\t{90.0 * np.exp(-i / 50):.10f}" for i in range(20))
    (folder / "a.dps").write_text(rows + "\n", newline="\r\n")
    (folder / "r.mdt").write_bytes(REPORT.encode())
    (folder / "a_CONTIN_1.txt").write_text("1000.0000000000\t0.0000000000\n1.0000000000\t5.0\n")
    return folder


def test_companion_with_its_own_reader_is_returned_too(tmp_path):
    folder = _minispec(tmp_path / "minispec")
    assert {p.name for p in miox.sniff(folder / "a.dps").companions} == {"r.mdt", "a_CONTIN_1.txt"}
    path = tmp_path / "minispec.zip"
    with zipfile.ZipFile(path, "w") as zf:
        for file in sorted(folder.iterdir()):
            zf.write(file, file.name)
    for datasets in (miox.load(folder), miox.load(path)):
        formats = sorted(str(d.provenance.format) for d in datasets)
        assert formats == ["minispec_dps", "minispec_report"]


def test_the_second_of_a_pair_is_not_returned_again(tmp_path):
    image = nib.AnalyzeImage(np.arange(24, dtype=np.int16).reshape(2, 3, 4), np.eye(4))
    image.to_filename(tmp_path / "x.img")
    assert sorted(p.name for p in tmp_path.iterdir()) == ["x.hdr", "x.img"]
    [d] = miox.load(tmp_path)
    assert {p.name for p in d.provenance.paths} == {"x.hdr", "x.img"}


#**************************************************************************************************#
#                                     MemoryError as ReaderError                                   #
#**************************************************************************************************#
def test_memory_error_names_the_size_asked_for(tmp_path, monkeypatch):
    path = tmp_path / "made.RAW"
    path.write_text(RAW)

    def read(self, sniff):
        return np.empty((60000, 60000, 60000))

    monkeypatch.setattr(LcmodelRawReader, "read", read)
    with pytest.raises(miox.ReaderError, match=r"made.RAW: not readable as lcmodel_raw: it asks "
                       r"for more memory than there is \(Unable to allocate 1.53 PiB .*\(60000, "
                       r"60000, 60000\)"):
        miox.load(path)


def test_damaged_size_field_is_a_reader_error(tmp_path):
    path = tmp_path / "big.mif"
    path.write_bytes(b"mrtrix image\ndim: 60000,60000,60000\nvox: 1,1,1\nlayout: +0,+1,+2\n"
                     b"datatype: Float64LE\nfile: . 200\nEND\n" + b"\0" * 300)
    with pytest.raises(miox.ReaderError, match=r"big.mif: dim 60000,60000,60000 asks for "
                       r"1728000000000000 bytes, the file holds 200 after the offset"):
        miox.load(path)


#**************************************************************************************************#
#                                  zip unpacked once, then removed                                 #
#**************************************************************************************************#
def test_zip_is_unpacked_once_per_archive_and_modification_time(tmp_path, monkeypatch):
    path = archive(tmp_path / "export.zip", {"fid.jdx": FID.encode()})
    calls = []
    extract = zipfile.ZipFile.extractall
    monkeypatch.setattr(zipfile.ZipFile, "extractall",
                        lambda self, *a, **k: calls.append(1) or extract(self, *a, **k))
    [first], [second] = miox.load(path), miox.load(path)
    assert len(calls) == 1
    assert first.provenance.unpacked == second.provenance.unpacked
    stat = path.stat()
    os.utime(path, ns=(stat.st_atime_ns, stat.st_mtime_ns + 10**9))
    [third] = miox.load(path)
    assert len(calls) == 2 and third.provenance.unpacked != first.provenance.unpacked


def test_unpacked_folder_goes_with_the_last_dataset(tmp_path, monkeypatch):
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path / "temporary"))
    (tmp_path / "temporary").mkdir()
    path = archive(tmp_path / "export.zip", {"fid.jdx": FID.encode()})
    [d] = miox.load(path)
    [unpacked] = d.provenance.unpacked
    copy = dataclasses.replace(d.provenance, notes=())  # a dataset made from it holds it too
    del d, unpacked
    gc.collect()
    assert len(list((tmp_path / "temporary").iterdir())) == 1
    del copy
    gc.collect()
    assert list((tmp_path / "temporary").iterdir()) == []
    with pytest.raises(miox.ReaderError):
        miox.load(archive(tmp_path / "text.zip", {"readme.txt": b"hello\n"}))
    gc.collect()
    assert list((tmp_path / "temporary").iterdir()) == []


#**************************************************************************************************#
#                                 members nothing used, removed                                    #
#**************************************************************************************************#
def test_kind_and_key_hold_only_what_is_used():
    assert "REPORT" not in Kind.__members__
    assert [f.name for f in dataclasses.fields(Key)] == ["name", "unit", "type", "doc", "origin"]
