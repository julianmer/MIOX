####################################################################################################
#                                       test_review_raw.py                                         #
####################################################################################################
#                                                                                                  #
# Authors: J. P. Merkofer (j.p.merkofer@tue.nl)                                                    #
#                                                                                                  #
# Created: 02/12/26                                                                                #
#                                                                                                  #
# Purpose: Edge cases of the raw-data readers on synthetic files: yardl streams that end early,    #
#          enums and flags alike in both yardl encodings, MRD centre frequencies, trajectories of  #
#          another sample count and values beyond the ISMRMRD layout, ISMRMRD groups without XML   #
#          header, ScanArchive frames shorter than their header states, MaRGE names that are no    #
#          time stamp and BART rawarrays whose values do not fill their dimensions.                #
#                                                                                                  #
####################################################################################################


#*************#
#   imports   #
#*************#
from __future__ import annotations

import json
import struct

import h5py
import numpy as np
import pytest

# own
import miox
from miox.yardl import YardlError, YardlFile
from tests.readers.test_ge_raw import _archive, _frame, _frames, _header, _packet
from tests.readers.test_kspace import _write_raw
from tests.readers.test_mrd import MRD_SCHEMA, YardlWriter, _acquisition
from tests.readers.test_mrd import _header as _mrd_header


#**************************************************************************************************#
#                                              yardl                                               #
#**************************************************************************************************#
def test_yardl_stream_that_ends_early(tmp_path):
    """A cut before the stream is a YardlError, and a ReaderError of the reader; a cut in the
    stream keeps the items read whole, noted."""
    trajectory = np.stack([np.linspace(-0.5, 0.5, 8), np.full(8, 0.25)]).astype(np.float32)
    path = tmp_path / "whole.mrd"
    items = [_acquisition(0, noise=True), _acquisition(1, trajectory=trajectory)]
    YardlWriter(MRD_SCHEMA).write(path, {"header": _mrd_header(), "data": items})
    raw = path.read_bytes()
    schema = len(YardlWriter(MRD_SCHEMA).text)
    body = 9 + len(YardlWriter.uvarint(schema)) + schema  # where the step values start
    YardlWriter(MRD_SCHEMA).write(path, {"header": _mrd_header(), "data": []})
    stream = len(path.read_bytes()) - 1  # where the data stream starts
    YardlWriter(MRD_SCHEMA).write(path, {"header": _mrd_header(), "data": items[:1]})
    first = len(path.read_bytes()) - 1  # where the first item ends
    cuts = [9, 10, 11, 100, body - 1] + list(range(body, stream))  # 9, 10: in the schema size
    cut = tmp_path / "cut.mrd"
    for size in cuts:
        cut.write_bytes(raw[:size])
        with pytest.raises(YardlError, match="stream ends early"):
            YardlFile(cut)
    with pytest.raises(miox.ReaderError, match="stream ends early"):
        miox.load(cut)
    for size in range(stream, len(raw)):
        cut.write_bytes(raw[:size])
        read = YardlFile(cut)
        whole = 0 if size < first else 1 if size < len(raw) - 1 else 2
        assert len(read.steps["data"]) == whole
        assert read.notes == [f"stream data ends without its end marker (the file is cut short): "
                              f"the {whole} complete items kept"]


ENUM_SCHEMA = {
    "protocol": {"name": "P", "sequence": [{"name": "e", "type": "N.E"},
                                           {"name": "f", "type": "N.F"},
                                           {"name": "g", "type": "N.F"}]},
    "types": [
        {"name": "E", "base": "uint8", "values": [{"symbol": "one", "value": 1},
                                                  {"symbol": "two", "value": 2},
                                                  {"symbol": "four", "value": 4}]},
        {"name": "F", "base": "uint32", "values": [{"symbol": "none", "value": 0},
                                                   {"symbol": "x", "value": 1},
                                                   {"symbol": "y", "value": 2}]},
    ],
}


def test_yardl_enums_and_flags_alike_in_both_encodings(tmp_path):
    """A type with an explicit base and single-bit values (with or without 0) is read as its
    integer from the binary encoding and from the symbols of the NDJSON one."""
    binary = tmp_path / "p.bin"
    YardlWriter(ENUM_SCHEMA).write(binary, {"e": 2, "f": 3, "g": 0})
    text = tmp_path / "p.ndjson"
    text.write_text(json.dumps({"yardl": {"version": 1, "schema": ENUM_SCHEMA}}) + "\n"
                    + json.dumps({"e": "two"}) + "\n" + json.dumps({"f": ["x", "y"]}) + "\n"
                    + json.dumps({"g": ["none"]}) + "\n")
    expected = {"e": 2, "f": 3, "g": 0}
    assert YardlFile(binary).steps == expected
    assert YardlFile(text).steps == expected


#**************************************************************************************************#
#                                               MRD                                                #
#**************************************************************************************************#
def _mrd(path, *items) -> None:
    YardlWriter(MRD_SCHEMA).write(path, {"header": _mrd_header(), "data": list(items)})


def test_mrd_acquisition_center_frequency_kept(tmp_path):
    path = tmp_path / "scan.mrd"
    _mrd(path, _acquisition(1), _acquisition(2))
    [raw] = miox.load(path)
    kept = raw.meta.vendor["acquisitions"]["acquisition_center_frequency"]
    assert kept == [123_200_000, 123_200_000]


def test_mrd_trajectory_of_another_sample_count_left_out(tmp_path):
    """A trajectory longer than its readout is left out (noted); the data stay as they are."""
    good = np.stack([np.linspace(-0.5, 0.5, 8), np.full(8, 0.25)]).astype(np.float32)
    long = np.zeros((2, 12), np.float32)
    path = tmp_path / "scan.mrd"
    _mrd(path, _acquisition(1, trajectory=good), _acquisition(2, trajectory=long))
    [raw] = miox.load(path)
    assert raw.data[1].tolist() == _acquisition(2)[1]["data"].tolist()
    assert raw.trajectory.shape == (2, 8, 2) and raw.trajectory[0].T.tolist() == good.tolist()
    assert not raw.trajectory[1].any()
    assert raw.headers["trajectory_dimensions"].tolist() == [2, 0]
    assert any("1 trajectories of another sample count" in n for n in raw.provenance.notes)


def test_mrd_readouts_beyond_the_layout_refused(tmp_path):
    """Readouts of more than 65535 samples do not fit the uint16 field of the ISMRMRD layout
    that the data are laid out by: the file is refused, naming field and value."""
    path = tmp_path / "scan.mrd"
    _mrd(path, _acquisition(1, samples=70000, coils=1))
    with pytest.raises(miox.ReaderError, match="number_of_samples 70000 does not fit"):
        miox.load(path)


#**************************************************************************************************#
#                                             ISMRMRD                                              #
#**************************************************************************************************#
def test_ismrmrd_group_without_xml_header(tmp_path):
    path = tmp_path / "raw.h5"
    _write_raw(path, [(8, 2, 0, 0, 0)])
    with h5py.File(path, "a") as fh:
        fh.copy(fh["dataset/data"], fh.create_group("second"), "data")
    first, second = miox.load(path)
    assert first.name == "dataset" and second.name == "second"
    assert np.array_equal(first.data, second.data)
    assert second.meta.vendor == {}
    assert any("second: no xml header" in n for n in second.provenance.notes)
    assert not any("xml" in n for n in first.provenance.notes)


#**************************************************************************************************#
#                                           ScanArchive                                            #
#**************************************************************************************************#
def test_scanarchive_datasets_have_their_own_meta(tmp_path):
    frames = _frames()
    packets = [_packet(1, 0, 1, view=1), _packet(1, 1, 2, view=0)]
    elements = [_frame(0, 1, frames[:, 0, 1]), _frame(1, 2, frames[:, 0, 0])]
    path = tmp_path / "ScanArchive_A.h5"
    _archive(path, packets, elements, _header())
    image, baseline = miox.load(path)
    assert image.meta is not baseline.meta and image.meta.vendor is not baseline.meta.vendor
    assert image.meta == baseline.meta and image.meta.vendor.keys() == baseline.meta.vendor.keys()
    image.meta["EchoTime"] = 1.0
    assert baseline.meta["EchoTime"] == pytest.approx(0.0051)


def test_scanarchive_frame_shorter_than_its_header(tmp_path):
    frames = _frames()
    frame = bytearray(_frame(0, 1, frames[:, 0, 1]))
    struct.pack_into("<I", frame, 36, 2**20)  # samples per channel
    path = tmp_path / "ScanArchive_B.h5"
    _archive(path, [_packet(1, 0, 1, view=1)], [bytes(frame)], _header())
    with pytest.raises(miox.ReaderError, match=r"frame 0 of \d+ bytes cannot hold the 2 channels"):
        miox.load(path)


#**************************************************************************************************#
#                                           MaRGE, BART                                            #
#**************************************************************************************************#
def test_marge_name_that_is_no_time_stamp(tmp_path):
    path = tmp_path / "Noise.csv"
    path.write_text("seqName,name_string,bw\nNoiseInfo,Name,Bandwidth (kHz)\nNoise,my scan,50.0\n")
    [protocol] = miox.load(path)
    assert "AcquisitionDateTime" not in protocol.meta
    assert protocol.meta.vendor["parameters"]["name_string"] == "my scan"
    assert protocol.meta["DwellTime"] == pytest.approx(20e-6)


def _rawarray(path, dims: list[int], values: np.ndarray, stated: int | None = None) -> None:
    stated = values.nbytes if stated is None else stated
    head = struct.pack("<6Q", 0x7961727261776172, 0, 4, 8, stated, len(dims))
    path.write_bytes(head + struct.pack(f"<{len(dims)}Q", *dims) + values.tobytes())


def test_bart_rawarray_values_do_not_fill_its_dimensions(tmp_path):
    values = np.arange(120).astype("<c8")
    path = tmp_path / "a.ra"
    _rawarray(path, [2, 3, 4, 5], values[:50], stated=values.nbytes)  # truncated
    with pytest.raises(miox.ReaderError, match="a.ra: 50 values, 120 expected"):
        miox.load(path)
    _rawarray(path, [2, 3, 4, 4], values)  # more values than the dimensions hold
    with pytest.raises(miox.ReaderError, match="a.ra: 120 values, 96 expected"):
        miox.load(path)
