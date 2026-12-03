####################################################################################################
#                                       test_reader_rules.py                                       #
####################################################################################################
#                                                                                                  #
# Authors: J. P. Merkofer (j.p.merkofer@tue.nl)                                                    #
#                                                                                                  #
# Created: 03/12/26                                                                                #
#                                                                                                  #
# Purpose: How readers take files that are cut short or disagree with their own header: LCModel    #
#          .BASIS FIDs at the scale of the .RAW files, decimal commas in text columns, jMRUI text  #
#          shorter than PointsInDataset, VASF grids the data do not fill, MRD values beyond the    #
#          ISMRMRD layout, yardl streams without their end marker, JCAMP-DX NPOINTS that miss the  #
#          values and DIF lines that fail their Y check.                                           #
#                                                                                                  #
####################################################################################################


#*************#
#   imports   #
#*************#
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

# own
import miox
from miox.readers.base import ReaderError
from miox.readers.text_fid import TextFidReader
from miox.sniffing import Format, Kind, Sniff
from miox.yardl import YardlError, YardlFile
from tests.readers.test_mrd import MRD_SCHEMA, YardlWriter, _acquisition
from tests.readers.test_mrd import _header as _mrd_header

CHALLENGE = "mrs_fitting_challenge/basisset_LCModel/"


def _fid(frequency: float = 100, n: int = 64) -> np.ndarray:
    t = np.arange(n) * 2.5e-4
    return np.exp(2j * np.pi * frequency * t - t / 0.05)


#**************************************************************************************************#
#                                          LCModel .BASIS                                          #
#**************************************************************************************************#
@pytest.mark.data
def test_lcmodel_basis_fids_at_the_scale_of_its_raw_files(public_data):
    """The .BASIS spectra carry a 1/sqrt(NDATAB) scale: read with the matching inverse, each FID
    is the .RAW FID of the same metabolite, zero-filled."""
    basis = public_data / CHALLENGE / "press3T_30ms.BASIS"
    if not basis.exists():
        pytest.skip("mrs_fitting_challenge not fetched")
    [b] = miox.load(basis)
    for name in ("Ala", "Asc"):
        [raw] = miox.load(public_data / CHALLENGE / f"{name}.RAW")
        fid = raw.data.ravel()
        assert b.fid(name).size == 4096 and fid.size == 2048
        assert np.abs(b.fid(name)[: fid.size] - fid).max() < 1e-4 * np.abs(fid).max()
        assert np.abs(b.fid(name)[fid.size :]).max() < 1e-4 * np.abs(fid).max()


#**************************************************************************************************#
#                                            text FIDs                                             #
#**************************************************************************************************#
def _columns(path: Path, rows: list[str]) -> list:
    path.write_text("\n".join(rows) + "\n")
    return miox.load(path)


@pytest.mark.parametrize("separator", ["\t", " "])
def test_text_fid_decimal_commas(tmp_path, separator):
    """Columns separated by whitespace whose values are digits with one comma between digits:
    the commas are decimal points (noted), one signal of two columns."""
    fid = np.round(_fid(n=8) * 100, 2)
    rows = [f"{z.real:.2f}{separator}{z.imag:.2f}".replace(".", ",") for z in fid]
    [d] = _columns(tmp_path / "comma.txt", rows)
    assert np.allclose(d.data.ravel(), fid)
    assert any("commas read as decimal points" in n for n in d.provenance.notes)
    rows[3] = f"3{separator}{rows[3].split(separator)[1]}"  # a value without a decimal part
    path = tmp_path / "integer.txt"
    path.write_text("\n".join(rows) + "\n")
    [d] = TextFidReader().read(Sniff(path, Format.TEXT_FID, Kind.SPECTROSCOPY))
    assert np.allclose(d.data.ravel(), np.where(np.arange(8) == 3, 3 + 1j * fid.imag, fid))


def test_text_fid_commas_that_separate_columns(tmp_path):
    """Comma-separated columns stay columns: with dot decimals, and as integers."""
    fid = np.round(_fid(n=8) * 100, 2)
    [d] = _columns(tmp_path / "dots.txt", [f"{z.real:.2f},{z.imag:.2f}" for z in fid])
    assert np.allclose(d.data.ravel(), fid)
    [d] = _columns(tmp_path / "integers.txt", [f"{k},{-k}" for k in range(8)])
    assert d.data.ravel().tolist() == [k - 1j * k for k in range(8)]
    assert not any("decimal points" in n for n in d.provenance.notes)


#**************************************************************************************************#
#                                            jMRUI text                                            #
#**************************************************************************************************#
def _jmrui(path: Path, fids: list[np.ndarray], points: int = 64, tail: str = "") -> Path:
    lines = ["jMRUI Data Textfile", "", f"Filename: {path.name}", "",
             f"PointsInDataset: {points}", f"DatasetsInFile: {len(fids)}",
             "SamplingInterval: 2.5E-1", "TransmitterFrequency: 1.232E8", "MagneticField: 2.9E0",
             "TypeOfNucleus: 1E0", "", "Signal and FFT", "sig(real)\tsig(imag)"]
    for i, fid in enumerate(fids):
        lines.append(f"Signal {i + 1} out of {len(fids)} in file")
        lines += [f"{z.real:.6E}\t{-z.imag:.6E}" for z in fid]  # jMRUI: conjugate
    path.write_text("\n".join(lines) + "\n" + tail)
    return path


def test_jmrui_text_shorter_than_points_in_dataset(tmp_path):
    """The points found are kept, noted against PointsInDataset; half a pair is left out."""
    [d] = miox.load(_jmrui(tmp_path / "cut.txt", [_fid()[:40]], tail="1.0E0"))
    assert d.shape == (1, 1, 1, 40) and np.allclose(d.data.ravel(), _fid()[:40], atol=1e-5)
    assert "40 points found per signal, PointsInDataset states 64 (the file is cut short): the " \
           "points found kept" in d.provenance.notes
    [d] = miox.load(_jmrui(tmp_path / "whole.txt", [_fid()]))
    assert d.shape == (1, 1, 1, 64) and not any("cut short" in n for n in d.provenance.notes)


def test_jmrui_text_cut_in_its_last_signal(tmp_path):
    """Signals before the cut are kept whole; the last, shorter one is left out, noted."""
    path = _jmrui(tmp_path / "cut.txt", [_fid(100), _fid(-50), _fid(20)[:10]])
    [d] = miox.load(path)
    assert d.shape == (1, 1, 1, 64, 2)
    assert np.allclose(d.data[0, 0, 0, :, 1], _fid(-50), atol=1e-5)
    assert "signal 3 holds 10 of 64 points (the file is cut short): left out" in (
        d.provenance.notes)
    with pytest.raises(ReaderError, match="no points after the signal line"):
        miox.load(_jmrui(tmp_path / "empty.txt", [_fid()[:0]]))


#**************************************************************************************************#
#                                               VASF                                               #
#**************************************************************************************************#
@pytest.mark.parametrize("fids, grid", [(1, (2, 1, 1)), (3, (1, 1, 1)), (4, (3, 1, 1))])
def test_vasf_grid_the_data_do_not_fill(tmp_path, fids, grid):
    rsp, rsd = tmp_path / "press.rsp", tmp_path / "press.rsd"
    rsp.write_text(
        "[FILE INFORMATION]\ndata_format= xdr\ndata_type= complex float\n\n"
        "[MEASUREMENT INFORMATION]\nfrequency=  123200000.\nnucleus=1H  \nsweep_width=  4000.0\n"
        "measure_size_spectral=  64\n" + "".join(
            f"{key}= {n}\n" for key, n in zip(
                ("measure_size_column", "measure_size_line", "measure_size_partition"), grid,
                strict=True)))
    pairs = np.column_stack([_fid().real, _fid().imag]).astype(">f4")
    rsd.write_bytes(np.tile(pairs, (fids, 1)).tobytes())
    stated = " x ".join(map(str, grid))
    with pytest.raises(ReaderError, match=rf"press.rsd: {fids} FIDs, the grid {stated} .* "
                                          rf"states {np.prod(grid)}$"):
        miox.load(rsp)


#**************************************************************************************************#
#                                                MRD                                               #
#**************************************************************************************************#
def _mrd(path: Path, *items) -> Path:
    YardlWriter(MRD_SCHEMA).write(path, {"header": _mrd_header(), "data": list(items)})
    return path


def test_mrd_values_beyond_the_layout_keep_their_low_bits(tmp_path):
    """Counters and user counters above 65535 keep their low 16 bits in the ISMRMRD layout, as a
    C cast does; the whole values stay in the vendor header, noted."""
    counter, user = _acquisition(1), _acquisition(2)
    counter[1]["head"]["idx"]["kspaceEncodeStep1"] = 70000
    counter[1]["head"]["discardPre"] = 65537
    user[1]["head"]["idx"]["user"] = [65536, 3]
    [raw] = miox.load(_mrd(tmp_path / "scan.mrd", counter, user))
    assert raw.headers["idx"]["kspace_encode_step_1"].tolist() == [70000 - 65536, 2]
    assert raw.headers["discard_pre"].tolist() == [1, 0]
    assert raw.headers["idx"]["user"][1, :2].tolist() == [0, 3]
    vendor = raw.meta.vendor["acquisitions"]
    assert vendor["idx_kspace_encode_step_1"] == [70000, 2]
    assert vendor["discard_pre"] == [65537, 0] and vendor["idx_user"][1] == [65536, 3]
    assert ("values of idx_user, discard_pre, idx_kspace_encode_step_1 exceed the 16 bits of the "
            "ISMRMRD layout: their low 16 bits are kept there, as the MRD converters write them, "
            "the whole values in the vendor header") in raw.provenance.notes


#**************************************************************************************************#
#                                              yardl                                               #
#**************************************************************************************************#
def test_mrd_stream_without_its_end_marker(tmp_path):
    """Binary: the complete acquisitions before the cut are read, noted; the cut one is not."""
    raw = _mrd(tmp_path / "whole.mrd", *[_acquisition(line) for line in range(3)]).read_bytes()
    cut = tmp_path / "cut.mrd"
    for size, whole in ((len(raw) - 1, 3), (len(raw) - 20, 2)):
        cut.write_bytes(raw[:size])
        [d] = miox.load(cut)
        assert d.shape == (whole, 2, 8)
        assert d.data[1].tolist() == _acquisition(1)[1]["data"].tolist()
        assert (f"stream data ends without its end marker (the file is cut short): the {whole} "
                "complete items kept") in d.provenance.notes


def test_ndjson_stream_whose_last_line_is_cut(tmp_path):
    schema = {"protocol": {"name": "P", "sequence": [
        {"name": "values", "type": {"stream": {"items": "int32"}}}]}, "types": []}
    lines = [json.dumps({"yardl": {"version": 1, "schema": schema}}),
             '{"values":1}', '{"values":2}', '{"values":3']
    path = tmp_path / "p.ndjson"
    path.write_text("\n".join(lines))
    read = YardlFile(path)
    assert read.steps["values"] == [1, 2]
    assert read.notes == ["line 4, the last, is not whole (the file is cut short): left out"]
    path.write_text("\n".join(lines[:2] + ['{"values":', '{"values":3}']))
    with pytest.raises(YardlError, match="line 3: "):
        YardlFile(path)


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
##NPOINTS= {points}
##XYDATA= (X++(Y..Y))
{table}##END=
"""


@pytest.mark.parametrize("points", [6, 10, 100])
def test_jcamp_npoints_off_by_more_than_one(tmp_path, points):
    path = tmp_path / "s.jdx"
    path.write_text(SPECTRUM.format(points=points, table="700 1 2 3 4\n300 5 6 7 8\n"))
    with pytest.raises(ReaderError, match=f"XYDATA: NPOINTS {points} but 8 values"):
        miox.load(path)


@pytest.mark.parametrize("points", [7, 9])
def test_jcamp_npoints_off_by_one_noted(tmp_path, points):
    path = tmp_path / "s.jdx"
    path.write_text(SPECTRUM.format(points=points, table="700 1 2 3 4\n300 5 6 7 8\n"))
    [d] = miox.load(path)
    assert d.data.ravel().tolist() == [1, 2, 3, 4, 5, 6, 7, 8]
    assert any(f"NPOINTS {points} but 8 values" in n for n in d.provenance.notes)


def test_jcamp_dif_y_check(tmp_path):
    """A DIF line's first Y repeats the last Y of the line before; where it does not, the values
    are read as nmrglue reads them, going on from the line before, and the failure noted."""
    path = tmp_path / "s.jdx"
    path.write_text(SPECTRUM.format(points=8, table="700AJJJ\n300DJJJJ\n"))
    [d] = miox.load(path)
    assert d.data.ravel().tolist() == [1, 2, 3, 4, 5, 6, 7, 8]
    assert not any("Y check" in n for n in d.provenance.notes)
    path.write_text(SPECTRUM.format(points=8, table="700AJJJ\n300GJJJJ\n"))
    [d] = miox.load(path)
    assert d.data.ravel().tolist() == [1, 2, 3, 4, 5, 6, 7, 8]
    assert ("XYDATA: the DIF Y check fails on 1 of 1 lines (first at X 300: 7, the line before "
            "ends at 4); the values go on from the line before, as nmrglue reads them") in (
        d.provenance.notes)
    path.write_text(SPECTRUM.format(points=8, table="700AJT\n400CJJJJJ\n"))  # T: J again
    [d] = miox.load(path)
    assert d.data.ravel().tolist() == [1, 2, 3, 4, 5, 6, 7, 8]
    assert not any("Y check" in n for n in d.provenance.notes)
    path.write_text(SPECTRUM.format(points=8, table="700AJT\n400DJJJJJ\n"))
    [d] = miox.load(path)
    assert d.data.ravel().tolist() == [1, 2, 3, 4, 5, 6, 7, 8]
    assert any("fails on 1 of 1 lines (first at X 400: 4, the line before ends at 3)" in n
               for n in d.provenance.notes)
