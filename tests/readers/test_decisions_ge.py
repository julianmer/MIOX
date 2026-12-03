####################################################################################################
#                                       test_decisions_ge.py                                       #
####################################################################################################
#                                                                                                  #
# Authors: J. P. Merkofer (j.p.merkofer@tue.nl)                                                    #
#                                                                                                  #
# Created: 03/12/26                                                                                #
#                                                                                                  #
# Purpose: GE P-files and ScanArchives: spectroscopy sequences without a layout read as raw        #
#          frames, the counts of old header revisions at later revisions' offsets, truncated       #
#          files, the shared nucleus table, and the EPI, FSE and slice flags of ScanArchives.      #
#                                                                                                  #
####################################################################################################


#*************#
#   imports   #
#*************#
from __future__ import annotations

import struct
from pathlib import Path

import h5py
import numpy as np
import pytest

# own
import miox
from miox.data import RawData
from miox.readers import ge_rdb_fields
from miox.readers.base import ReaderError
from miox.readers.ge_pfile_mrs import GePfileReading
from miox.readers.ge_rdb import GeRdbHeader
from tests.readers import test_ge_raw as ge
from tests.readers.test_review_ge_bruker_varian import GE_PFILES, PFILE, _pfile, _sample

SVS = f"{GE_PFILES}/svMRS/P03072.7"  # revision 24, PROBE-P, 32 coils
ARCHIVES = "ge_to_ismrmrd"


#**************************************************************************************************#
#                                             helpers                                              #
#**************************************************************************************************#
def _counted(path: Path, **counts: int) -> Path:
    """``path`` with the counts of ge_rdb_fields.COUNTS (short names: nechoes, navs, ...) set."""
    raw = bytearray(path.read_bytes())
    offsets = {name.removeprefix("rhr_rh_"): (offset, fmt)
               for name, offset, fmt in ge_rdb_fields.COUNTS}
    for name, value in counts.items():
        offset, fmt = offsets[name]
        struct.pack_into("<" + fmt, raw, offset, value)
    path.write_bytes(bytes(raw))
    return path


def _hyper(index: int, slice_number: int, frames: int, first_view: int, skip: int) -> bytes:
    """A hyper-frame packet of ``frames`` frames from view ``first_view`` in steps ``skip``."""
    raw = bytearray(ge._packet(6, index, 500 + index, slice_number=slice_number, frames=frames))
    struct.pack_into(">Hh", raw, 15, first_view, skip)
    return bytes(raw)


def _rowflip(lines: int) -> str:
    """rowflip.param as the scanner saves it: ky line 0 (the baseline) and 1 not flipped, then
    every even line flipped."""
    table = "".join(f"{k} {-1 if k % 2 == 0 and k else 1}\n" for k in range(lines + 1))
    return ("# EPI recon control\n#\n# ky line number/flip operation\n" + table
            + "#\n#\n#intleave 1stview skip gpol\n0 6 -1 -1\n# etl\n6\n# end of file\n")


def _epi(path: Path, header: bytes, rowflip: str | None) -> None:
    """Two repetitions of two slices, each an echo train of 6 frames from view 6 down to 1."""
    frames = ge._frames()
    packets, elements = [], []
    for _ in range(2):
        for s in range(ge.SLICES):
            packets.append(_hyper(len(packets), s, 6, 6, -1))
            for v in range(6):
                elements.append(ge._frame(len(elements), 600 + len(elements),
                                          frames[:, s, min(v, ge.VIEWS)]))
    ge._archive(path, packets, elements, header)
    if rowflip is not None:
        with h5py.File(path, "a") as fh:
            fh.create_dataset("usr/g/bin/rowflip.param", data=np.array([rowflip.encode()]))


def _flagged(d: RawData, name: str) -> list[int]:
    return np.nonzero(d.flagged(name))[0].tolist()


#**************************************************************************************************#
#                                     P-file: no layout here                                       #
#**************************************************************************************************#
@pytest.mark.parametrize("fields", [
    {"rhi_psdname": "fidcsi"},  # a standard reading, no single-voxel processing
    {"rhi_psdname": "hbcd3"},  # recognised as HBCD, no reading of its data block
    {"rhi_psdname": "probe-s", "rhr_rh_file_contents": 1, "rhr_xcsi": 2, "rhr_ycsi": 2,
     "rhr_zcsi": 1},  # spectroscopic imaging without a layout here
])
def test_pfile_sequence_without_a_layout_is_read_as_raw_frames(public_data, tmp_path, fields):
    path = _pfile(public_data, tmp_path, source=SVS, **fields)
    image, baseline = miox.load(path)
    assert isinstance(image, RawData) and image.shape == (4, 32, 4096)
    assert baseline.shape == (1, 32, 4096)
    [note] = [n for n in image.provenance.notes if "no spectroscopy layout" in n]
    assert note.endswith("the sequence has no spectroscopy layout here, so its frames are given "
                         "as acquired (raw k-space)")
    assert fields["rhi_psdname"] in note
    # the frames are those any raw P-file of the same layout gives
    (tmp_path / "raw").mkdir()
    expected = miox.load(_pfile(public_data, tmp_path / "raw", source=SVS, rhi_psdname="2dfast"))
    for d, reference in zip((image, baseline), expected, strict=True):
        assert np.array_equal(d.data, reference.data)


#**************************************************************************************************#
#                           P-file: counts of revisions 7-12 and 20-23                             #
#**************************************************************************************************#
def test_pfile_counts_at_later_offsets_hold_on_revision_9_samples(public_data):
    # the twenty revision-9 PROBE-P files: echoes, averages, frames and the acquired resolution
    # read at the offsets of later revisions agree with every field of the revision's own table
    paths = sorted(_sample(public_data, PFILE).parent.glob("*.7"))
    assert len(paths) == 20
    for path in paths:
        header = GeRdbHeader.from_file(path)
        assert header.version == 9.0 and not hasattr(header.hdr, "rhr_rh_nframes")
        reading = GePfileReading(path, header.hdr, header.version, header.endian)
        assert reading._counts() == [1, 2, 24, 2048, 25]


def test_pfile_edited_sequence_of_revision_9(public_data, tmp_path):
    # the revision-9 PROBE-P file read as J-PRESS: the frames laid out by the counts at the later
    # offsets are those of the standard reading, scaled and sign-alternated as GELoad does
    metab, ref = miox.load(_sample(public_data, PFILE))
    edited, edited_ref = miox.load(_pfile(public_data, tmp_path, rhi_psdname="jpress"))
    assert (edited.name, edited_ref.name) == ("P00001", "P00001_ref")
    sign = np.array([-1, 1] * 8)
    assert np.allclose(edited.data, metab.data * sign[:8 * 2] / 4)
    assert np.allclose(edited_ref.data, ref.data * sign[:8] / 2)
    assert ("rh_nechoes, rh_navs, rh_nframes, rh_da_xres, rh_da_yres not in the header table of "
            "revision 9: read at the offsets of later revisions (pfile-tools), checked against "
            "numecho, nex, the frame size and the raw pass size") in edited.provenance.notes


@pytest.mark.parametrize("counts, match", [
    ({"nframes": 23}, r"rh_da_yres 25 is not rh_nframes 23 \+ 1"),
    ({"navs": 3}, "rh_navs 3 is not nex 2"),
    ({"nechoes": 2}, "rh_nechoes 2 is not numecho 1; 2048 x 25 x 2 echoes x 1 coils x 8 bytes is "
                     "not the raw pass size 409600"),
    ({"da_xres": 1024}, "rh_da_xres 1024 is not the frame size 2048"),
])
def test_pfile_edited_counts_that_do_not_hold(public_data, tmp_path, counts, match):
    path = _counted(_pfile(public_data, tmp_path, rhi_psdname="jpress"), **counts)
    with pytest.raises(ReaderError, match=rf"P00001.7: the header table of revision 9 holds no "
                                          rf"echo, average or frame counts, and those at the "
                                          rf"offsets of later revisions \(pfile-tools\) do not "
                                          rf"hold: {match}"):
        miox.load(path)


#**************************************************************************************************#
#                                     P-file: truncated files                                      #
#**************************************************************************************************#
def test_pfile_truncated_within_its_header(public_data, tmp_path):
    path = _pfile(public_data, tmp_path, 60000, source=SVS)
    with pytest.raises(ReaderError, match="P00001.7: truncated: 60000 bytes, the rdb header of "
                                          "revision 24 takes 149189"):
        miox.load(path)


def test_pfile_raw_frames_truncated(public_data, tmp_path):
    path = _pfile(public_data, tmp_path, 300000, source=f"{ARCHIVES}/P20480_GRE.7")
    with pytest.raises(ReaderError, match="P00001.7: truncated: the header states 3698688 bytes "
                                          "of frames, the file holds 86316 after the header"):
        miox.load(path)


#**************************************************************************************************#
#                                         nucleus table                                            #
#**************************************************************************************************#
@pytest.mark.parametrize("tesla, nucleus", [
    (3.0, "1H"), (3.0, "2H"), (3.0, "13C"), (3.0, "31P"), (3.0, "7Li"), (3.0, "19F"),
    (3.0, "23Na"), (3.0, "129Xe"), (1.5, "23Na"), (7.0, "31P"),
])
def test_nucleus_table(tesla, nucleus):
    frequency = GeRdbHeader.NUCLEI[nucleus] * tesla * 1e7  # in 0.1 Hz
    assert GeRdbHeader.nucleus(frequency * 1.005, tesla * 1e4) == nucleus


def test_nucleus_table_without_a_match():
    assert GeRdbHeader.nucleus(9.33 * 3.0e7, 3.0e4) is None
    assert GeRdbHeader.nucleus(127.7e7, 0) is None


def test_pfile_nucleus_beyond_1h_13c_31p(public_data, tmp_path):
    [d, _] = miox.load(_pfile(public_data, tmp_path, rhr_rh_ps_mps_freq=168930000))  # 1.5 T
    assert d.meta["ResonantNucleus"] == ["23Na"] and not d.missing
    assert not any("nucleus" in note for note in d.provenance.notes)


def test_pfile_nucleus_left_out_without_a_match(public_data, tmp_path):
    [d, ref] = miox.load(_pfile(public_data, tmp_path, rhr_rh_ps_mps_freq=140000000))
    for x in (d, ref):
        assert "ResonantNucleus" not in x.meta and x.missing == ("ResonantNucleus",)
        assert "9.33 MHz/T matches no known nucleus: the nucleus is left out" in \
            x.provenance.notes
    assert d.spectrometer_frequency == pytest.approx(14.0)


#**************************************************************************************************#
#                                          ScanArchive                                             #
#**************************************************************************************************#
def test_scanarchive_echo_trains_reversed_and_reference_frames(tmp_path):
    # trains of 6 frames from view 6 down to 1: views 2, 4 and 6 flipped by rowflip.param; the
    # header states 4 views, so the first 2 frames of a train are reference frames
    path = tmp_path / "ScanArchive_EPI.h5"
    _epi(path, ge._header(), _rowflip(6))
    [image] = miox.load(path)
    assert image.shape == (24, ge.COILS, ge.SAMPLES) and not image.provenance.notes
    trains = range(0, 24, 6)
    assert _flagged(image, "IS_REVERSE") == [t + p for t in trains for p in (0, 2, 4)]
    assert _flagged(image, "IS_PHASECORR_DATA") == [t + p for t in trains for p in (0, 1)]
    assert _flagged(image, "FIRST_IN_SLICE") == list(trains)
    assert _flagged(image, "LAST_IN_SLICE") == [t + 5 for t in trains]
    assert image.counters("repetition").tolist() == [0] * 12 + [1] * 12


def test_scanarchive_echo_trains_without_rowflip_or_frame_count(tmp_path):
    path = tmp_path / "ScanArchive_EPI.h5"
    _epi(path, ge._header(), None)
    [image] = miox.load(path)
    assert not image.flagged("IS_REVERSE").any() and image.flagged("IS_PHASECORR_DATA").any()
    header = bytearray(ge._header(slice_table=False))
    struct.pack_into("<f", header, 0, 21.0)  # a revision whose layout has no rh_nframes
    path = tmp_path / "ScanArchive_EPI_21.h5"
    _epi(path, bytes(header), _rowflip(6))
    [image] = miox.load(path)
    assert not image.flagged("IS_PHASECORR_DATA").any() and image.flagged("IS_REVERSE").any()
    assert ("the header layout of revision 21 does not state the frame count (rh_nframes): the "
            "reference frames of the echo trains are not flagged") in image.provenance.notes


@pytest.mark.parametrize("echoes, counter", [(1, "segment"), (2, "contrast")])
def test_scanarchive_echo_train_index_and_slice_flags_in_file_order(tmp_path, echoes, counter):
    # two slices, each a train of two echoes at views 257-258 first, then views 1-4
    header = bytearray(ge._header())
    offset, fmt = {n: (o, f) for n, o, f in ge_rdb_fields.layout(ge.VERSION)}["rhr_rh_nechoes"]
    struct.pack_into("<" + fmt, header, offset, echoes)
    frames = ge._frames()
    order = [(s, v, e) for s in range(ge.SLICES) for v, e in ((257, 0), (258, 1))]
    order += [(s, v, (v - 1) % 2) for v in range(1, ge.VIEWS + 1) for s in range(ge.SLICES)]
    packets = [ge._packet(1, i, 10 * i, slice_number=s, view=v, echo=e)
               for i, (s, v, e) in enumerate(order)]
    elements = [ge._frame(i, 10 * i, frames[:, s, min(v, ge.VIEWS)])
                for i, (s, v, _) in enumerate(order)]
    path = tmp_path / "ScanArchive_FSE.h5"
    ge._archive(path, packets, elements, bytes(header))
    [image] = miox.load(path)
    assert image.counters(counter).tolist() == [e for _, _, e in order]
    other = "contrast" if counter == "segment" else "segment"
    assert not image.counters(other).any()
    # the first and last frame of each slice as acquired, whatever their views
    assert _flagged(image, "FIRST_IN_SLICE") == [0, 2]
    assert _flagged(image, "LAST_IN_SLICE") == [10, 11]


def test_scanarchive_samples(public_data):
    epi = miox.load(_sample(public_data, f"{ARCHIVES}/ScanArchive_EPI.h5"))[0]
    trains = range(0, 2100, 100)  # 21 trains (7 repetitions of 3 slices) of 100 frames
    # views 100 down to 1, rowflip.param flips the even ones: the even positions of a train
    assert _flagged(epi, "IS_REVERSE") == [t + p for t in trains for p in range(0, 100, 2)]
    # 100 frames for 96 views: the first 4 of a train; the first 3 carry the echo of the
    # unencoded line (nearly all of the train's energy), the 4th as little as an edge line
    assert _flagged(epi, "IS_PHASECORR_DATA") == [t + p for t in trains for p in range(4)]
    energy = (np.abs(epi.data.reshape(21, 100, -1)) ** 2).sum(axis=(0, 2))
    assert energy[:3].min() > 0.9 * energy.max() and energy[3:].max() < 0.25 * energy.max()
    assert _flagged(epi, "FIRST_IN_SLICE") == list(trains)
    assert _flagged(epi, "LAST_IN_SLICE") == [t + 99 for t in trains]
    fse = miox.load(_sample(public_data, f"{ARCHIVES}/ScanArchive_FSE.h5"))[0]
    assert not fse.counters("contrast").any()
    assert np.bincount(fse.counters("segment")).tolist() == [99] * 8  # echo trains of 8
    # the first train of each slice (views 257-264) is acquired first
    assert _flagged(fse, "FIRST_IN_SLICE") == [0, 8, 16]
    assert _flagged(fse, "LAST_IN_SLICE") == [775, 783, 791]
    pfile = miox.load(_sample(public_data, f"{ARCHIVES}/P21504_FSE.7"))[0]
    assert not pfile.counters("contrast").any()
