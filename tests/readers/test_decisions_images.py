####################################################################################################
#                                    test_decisions_images.py                                      #
####################################################################################################
#                                                                                                  #
# Authors: J. P. Merkofer (j.p.merkofer@tue.nl)                                                    #
#                                                                                                  #
# Created: 03/12/26                                                                                #
#                                                                                                  #
# Purpose: Image readers on synthetic files: DICOM missing slices, side-by-side stacks, a last     #
#          volume that stops part way, mosaics whose CSA header is damaged or incomplete and       #
#          Philips classic files scaled differently; GE Signa repeated and missing positions;      #
#          GIFTI files with several label arrays; AFNI parameter rows.                             #
#                                                                                                  #
####################################################################################################


#*************#
#   imports   #
#*************#
from __future__ import annotations

import shutil
import struct

import nibabel as nib
import numpy as np
import pydicom
import pytest

# own
import miox
from miox.readers.base import ReaderError
from miox.readers.ge_signa import GeHeader
from tests.readers.test_dicom_images import _slice
from tests.readers.test_review_images import ge5_copy


#**************************************************************************************************#
#                                           DICOM images                                           #
#**************************************************************************************************#
def test_dicom_missing_slices_are_noted(tmp_path):
    for number, z in enumerate((0.0, 4.0, 12.0, 16.0), 1):
        _slice(tmp_path, number, z, 1, np.full((2, 3), number))
    [im] = miox.load(tmp_path)
    assert im.shape == (3, 2, 4)
    assert "missing slices? 1 position(s) of the 4 mm grid hold no slice" in im.provenance.notes


def test_dicom_uneven_slices_off_a_grid_name_no_missing_slices(tmp_path):
    for number, z in enumerate((0.0, 4.0, 9.0, 13.0), 1):
        _slice(tmp_path, number, z, 1, np.full((2, 3), number))
    [im] = miox.load(tmp_path)
    assert any(note.startswith("uneven slice positions") for note in im.provenance.notes)
    assert not any(note.startswith("missing slices") for note in im.provenance.notes)


def test_dicom_side_by_side_stacks_are_split(tmp_path):
    number = 0
    for x in (10.0, 200.0):
        for z in (0.0, 4.0):
            number += 1
            _slice(tmp_path, number, z, 1, np.full((2, 3), x + z),
                   ImagePositionPatient=[x, 20.0, z])
    images = sorted(miox.load(tmp_path), key=lambda im: im.name)
    assert [im.name for im in images] == ["3_1", "3_2"]
    for im, x in zip(images, (10.0, 200.0), strict=True):
        assert im.shape == (3, 2, 2)
        assert np.allclose(im.affine[:3, 3], [-x, -20.0, 0.0])
        assert np.all(im.data[:, :, 1] == x + 4.0)
    assert "stack 2 of 2 at the same slice positions, split by in-plane position" \
        in images[1].provenance.notes


def test_dicom_partly_missing_last_volume_keeps_the_complete_ones(tmp_path):
    number = 0
    for volume, positions in ((1, (0.0, 4.0, 8.0)), (2, (0.0, 4.0, 8.0)), (3, (0.0, 4.0))):
        for z in positions:
            number += 1
            _slice(tmp_path, number, z, volume, np.full((2, 3), 10 * volume + z))
    [im] = miox.load(tmp_path)
    assert im.shape == (3, 2, 3, 2)
    assert np.all(im.data[:, :, 2, 1] == 28)
    assert ("last volume incomplete (2 of 3 slices): its 2 frame(s) dropped, 2 complete volume(s) "
            "kept") in im.provenance.notes


def test_dicom_slice_missing_from_a_middle_volume_is_refused(tmp_path):
    number = 0
    for volume, positions in ((1, (0.0, 4.0, 8.0)), (2, (0.0, 4.0)), (3, (0.0, 4.0, 8.0))):
        for z in positions:
            number += 1
            _slice(tmp_path, number, z, volume, np.zeros((2, 3)))
    with pytest.raises(ReaderError, match="volume 3 has 2 of 3 slices"):
        miox.load(tmp_path)


def _csa(tags):
    """A CSA2 header of tags {name: [text items]}."""
    blob = b"SV10\x04\x03\x02\x01" + struct.pack("<2I", len(tags), 77)
    for name, items in tags.items():
        blob += struct.pack("<64si4s3i", name.encode(), len(items), b"FD", 0, len(items), 77)
        for item in items:
            data = item.encode() + b"\0"
            blob += struct.pack("<4i", len(data), len(data), 77, len(data))
            blob += data + b"\0" * (-len(data) % 4)
    return blob


@pytest.mark.parametrize("csa, reason", [
    (b"\x00" * 8, "whose CSA image header is not read"),
    (_csa({"SliceNormalVector": ["0", "0", "1"]}), "whose CSA image header lacks "
                                                   "NumberOfImagesInMosaic: "),
])
def test_dicom_mosaic_with_a_damaged_csa_header(tmp_path, csa, reason):
    path = _slice(tmp_path, 1, 0.0, 1, np.zeros((4, 6)),
                  ImageType=["ORIGINAL", "PRIMARY", "M", "MOSAIC"], Manufacturer="SIEMENS")
    ds = pydicom.dcmread(path)
    ds.private_block(0x0029, "SIEMENS CSA HEADER", create=True).add_new(0x10, "OB", csa)
    ds.save_as(path)
    with pytest.raises(ReaderError, match=f"Siemens mosaic {reason}"):
        miox.load(path)


def test_dicom_mosaic_csa_builder_is_read(tmp_path):
    """The CSA header the test above builds is one nibabel reads, so the error is the reader's."""
    from nibabel.nicom import csareader
    tags = csareader.read(_csa({"NumberOfImagesInMosaic": ["4"],
                                "SliceNormalVector": ["0", "0", "1"]}))["tags"]
    assert tags["NumberOfImagesInMosaic"]["items"] == [4.0]
    assert tags["SliceNormalVector"]["items"] == [0.0, 0.0, 1.0]


def _philips(folder, number, z, stored, slope, intercept, scale):
    path = _slice(folder, number, z, 1, np.full((2, 3), stored), Manufacturer="Philips",
                  RescaleSlope=slope, RescaleIntercept=intercept)
    ds = pydicom.dcmread(path)
    ds.private_block(0x2005, "Philips MR Imaging DD 001", create=True).add_new(0x0E, "FL", scale)
    ds.save_as(path)


def test_philips_classic_files_scaled_differently_are_noted(tmp_path):
    """Each file keeps its own factors (dcm2niix too rescales each file by its own slope and
    intercept before it applies the first file's Philips scaling)."""
    _philips(tmp_path, 1, 0.0, 10, 2.0, 1.0, 4.0)
    _philips(tmp_path, 2, 4.0, 10, 3.0, 0.0, 5.0)
    [im] = miox.load(tmp_path)
    assert np.allclose(im.data[:, :, 0], (10 * 2.0 + 1.0) / (2.0 * 4.0))
    assert np.allclose(im.data[:, :, 1], (10 * 3.0) / (3.0 * 5.0))
    assert ("scale factors (RescaleSlope, RescaleIntercept, MRScaleSlope) differ between files "
            "(2 sets): each file's own applied") in im.provenance.notes


def test_philips_classic_files_scaled_alike_have_no_note(tmp_path):
    _philips(tmp_path, 1, 0.0, 10, 2.0, 1.0, 4.0)
    _philips(tmp_path, 2, 4.0, 12, 2.0, 1.0, 4.0)
    [im] = miox.load(tmp_path)
    assert np.allclose(im.data[:, :, 1], (12 * 2.0 + 1.0) / 8.0)
    assert not any(note.startswith("scale factors") for note in im.provenance.notes)


#**************************************************************************************************#
#                                             GE Signa                                             #
#**************************************************************************************************#
def _move(path, shift):
    """Moves a Genesis 5.x slice by ``shift`` (RAS mm)."""
    blob = bytearray(path.read_bytes())
    base = GeHeader.SUITE_LENGTH + GeHeader.EXAM_LENGTH + GeHeader.SERIES_LENGTH
    for corner in ("tlhc", "trhc", "brhc"):
        for axis, offset in zip("ras", shift, strict=True):
            at = base + GeHeader.IMAGE[f"{corner}_{axis}"][1]
            (value,) = struct.unpack_from(">f", blob, at)
            struct.pack_into(">f", blob, at, value + offset)
    path.write_bytes(blob)


@pytest.mark.data
def test_ge_repeated_slice_position_is_split(public_data, tmp_path):
    files = ge5_copy(public_data, tmp_path / "ge")
    shutil.copy(files[2], files[2].with_name("113766.003.099"))  # echo 1 at the middle position
    images = miox.load(files[0])
    assert [im.shape for im in images] == [(4, 4, 3), (4, 4, 1)]
    assert [im.name[-2:] for im in images] == ["_1", "_2"]
    assert np.array_equal(images[1].data[:, :, 0], images[0].data[:, :, 1])
    assert np.allclose(images[1].affine[:3, 3], images[0].affine[:3, 3] + images[0].affine[:3, 2])
    assert "stack 2 of 2: slice positions repeat in this series and echo, split into stacks" \
        in images[1].provenance.notes


@pytest.mark.data
def test_ge_same_depth_other_in_plane_position_is_split(public_data, tmp_path):
    files = ge5_copy(public_data, tmp_path / "ge")
    moved = files[2].with_name("113766.003.099")
    shutil.copy(files[2], moved)
    ex = GeHeader(files[2]).axes()[0]
    _move(moved, 100 * ex)
    images = miox.load(files[0])
    assert [im.shape for im in images] == [(4, 4, 3), (4, 4, 1)]
    offset = images[1].affine[:3, 3] - (images[0].affine[:3, 3] + images[0].affine[:3, 2])
    assert np.allclose(offset, 100 * ex, atol=1e-3)


@pytest.mark.data
def test_ge_missing_slice_is_noted(public_data, tmp_path):
    files = ge5_copy(public_data, tmp_path / "ge")
    [whole] = miox.load(files[0])
    moved = files[4].with_name("113766.003.099")  # echo 1, two steps before the first slice
    shutil.copy(files[4], moved)
    _move(moved, -2 * whole.affine[:3, 2])
    [im] = miox.load(files[0])
    assert im.shape == (4, 4, 4)
    step = float(np.linalg.norm(whole.affine[:3, 2]))
    assert f"missing slices? 1 position(s) of the {step:g} mm grid hold no slice" \
        in im.provenance.notes


#**************************************************************************************************#
#                                         GIFTI and AFNI                                           #
#**************************************************************************************************#
def test_gifti_label_arrays_of_one_name_are_stacked(tmp_path):
    first, second = np.array([0, 1, 1, 2], np.int32), np.array([2, 2, 0, 1], np.int32)
    image = nib.gifti.GiftiImage(darrays=[
        nib.gifti.GiftiDataArray(values, intent="NIFTI_INTENT_LABEL", datatype="NIFTI_TYPE_INT32")
        for values in (first, second)])
    nib.save(image, tmp_path / "two.label.gii")
    [surface] = miox.load(tmp_path / "two.label.gii")
    values = surface.labels["label"]["values"]
    assert values.shape == (4, 2)
    assert np.array_equal(values, np.column_stack([first, second]))


def test_gifti_single_label_array_stays_one_column(tmp_path):
    labels = np.array([0, 1, 1, 2], np.int32)
    image = nib.gifti.GiftiImage(darrays=[nib.gifti.GiftiDataArray(
        labels, intent="NIFTI_INTENT_LABEL", datatype="NIFTI_TYPE_INT32")])
    nib.save(image, tmp_path / "one.label.gii")
    [surface] = miox.load(tmp_path / "one.label.gii")
    assert np.array_equal(surface.labels["label"]["values"], labels)


def test_afni_parameter_rows_are_refused(tmp_path):
    path = tmp_path / "motion.param.1D"
    path.write_text("# 3dAllineate parameters:\n"
                    "# x-shift  y-shift  z-shift$ z-angle  x-angle$ y-angle$ x-scale$ y-scale$ "
                    "z-scale$ y/x-shear$ z/x-shear$ z/y-shear$\n"
                    + " 0.1 0.2 0.3 1.0 0.5 0.2 1.0 1.0 1.0 0.0 0.0 0.0\n")
    with pytest.raises(ReaderError, match="rows of 12 parameters .* not 3 x 4 matrices"):
        miox.load(path)


def test_afni_matrix_rows_with_comments_are_read(tmp_path):
    path = tmp_path / "reg.aff12.1D"
    path.write_text("# 3dAllineate matrices (DICOM-to-DICOM, row-by-row):\n"
                    " 1 0 0 5 0 1 0 6 0 0 1 7\n")
    [transform] = miox.load(path)
    assert np.allclose(transform.matrix[:3, 3], [5, 6, 7])
