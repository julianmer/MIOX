####################################################################################################
#                                      test_review_images.py                                       #
####################################################################################################
#                                                                                                  #
# Authors: J. P. Merkofer (j.p.merkofer@tue.nl)                                                    #
#                                                                                                  #
# Created: 02/12/26                                                                                #
#                                                                                                  #
# Purpose: Edge cases of the image readers on synthetic files: DICOM series with duplicate files,  #
#          mixed pixel spacing, uneven or missing slices, a zero inversion time, a mosaic without  #
#          CSA header or cut pixel data; DICOM times and date-times; GE Signa slices of another    #
#          orientation or at a repeated position; 2-D NRRD colour images, MRtrix scaling,          #
#          MetaImage ElementSize, damaged NIfTI side files and VTK images with several arrays.     #
#                                                                                                  #
####################################################################################################


#*************#
#   imports   #
#*************#
from __future__ import annotations

import os
import shutil
import struct

import nibabel as nib
import numpy as np
import pydicom
import pytest

# own
import miox
from miox.readers.base import ReaderError
from miox.readers.dicom_derived import seconds_of_day
from miox.readers.ge_signa import GeHeader
from tests.readers.test_dicom_images import _series, _slice


#**************************************************************************************************#
#                                           DICOM images                                           #
#**************************************************************************************************#
def test_dicom_duplicate_instances_are_skipped(tmp_path):
    """Every file twice (same SOPInstanceUID) is the same series, not twice the volumes."""
    _series(tmp_path)
    for path in sorted(tmp_path.iterdir()):
        shutil.copy(path, path.with_name(f"copy_{path.name}"))
    [im] = miox.load(tmp_path)
    assert im.shape == (3, 2, 2, 2)
    assert "4 duplicate instances skipped" in im.provenance.notes


def test_dicom_pixel_spacing_splits_images(tmp_path):
    for number, (z, spacing) in enumerate([(5.0, [2.0, 3.0]), (9.0, [2.0, 3.0]),
                                           (5.0, [1.0, 1.0]), (9.0, [1.0, 1.0])], 1):
        _slice(tmp_path, number, z, 1, np.full((2, 3), number), PixelSpacing=spacing)
    images = miox.load(tmp_path)
    sizes = sorted(tuple(np.round(im.voxel_sizes, 3).tolist()) for im in images)
    assert sizes == [(1.0, 1.0, 4.0), (3.0, 2.0, 4.0)]


def test_dicom_uneven_slice_positions_are_noted(tmp_path):
    for number, z in enumerate((0.0, 4.0, 12.0, 16.0), 1):
        _slice(tmp_path, number, z, 1, np.full((2, 3), number))
    [im] = miox.load(tmp_path)
    assert im.shape == (3, 2, 4)
    assert "uneven slice positions: steps 4 to 8 mm; mean spacing used" in im.provenance.notes
    (tmp_path / "even").mkdir()
    _series(tmp_path / "even")
    [even] = miox.load(tmp_path / "even")
    assert not any(note.startswith("uneven") for note in even.provenance.notes)


@pytest.mark.parametrize("stated, expected", [(0.0, None), (300.0, 0.3)])
def test_dicom_inversion_time_zero_is_left_out(tmp_path, stated, expected):
    path = _slice(tmp_path, 1, 0.0, 1, np.zeros((2, 3)), InversionTime=stated)
    [im] = miox.load(path)
    assert im.meta.get("InversionTime") == (pytest.approx(expected) if expected else None)


def test_dicom_mosaic_without_csa_header(tmp_path):
    path = _slice(tmp_path, 1, 0.0, 1, np.zeros((4, 6)),
                  ImageType=["ORIGINAL", "PRIMARY", "M", "MOSAIC"])
    with pytest.raises(ReaderError, match="Siemens mosaic without CSA image header: the tiles "
                                          "cannot be cut"):
        miox.load(path)


def test_dicom_incomplete_last_volume_is_named(tmp_path):
    number = 0
    for volume, positions in ((1, (0.0, 4.0, 8.0)), (2, (0.0, 4.0))):
        for z in positions:
            number += 1
            _slice(tmp_path, number, z, volume, np.zeros((2, 3)))
    [im] = miox.load(tmp_path)
    assert im.shape == (3, 2, 3)
    assert any(n.startswith("last volume incomplete (2 of 3 slices)") for n in im.provenance.notes)


def test_dicom_undecoded_pixel_data_names_the_reason(tmp_path):
    path = _slice(tmp_path, 1, 0.0, 1, np.zeros((2, 3)))
    ds = pydicom.dcmread(path)
    ds.PixelData = ds.PixelData[:6]
    ds.save_as(path)
    with pytest.raises(ReaderError, match=r"not decoded: \S"):
        miox.load(path)


@pytest.mark.parametrize("text, date_time, expected", [
    ("123456.5", False, 45296.5),
    ("1234", False, 45240.0),
    ("12", False, 43200.0),
    ("", False, None),
    ("12:34:56", False, None),
    ("20230101123456.25", True, 45296.25),
    ("202301011234", True, 45240.0),
    ("20230101123456+0100", True, 45296.0),
    ("20230101123456.5-0500", True, 45296.5),
    ("20230101", True, None),
    ("20230101+0100", True, None),
])
def test_seconds_of_day(text, date_time, expected):
    assert seconds_of_day(text, date_time=date_time) == expected


#**************************************************************************************************#
#                                             GE Signa                                             #
#**************************************************************************************************#
GE5 = "itk_ge/test_ge5"  # Genesis 5.x: two echoes at three positions, one file each


def ge5_copy(public_data, folder):
    folder.mkdir()
    files = sorted((public_data / GE5).iterdir())
    for path in files:
        shutil.copy(path, folder / path.name)
    return [folder / path.name for path in files]


@pytest.mark.data
def test_ge_slice_of_another_orientation_is_not_stacked(public_data, tmp_path):
    files = ge5_copy(public_data, tmp_path / "ge")
    blob = bytearray(files[4].read_bytes())  # echo 1 at the last position
    base = GeHeader.SUITE_LENGTH + GeHeader.EXAM_LENGTH + GeHeader.SERIES_LENGTH
    corners = {"tlhc": (0, 130, 130), "trhc": (0, -130, 130), "brhc": (0, -130, -130)}
    for corner, values in corners.items():  # a sagittal plane
        for axis, value in zip("ras", values, strict=True):
            struct.pack_into(">f", blob, base + GeHeader.IMAGE[f"{corner}_{axis}"][1], value)
    files[4].write_bytes(blob)
    [axial] = miox.load(files[0])
    assert axial.shape == (4, 4, 2)
    [sagittal] = miox.load(files[4])
    assert sagittal.shape == (4, 4, 1)


@pytest.mark.data
def test_ge_unreadable_sibling_is_passed_over(public_data, tmp_path):
    files = ge5_copy(public_data, tmp_path / "ge")
    [whole] = miox.load(files[0])
    sibling = files[0].with_name("113766.003.099")
    shutil.copy(files[2], sibling)
    sibling.chmod(0)
    try:
        if os.access(sibling, os.R_OK):
            pytest.skip("files stay readable for this user")
        [im] = miox.load(files[0])
    finally:
        sibling.chmod(0o644)
    assert im.shape == whole.shape and np.array_equal(im.data, whole.data)


@pytest.mark.data
def test_ge_repeated_slice_position_is_split(public_data, tmp_path):
    files = ge5_copy(public_data, tmp_path / "ge")
    shutil.copy(files[2], files[2].with_name("113766.003.099"))  # echo 1 at the middle position
    assert [im.shape for im in miox.load(files[0])] == [(4, 4, 3), (4, 4, 1)]


def test_ge_genesis_v2_image_fields_do_not_overlap():
    tables = GeHeader.IMAGE | GeHeader.MR_IMAGE
    fields = sorted((offset, name) for name, offset in GeHeader.V2_IMAGE.items())
    for (offset, name), (following, _) in zip(fields, fields[1:], strict=False):
        spec = tables[name]
        size = spec[2] if spec[0] == "s" else struct.calcsize(spec[0])
        assert offset + size <= following, name


#**************************************************************************************************#
#                                     NRRD, MRtrix, MetaImage                                      #
#**************************************************************************************************#
def test_nrrd_two_dimensional_rgb_keeps_its_channels_last(tmp_path):
    rgb = np.arange(3 * 4 * 5, dtype=np.uint8)  # (y, x, c) in C order: the colour fastest
    path = tmp_path / "rgb.nrrd"
    path.write_bytes(b"NRRD0004\ntype: uchar\ndimension: 3\nsizes: 3 4 5\n"
                     b"kinds: RGB-color domain domain\nencoding: raw\nspacings: nan 0.5 0.5\n\n"
                     + rgb.tobytes())
    [im] = miox.load(path)
    assert im.data.shape == (4, 5, 1, 3) and im.dims == ("i", "j", "k", "rgb")
    assert np.array_equal(im.data[:, :, 0], rgb.reshape(5, 4, 3).transpose(1, 0, 2))
    assert np.allclose(im.voxel_sizes, [0.5, 0.5, 1.0])


def test_mrtrix_scaling_is_applied(tmp_path):
    stored = np.arange(8, dtype="<i2")
    header = "\n".join(["mrtrix image", "dim: 2,2,2", "vox: 1,1,1", "layout: +0,+1,+2",
                        "datatype: Int16LE", "scaling: 10,0.5", "file: . 256", "END", ""])
    (tmp_path / "sc.mif").write_bytes(header.encode().ljust(256, b"\n") + stored.tobytes())
    [im] = miox.load(tmp_path / "sc.mif")
    assert im.data.dtype.kind == "f"
    assert np.allclose(im.data.ravel(order="F"), 10 + 0.5 * stored)
    assert im.meta.vendor["header"]["scaling"] == ["10,0.5"]


def test_metaimage_element_size_without_element_spacing(tmp_path):
    path = tmp_path / "size.mha"
    path.write_bytes(b"ObjectType = Image\nNDims = 3\nDimSize = 2 2 2\nElementSize = 2 3 4\n"
                     b"ElementType = MET_UCHAR\nElementDataFile = LOCAL\n" + bytes(8))
    [im] = miox.load(path)
    assert np.allclose(im.voxel_sizes, [2, 3, 4])


#**************************************************************************************************#
#                                        NIfTI side files                                          #
#**************************************************************************************************#
def nifti(folder, shape, **side_files):
    nib.save(nib.Nifti1Image(np.zeros(shape, np.int16), np.eye(4)), folder / "im.nii")
    for suffix, text in side_files.items():
        (folder / f"im.{suffix}").write_text(text)
    [im] = miox.load(folder / "im.nii")
    return im


@pytest.mark.parametrize("text, reason", [('{"EchoTime": 0.03,}', "sidecar not read: "),
                                          ("[1, 2]", "sidecar not read: list")])
def test_nifti_damaged_sidecar_is_noted(tmp_path, text, reason):
    im = nifti(tmp_path, (2, 2, 2), json=text)
    assert im.shape == (2, 2, 2) and "EchoTime" not in im.meta
    assert any(note.startswith(reason) for note in im.provenance.notes)


def test_nifti_diffusion_tables_that_are_no_numbers(tmp_path):
    im = nifti(tmp_path, (2, 2, 2, 3), bval="0 1000 1000\n", bvec="0 1 0\n0 0 x\n0 0 1\n")
    assert "DiffusionBValue" not in im.meta
    assert any(note.startswith("im.bval and im.bvec not read: ") for note in im.provenance.notes)


def test_nifti_diffusion_values_must_match_the_volumes(tmp_path):
    im = nifti(tmp_path, (2, 2, 2, 3), bval="0 1000\n", bvec="0 1\n0 0\n0 0\n")
    assert "DiffusionBValue" not in im.meta
    assert "diffusion values left out: 2 b-values for 3 volumes" in im.provenance.notes


def test_nifti_single_volume_diffusion_table_is_noted(tmp_path):
    im = nifti(tmp_path, (2, 2, 2), bval="1000\n", bvec="1\n0\n0\n")
    assert "DiffusionBValue" not in im.meta
    assert any(note.startswith("diffusion values left out: ") for note in im.provenance.notes)


#**************************************************************************************************#
#                                            VTK legacy                                            #
#**************************************************************************************************#
def test_vtk_image_takes_its_scalars_before_other_arrays(tmp_path):
    path = tmp_path / "grid.vtk"
    path.write_text("# vtk DataFile Version 3.0\ntest\nASCII\nDATASET STRUCTURED_POINTS\n"
                    "DIMENSIONS 2 2 1\nORIGIN 0 0 0\nSPACING 1 1 1\nPOINT_DATA 4\n"
                    "FIELD FieldData 1\nlabels 1 4 int\n9 9 9 9\n"
                    "SCALARS image float 1\nLOOKUP_TABLE default\n1 2 3 4\n")
    [im] = miox.load(path)
    assert im.meta.vendor["array"] == "image" and im.meta.vendor["other_arrays"] == ["labels"]
    assert np.array_equal(im.data[:, :, 0], [[1, 3], [2, 4]])
