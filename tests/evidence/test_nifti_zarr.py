####################################################################################################
#                                       test_nifti_zarr.py                                         #
####################################################################################################
#                                                                                                  #
# Authors: J. P. Merkofer (j.p.merkofer@tue.nl)                                                    #
#                                                                                                  #
# Created: 13/10/26                                                                                #
#                                                                                                  #
# Purpose: NIfTI-Zarr stores of nifti-zarr-py (MIT) against the NIfTI files they were written      #
#          from (NIfTI-1 and NIfTI-2): the same voxels and affine; files inside a store are not    #
#          taken for files of their own; a store written in zarr format 3 reads the same way.      #
#                                                                                                  #
####################################################################################################


#*************#
#   imports   #
#*************#
from __future__ import annotations

import nibabel as nib
import numpy as np
import pytest

# own
import miox
from tests.conftest import PUBLIC_DATA

DATA = PUBLIC_DATA / "nifti_zarr_py" / "tests" / "data"


@pytest.mark.parametrize("name", ["example4d", "example_nifti2"])
def test_store_equals_its_nifti_source(name):
    store = DATA / f"{name}.nii.zarr"
    if not store.is_dir():
        pytest.skip("nifti-zarr-py data not fetched")
    assert miox.sniff(store).format == miox.Format.NIFTI_ZARR
    image = miox.load(store)[0]
    source = nib.load(DATA / f"{name}.nii.gz")
    assert np.array_equal(image.data, np.asanyarray(source.dataobj))
    assert np.allclose(image.affine, source.affine)
    assert miox.sniff(store / "nifti" / "0").format == miox.Format.UNKNOWN


def test_zarr_format_3_store(tmp_path):
    zarr = pytest.importorskip("zarr")
    data = np.arange(4 * 3 * 2 * 2, dtype=np.int16).reshape(4, 3, 2, 2)
    affine = np.diag([2.0, 2.0, 3.0, 1.0])
    affine[:3, 3] = (-4.0, 5.0, 6.0)
    header = nib.Nifti1Image(data, affine).header
    store = tmp_path / "small.nii.zarr"
    group = zarr.open_group(store, mode="w", zarr_format=3)
    group.attrs["multiscales"] = [{"datasets": [{"path": "0"}]}]
    level = np.ascontiguousarray(data.transpose(3, 2, 1, 0))  # (t, z, y, x)
    group.create_array("0", shape=level.shape, dtype=level.dtype)[:] = level
    raw = np.frombuffer(header.binaryblock, np.uint8)
    group.create_array("nifti", shape=raw.shape, dtype=raw.dtype)[:] = raw
    assert miox.sniff(store).format == miox.Format.NIFTI_ZARR
    image = miox.load(store)[0]
    assert np.array_equal(image.data, data)
    assert np.allclose(image.affine, affine)
