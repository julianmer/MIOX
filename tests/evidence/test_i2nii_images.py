####################################################################################################
#                                     test_i2nii_images.py                                         #
####################################################################################################
#                                                                                                  #
# Authors: J. P. Merkofer (j.p.merkofer@tue.nl)                                                    #
#                                                                                                  #
# Created: 13/10/26                                                                                #
#                                                                                                  #
# Purpose: One GE scan converted to many formats (i2nii test data, BSD-2): the Stimulate and       #
#          SIVIC IDF files put every voxel at the world position the MetaImage and MGH files put   #
#          it (their grids differ by whole-voxel flips only), and the NRRD file states the keys    #
#          of the DICOM series it was written from.                                                #
#                                                                                                  #
####################################################################################################


#*************#
#   imports   #
#*************#
from __future__ import annotations

import numpy as np
import pydicom
import pytest

# own
import miox
from tests.conftest import PUBLIC_DATA

TEST = PUBLIC_DATA / "i2nii" / "test"


@pytest.mark.parametrize("name", ["spr.spr", "spr.sdt", "sivic.idf", "sivic.int2"])
@pytest.mark.parametrize("reference", ["mha.mha", "mgh.mgz"])
def test_voxels_sit_where_the_reference_puts_them(name, reference):
    if not (TEST / name).exists():
        pytest.skip("i2nii test data not fetched")
    image, ref = miox.load(TEST / name)[0], miox.load(TEST / reference)[0]
    index = np.linalg.inv(ref.affine) @ image.affine  # our voxel index -> reference voxel index
    assert np.allclose(index, np.round(index), atol=1e-3)
    index = np.round(index).astype(int)
    ijk = np.indices(image.data.shape).reshape(3, -1)
    there = index[:3, :3] @ ijk + index[:3, 3:4]
    assert np.array_equal(np.asarray(image.data)[tuple(ijk)].astype(np.int64),
                          np.asarray(ref.data)[tuple(there)].astype(np.int64))


def test_nrrd_states_the_keys_of_its_dicom_source():
    """dcm2niix wrote nrrd.nhdr from the DICOM series beside it, with eleven of its elements as
    "DICOM_group_element_keyword" pairs (times in ms as in DICOM) and the slice thickness as the
    thickness of the third axis: the keys equal those of the series, text with "_" where the
    DICOM value has a space or a backslash."""
    if not (TEST / "nrrd.nhdr").exists() or not (TEST / "DICOM/DICOM/001.dcm").exists():
        pytest.skip("i2nii test data not fetched")
    nrrd, dicom = miox.load(TEST / "nrrd.nhdr")[0], miox.load(TEST / "DICOM")[0]
    same = ("Modality", "Manufacturer", "ScanOptions", "MRAcquisitionType", "RepetitionTime",
            "EchoTime", "FieldStrength", "ExcitationFlipAngle", "SliceThickness")
    assert {key: nrrd.meta[key] for key in same} == {key: dicom.meta[key] for key in same}
    assert (nrrd.meta["RepetitionTime"], nrrd.meta["EchoTime"]) == (2.628, 0.04)
    for key in ("ManufacturersModelName", "SoftwareVersions"):
        assert nrrd.meta[key] == dicom.meta[key].replace(" ", "_").replace("\\", "_")
    stated = pydicom.dcmread(TEST / "DICOM/DICOM/001.dcm", stop_before_pixels=True)
    assert nrrd.meta["NumberOfAverages"] == int(stated.NumberOfAverages) == 1
    assert len(nrrd.meta.vendor["keys"]) == 11  # every pair of the file gives a key


def test_idf_states_the_keys_of_its_dicom_source():
    """sivic.idf was written from the DICOM series beside it: its "studyid" is the series' patient
    ID, its "study #" the study ID, and series number, position, coil and slice thickness are
    those of the series."""
    if not (TEST / "sivic.idf").exists() or not (TEST / "DICOM/DICOM/001.dcm").exists():
        pytest.skip("i2nii test data not fetched")
    idf, dicom = miox.load(TEST / "sivic.idf")[0], miox.load(TEST / "DICOM")[0]
    same = ("PatientID", "SeriesNumber", "PatientPosition", "SliceThickness")
    assert {key: idf.meta[key] for key in same} == {key: dicom.meta[key] for key in same}
    stated = pydicom.dcmread(TEST / "DICOM/DICOM/001.dcm", stop_before_pixels=True)
    assert idf.meta["PatientID"] == stated.PatientID != stated.StudyID
    assert idf.meta["StudyID"] == stated.StudyID == "1897"
    assert idf.meta["RxCoil"] == stated.ReceiveCoilName == "8HRBRAIN"
    assert idf.meta["PatientPosition"] == "HFS" and idf.meta["SeriesNumber"] == 15
    # the comment line holds the series description and the study date (month first), no time
    assert stated.SeriesDescription in idf.meta.vendor["header"]["lines"][9]
    assert (stated.StudyDate, idf.meta.vendor["header"]["lines"][9][-10:]) == (
        "20070205", "02/05/2007")
    assert "StudyDateTime" not in idf.meta
