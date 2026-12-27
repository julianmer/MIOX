####################################################################################################
#                                          test_images.py                                          #
####################################################################################################
#                                                                                                  #
# Authors: J. P. Merkofer (j.p.merkofer@tue.nl)                                                    #
#                                                                                                  #
# Created: 02/10/26                                                                                #
#                                                                                                  #
# Purpose: Image readers on synthetic files: NIfTI with a BIDS sidecar, MGH units, the attributes  #
#          of the MINC standard, the written PAR patient position. No test data needed.            #
#                                                                                                  #
####################################################################################################


#*************#
#   imports   #
#*************#
from __future__ import annotations

import json

import h5py
import nibabel as nib
import numpy as np
import pytest

# own
import miox
from miox.readers.nibabel_image import NibabelImageReader


def test_nifti_with_bids_sidecar(tmp_path):
    affine = np.diag([2.0, 2.0, 3.0, 1.0])
    data = np.arange(24, dtype=np.int16).reshape(2, 3, 4)
    nib.Nifti1Image(data, affine).to_filename(tmp_path / "t1.nii.gz")
    sidecar = {"EchoTime": 0.003, "RepetitionTime": 2.3, "FlipAngle": 9,
               "MagneticFieldStrength": 3, "ImagingFrequency": 123.2, "SliceThickness": 3,
               "NotAStandardField": "kept"}
    (tmp_path / "t1.json").write_text(json.dumps(sidecar))
    [im] = miox.load(tmp_path / "t1.nii.gz")
    assert isinstance(im, miox.MRImage) and im.shape == (2, 3, 4) and im.voxel_sizes == (2, 2, 3)
    assert np.array_equal(im.data, data) and np.allclose(im.affine, affine)
    assert im.meta["ExcitationFlipAngle"] == 9 and im.meta["FieldStrength"] == 3
    assert im.meta["SpectrometerFrequency"] == [123.2] and im.meta["SliceThickness"] == 3
    assert im.meta.source["EchoTime"] == "BIDS sidecar: EchoTime"
    assert "NotAStandardField" not in im.meta
    assert im.meta.vendor["sidecar"]["NotAStandardField"] == "kept"


def test_mgh_units(tmp_path):
    img = nib.MGHImage(np.zeros((2, 2, 2), np.float32), np.eye(4))
    img.header["tr"], img.header["te"], img.header["ti"] = 2300.0, 2.98, 900.0
    img.header["flip_angle"] = np.radians(9.0)
    img.to_filename(tmp_path / "t1.mgz")
    [im] = miox.load(tmp_path / "t1.mgz")
    assert im.meta["RepetitionTime"] == pytest.approx(2.3)
    assert im.meta["EchoTime"] == pytest.approx(0.00298)
    assert im.meta["InversionTime"] == pytest.approx(0.9)
    assert im.meta["ExcitationFlipAngle"] == pytest.approx(9.0)


def test_minc_standard_attributes(tmp_path):
    """The attributes the MINC standard defines: times in s, the frequency in Hz, the start as
    YYYYMMDD HHMMSS, enumerations with their padding; other attributes give no key."""
    info = {
        "patient": {"full_name": b"DOE^JOHN ", "identification": b"P1", "birthdate": b"19700131",
                    "sex": b"male__", "age": 52.0, "weight": 70, "size": 1.8},
        "study": {"start_time": b"20220131 101112.250000", "study_id": b"S7",
                  "modality": b"MRI__", "manufacturer": b"ACME", "device_model": b"One",
                  "institution": b"Hospital", "department": b"Radiology", "station_id": b"MR1",
                  "referring_physician": b"Dr. X"},
        "acquisition": {"protocol": b"t1_mprage", "scanning_sequence": b"GR", "flip_angle": 9.0,
                        "repetition_time": 2.3, "echo_time": 0.00298, "inversion_time": 0.9,
                        "num_averages": 2.0, "imaging_frequency": 123255187.0},
    }
    with h5py.File(tmp_path / "t1.mnc", "w") as fh:
        root = fh.create_group("minc-2.0")
        for name in ("xspace", "yspace", "zspace"):
            axis = root.create_dataset(f"dimensions/{name}", data=0)
            axis.attrs.update({"length": 2, "step": 1.0, "start": 0.0})
        image = root.create_dataset("image/0/image", data=np.zeros((2, 2, 2), np.uint8))
        image.attrs["dimorder"] = np.bytes_(b"zspace,yspace,xspace")
        image.attrs["valid_range"] = [0.0, 255.0]
        root.create_dataset("image/0/image-min", data=0.0)
        root.create_dataset("image/0/image-max", data=1.0)
        for variable, attributes in info.items():
            stored = root.create_dataset(f"info/{variable}", data=0).attrs
            for name, value in attributes.items():  # text as MINC stores it: fixed-length bytes
                stored[name] = np.bytes_(value) if isinstance(value, bytes) else value
    [im] = miox.load(tmp_path / "t1.mnc")
    expected = {
        "PatientName": "DOE^JOHN", "PatientID": "P1", "PatientDoB": "19700131", "PatientSex": "M",
        "PatientAge": 52.0, "PatientWeight": 70.0, "PatientHeight": 1.8,
        "StudyDateTime": "2022-01-31T10:11:12.250000", "StudyID": "S7", "Modality": "MR",
        "Manufacturer": "ACME", "ManufacturersModelName": "One", "InstitutionName": "Hospital",
        "InstitutionalDepartmentName": "Radiology", "StationName": "MR1",
        "ReferringPhysicianName": "Dr. X", "ProtocolName": "t1_mprage", "ScanningSequence": "GR",
        "RepetitionTime": 2.3, "EchoTime": 0.00298, "InversionTime": 0.9, "NumberOfAverages": 2,
        "SpectrometerFrequency": [123.255187],
    }
    assert dict(im.meta) == expected and type(im.meta["NumberOfAverages"]) is int
    assert im.meta.fields["EchoTime"] == "header/info/acquisition/echo_time"
    assert im.meta.vendor["header"]["info/acquisition"]["flip_angle"] == 9.0


def test_minc_attributes_that_state_nothing():
    """MINC 1 keeps the variables at the top. Empty text, numbers that are not positive, a
    fraction of an average, a date without a time and unknown enumeration values set no key;
    an age written as text is kept as written."""
    header = {
        "patient": {"full_name": "  ", "age": "034Y", "weight": 0.0, "sex": "unknown",
                    "birthdate": 19700131},
        "study": {"start_time": "20220131", "modality": "label", "study_id": ""},
        "acquisition": {"repetition_time": -1.0, "echo_time": "0.003", "num_averages": 1.5,
                        "inversion_time": 0, "imaging_frequency": 0.0},
    }
    values = NibabelImageReader()._minc_values(header, "")
    assert values == {"PatientAge": ("034Y", "header/patient/age", "MINC patient/age")}


@pytest.mark.parametrize(
    "text,code",
    [("Head First Supine", "HFS"), ("Feet First Prone", "FFP"),
     ("Head First Decubitus Right", "HFDR"), ("sideways", "")],
)
def test_written_patient_position(text, code):
    assert NibabelImageReader()._position(text) == code


def test_bruker_2dseq_frames_groups_and_geometry(tmp_path):
    from miox.readers.bruker_2dseq import Bruker2dseq

    visu = {
        "VisuCoreSize": [4, 3],
        "VisuCoreDimDesc": ["spatial", "spatial"],
        "VisuCoreExtent": [8.0, 6.0],
        "VisuCoreFrameCount": 6,
        "VisuCoreFrameType": "MAGNITUDE_IMAGE",
        "VisuCoreWordType": "_16BIT_SGN_INT",
        "VisuCoreByteOrder": "littleEndian",
        "VisuCoreDataSlope": [0.5] * 6,
        "VisuCoreDataOffs": [1.0] * 6,
        "VisuFGOrderDesc": [[3, "<FG_SLICE>", "<>", 0, 2], [2, "<FG_ECHO>", "<>", 2, 1]],
        "VisuCoreOrientation": [[1, 0, 0, 0, 1, 0, 0, 0, 1]] * 6,
        "VisuCorePosition": [[0, 0, float(k)] for k in (0, 2, 4)] * 2,
        "VisuCoreSlicePacksSlices": [[0, 3]],
    }
    path = tmp_path / "2dseq"
    try:
        np.arange(6 * 12, dtype="<i2").tofile(path)
        d = Bruker2dseq(path, visu)
        frames = d.frames()
        assert frames.shape == (6, 3, 4) and frames[0, 0, 1] == 1 * 0.5 + 1.0
        assert d.groups() == [("FG_SLICE", 3), ("FG_ECHO", 2)] and d.spacing() == [2.0, 2.0]
        assert d.slice_packs() == [(0, 3)] and d.spectral_axis() is None
        assert np.allclose(d.position(5), [0, 0, 4]) and not d.transposed(0)
    finally:
        path.unlink(missing_ok=True)
