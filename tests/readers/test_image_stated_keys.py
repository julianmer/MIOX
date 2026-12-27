####################################################################################################
#                                    test_image_stated_keys.py                                     #
####################################################################################################
#                                                                                                  #
# Authors: J. P. Merkofer (j.p.merkofer@tue.nl)                                                    #
#                                                                                                  #
# Created: 27/12/26                                                                                #
#                                                                                                  #
# Purpose: The keys the headers of GE Genesis images, Philips PAR/REC and UCSF image descriptors   #
#          state: patient, study, times, coil, position and the scan's duration.                   #
#                                                                                                  #
####################################################################################################


#*************#
#   imports   #
#*************#
from __future__ import annotations

import struct

import numpy as np
import pytest

# own
import miox
from miox.readers.ge_signa import GeHeader

#**************************************************************************************************#
#                                           GE Genesis                                             #
#**************************************************************************************************#
STUDY_UID = bytes.fromhex("2b3b951b22472ab3")  # 1.2.840.113619.2, a digit or dot per half byte
EXAM = {
    "exam_number": 6451, "patient_age": 24, "patient_age_notation": 0, "exam_datetime": 891890978,
    "referring_physician": b"B692", "requisition_number": b"R123", "exam_type": b"MR",
    "unique_system_id": b"000000319356UMR1", "study_uid": STUDY_UID, "operator": b"TB",
}
IMAGE = {
    "actual_datetime": 891892464, "scan_duration_us": 342.5e6, "slice_thickness": 5.0,
    "matrix_x": 2, "matrix_y": 2, "pixel_size_x": 1.0, "pixel_size_y": 1.0, "tlhc_r": 1.0,
    "tlhc_a": 1.0, "trhc_r": -1.0, "trhc_a": 1.0, "brhc_r": -1.0, "brhc_a": -1.0,
    "frequency_direction": 2, "scan_spacing": 1.5, "receive_gain_1": 6, "receive_gain_2": 15,
    "transmit_gain": 87, "prescan_r1": 5, "prescan_r2": 14, "auto_transmit_gain": 86,
    "auto_transmit_frequency": 638896340,
}


def genesis(path, exam=(), image=()):
    """A Genesis 5.x file of one 2 x 2 slice: suite, exam, series and image blocks, pixels."""
    h = GeHeader
    blob = bytearray(h.SUITE_LENGTH + h.EXAM_LENGTH + h.SERIES_LENGTH + h.IMAGE_LENGTH + 8)
    blob[7:12] = b"SIGNA"
    blocks = (
        (h.EXAM, h.SUITE_LENGTH, EXAM | dict(exam)),
        (h.IMAGE | h.MR_IMAGE, len(blob) - 8 - h.IMAGE_LENGTH, IMAGE | dict(image)),
    )
    for table, base, values in blocks:
        for name, value in values.items():
            fmt, offset = table[name][0], base + table[name][1]
            if isinstance(value, bytes):
                blob[offset : offset + len(value)] = value
            else:
                struct.pack_into(">" + fmt.replace("t", "i"), blob, offset, value)
    path.write_bytes(blob)
    return miox.load(path)[0].meta


def test_genesis_exam_block_keys(tmp_path):
    m = genesis(tmp_path / "I.001")
    assert m["StudyID"] == "6451" and m.fields["StudyID"] == "exam/exam_number"
    assert m["PatientAge"] == 24 and m.fields["PatientAge"] == "exam/patient_age"
    assert m["StudyDateTime"] == "1998-04-06T19:29:38"
    assert m.fields["StudyDateTime"] == "exam/exam_datetime"
    assert m["ReferringPhysicianName"] == "B692"
    assert m["AccessionNumber"] == "R123"
    assert m.fields["AccessionNumber"] == "exam/requisition_number"
    assert m["StudyInstanceUID"] == "1.2.840.113619.2"
    assert m.vendor["exam"]["study_uid"] == m["StudyInstanceUID"]
    assert m["DeviceSerialNumber"] == "000000319356UMR1"
    assert m["OperatorsName"] == "TB" and m.fields["OperatorsName"] == "exam/operator"


def test_genesis_image_block_keys(tmp_path):
    m = genesis(tmp_path / "I.001")
    assert m["AcquisitionDateTime"] == "1998-04-06T19:54:24"
    assert m["AcquisitionTime"] == "19:54:24.000000"
    assert m["ScanDuration"] == m["AcquisitionDuration"] == pytest.approx(342.5)
    assert m.fields["ScanDuration"] == "image/scan_duration_us"
    assert m["InPlanePhaseEncodingDirectionDICOM"] == "ROW"
    assert m.fields["InPlanePhaseEncodingDirectionDICOM"] == "image/frequency_direction"
    assert m["SliceGap"] == 1.5 and m.fields["SliceGap"] == "image/scan_spacing"
    assert m["AnalogReceiverGain"] == 6.0 and m["DigitalReceiverGain"] == 15.0
    assert m.fields["AnalogReceiverGain"] == "image/receive_gain_1"
    assert m.fields["DigitalReceiverGain"] == "image/receive_gain_2"
    assert m["TransmitGain"] == 87.0 and m.fields["TransmitGain"] == "image/transmit_gain"
    auto = ("AnalogReceiverGain", "DigitalReceiverGain", "TransmitGain", "Frequency")
    assert [m["AutoPrescan" + key] for key in auto] == [5.0, 14.0, 86.0, 63.889634]
    assert [m.fields["AutoPrescan" + key] for key in auto] == [
        "image/prescan_r1", "image/prescan_r2", "image/auto_transmit_gain",
        "image/auto_transmit_frequency"]


@pytest.mark.parametrize("exam,image,absent", [
    ({"patient_age_notation": 1}, {}, ("PatientAge",)),  # an age in months is no number of years
    ({"patient_age": 0, "exam_number": 0, "exam_datetime": 0}, {},
     ("PatientAge", "StudyID", "StudyDateTime")),
    ({"referring_physician": b"\0\0\0\0", "requisition_number": b"\0\0\0\0",
      "study_uid": bytes(8), "unique_system_id": bytes(16)}, {},
     ("ReferringPhysicianName", "AccessionNumber", "StudyInstanceUID", "DeviceSerialNumber")),
    ({}, {"actual_datetime": 0, "scan_duration_us": 0.0, "frequency_direction": 0},
     ("AcquisitionTime", "ScanDuration", "InPlanePhaseEncodingDirectionDICOM")),
])
def test_genesis_fields_that_state_nothing_set_no_key(tmp_path, exam, image, absent):
    m = genesis(tmp_path / "I.001", exam, image)
    assert not [key for key in absent if key in m]


def test_genesis_column_phase_encoding(tmp_path):
    m = genesis(tmp_path / "I.001", image={"frequency_direction": 1})
    assert m["InPlanePhaseEncodingDirectionDICOM"] == "COL"


def test_genesis_version_2_takes_only_the_exam_number_of_the_exam_keys(tmp_path):
    """A version 2 pixel header places the exam block's later fields elsewhere: what lies at the
    version 3 offsets is not read as age, study time, physician, requisition, UID or system."""
    h = GeHeader
    blob = bytearray(h.V2_POINTERS["image"] + h.IMAGE_LENGTH + 8)
    struct.pack_into(">13ih", blob, 0, h.IMGF, len(blob) - 8, 2, 2, 16, 1, *[0] * 7, 2)
    exam, image = h.V2_POINTERS["exam"], h.V2_POINTERS["image"]
    for name, value in EXAM.items():
        fmt, offset = h.EXAM[name][0], exam + h.V2_EXAM.get(name, h.EXAM[name][1])
        if isinstance(value, bytes):
            blob[offset : offset + len(value)] = value
        else:
            struct.pack_into(">" + fmt.replace("t", "i"), blob, offset, value)
    for name in h.V2_IMAGE.keys() & IMAGE.keys():
        struct.pack_into(">" + h.IMAGE[name][0], blob, image + h.V2_IMAGE[name], IMAGE[name])
    (tmp_path / "I.001").write_bytes(blob)
    m = miox.load(tmp_path / "I.001")[0].meta
    assert m["StudyID"] == "6451"
    absent = ("PatientAge", "StudyDateTime", "ReferringPhysicianName", "AccessionNumber",
              "StudyInstanceUID", "DeviceSerialNumber")
    assert not [key for key in absent if key in m]


#**************************************************************************************************#
#                                        Philips PAR/REC                                           #
#**************************************************************************************************#
PAR = """# === DATA DESCRIPTION FILE ======================================================
#
# CLINICAL TRYOUT             Research image export tool     V4.2
#
# === GENERAL INFORMATION ========================================================
#
.    Patient name                       :   {name}
.    Examination name                   :   {exam}
.    Protocol name                      :   T2W_TSE
.    Examination date/time              :   {date}
.    Series Type                        :   Image   MRSERIES
.    Acquisition nr                     :   2
.    Reconstruction nr                  :   1
.    Scan Duration [sec]                :   {duration}
.    Max. number of cardiac phases      :   1
.    Max. number of echoes              :   1
.    Max. number of slices/locations    :   2
.    Max. number of dynamics            :   1
.    Max. number of mixes               :   1
.    Patient position                   :   Head First Supine
.    Preparation direction              :   Anterior-Posterior
.    Technique                          :   TSE
.    Scan resolution  (x, y)            :   2  2
.    Scan mode                          :   MS
.    Repetition time [ms]               :   2000.000
.    FOV (ap,fh,rl) [mm]                :   4.000  4.000  4.000
.    Water Fat shift [pixels]           :   {shift}
.    Angulation midslice(ap,fh,rl)[degr]:   0.000  0.000  0.000
.    Off Centre midslice(ap,fh,rl) [mm] :   0.000  0.000  0.000
.    Flow compensation <0=no 1=yes> ?   :   0
.    Presaturation     <0=no 1=yes> ?   :   0
.    Phase encoding velocity [cm/sec]   :   0.000000  0.000000  0.000000
.    MTC               <0=no 1=yes> ?   :   0
.    SPIR              <0=no 1=yes> ?   :   0
.    EPI factor        <0,1=no EPI>     :   1
.    Dynamic scan      <0=no 1=yes> ?   :   0
.    Diffusion         <0=no 1=yes> ?   :   0
.    Diffusion echo time [ms]           :   0.0000
.    Max. number of diffusion values    :   1
.    Max. number of gradient orients    :   1
.    Number of label types   <0=no ASL> :   0
#
# === IMAGE INFORMATION ==========================================================
#
  1 1 1 1 0 2 0 16 100 2 2 0.0 1.0 1.0 10 20 0.0 0.0 0.0 0.0 0.0 -1.0 2.0 0.0 0 1 0 2 2.0 2.0 \
30.0 0.0 0.0 0.0 {averages} 90.0 0 0 0 0 0.0 1 1 8 0 0.0 0.0 0.0 1
  2 1 1 1 0 2 1 16 100 2 2 0.0 1.0 1.0 10 20 0.0 0.0 0.0 0.0 0.0 1.0 2.0 0.0 0 1 0 2 2.0 2.0 \
30.0 0.0 0.0 0.0 {averages} 90.0 0 0 0 0 0.0 1 1 8 0 0.0 0.0 0.0 1
# === END OF DATA DESCRIPTION FILE ===============================================
"""
STATED = {"name": "phantom", "exam": "Konvertertest", "date": "2014.02.14 / 09:00:57",
          "duration": "137.9", "shift": "11.050", "averages": "2"}


def parrec(folder, **stated):
    (folder / "scan.PAR").write_text(PAR.format(**STATED | stated))
    np.arange(8, dtype="<i2").tofile(folder / "scan.REC")
    return miox.load(folder / "scan.PAR")[0].meta


def test_parrec_patient_examination_duration_and_averages(tmp_path):
    m = parrec(tmp_path)
    assert m["PatientName"] == "phantom" and m.fields["PatientName"] == "general_info/patient_name"
    assert m["StudyDescription"] == "Konvertertest"
    assert m.fields["StudyDescription"] == "general_info/exam_name"
    assert m["StudyDateTime"] == "2014-02-14T09:00:57"
    assert m.fields["StudyDateTime"] == "general_info/exam_date"
    assert m["ScanDuration"] == pytest.approx(137.9)
    assert m.fields["ScanDuration"] == "general_info/scan_duration"
    assert m["WaterFatShift"] == pytest.approx(11.05)
    assert m["NumberOfAverages"] == 2
    assert m.fields["NumberOfAverages"] == "image_defs/number of averages"
    assert m["SliceGap"] == m.vendor["image_defs"]["slice gap"][0]
    assert m["SpacingBetweenSlices"] == m["SliceThickness"] + m["SliceGap"]


def test_parrec_fields_that_state_nothing_set_no_key(tmp_path):
    m = parrec(tmp_path, name="", exam="", date="anon / anon", duration="0", shift="0.000",
               averages="0")
    absent = ("PatientName", "StudyDescription", "StudyDateTime", "ScanDuration", "WaterFatShift",
              "NumberOfAverages")
    assert not [key for key in absent if key in m]


def test_parrec_examination_time_keeps_six_decimals(tmp_path):
    m = parrec(tmp_path, date="2025.09.01 / 16:53:36.9758980")
    assert m["StudyDateTime"] == "2025-09-01T16:53:36.975898"


#**************************************************************************************************#
#                                     UCSF image descriptor                                        #
#**************************************************************************************************#
IDF = """IMAGE DESCRIPTOR FILE version 5
studyid: {patient}
study #:    {study}
series #:      {series}
position: {position}
coil: {coil}
comment:  - Zugfahrt - 02/05/2007
dimension:  1     columns     itype:  1
npix:     2   fov(mm):    4.00  center(mm):    0.00  pixelsize(mm):    2.00000
dimension:  2     rows        itype:  2
npix:     2   fov(mm):    4.00  center(mm):    0.00  pixelsize(mm):    2.00000
dimension:  3     slices      itype:  3
npix:     1   fov(mm):    3.80  center(mm):    0.00  pixelsize(mm):    3.80000
slice thickness (mm):        {thickness}
toplc:        -1.00000      -1.00000       0.00000
dcos1:         1.00000       0.00000       0.00000
dcos2:         0.00000       1.00000       0.00000
dcos3:         0.00000       0.00000      -1.00000
"""
LINES = {"patient": "TESTSLICE_20070205", "study": "1897", "series": "15",
         "position": "Head First, Supine", "coil": "8HRBRAIN", "thickness": "3.80000"}


def idf(folder, **stated):
    (folder / "image.idf").write_text(IDF.format(**LINES | stated))
    np.arange(4, dtype=">u2").tofile(folder / "image.int2")
    return miox.load(folder / "image.idf")[0].meta


def test_idf_patient_study_series_coil_and_position(tmp_path):
    m = idf(tmp_path)
    assert m["PatientID"] == "TESTSLICE_20070205"
    assert m["StudyID"] == "1897" and m["SeriesNumber"] == 15
    assert m["RxCoil"] == "8HRBRAIN"
    assert m["PatientPosition"] == "HFS"
    assert m["SliceThickness"] == pytest.approx(3.8)
    keys = ("PatientID", "StudyID", "SeriesNumber", "RxCoil", "PatientPosition", "SliceThickness")
    assert {m.fields[key] for key in keys} == {"header/lines"}
    assert m.source["PatientID"] == "UCSF IDF header: studyid"
    assert "StudyDateTime" not in m  # the comment's date carries no time


@pytest.mark.parametrize("position,code", [
    ("Feet First, Prone", "FFP"), ("Head First, Prone", "HFP"), ("Feet First, Supine", "FFS"),
])
def test_idf_position_codes(tmp_path, position, code):
    assert idf(tmp_path, position=position)["PatientPosition"] == code


def test_idf_lines_that_state_nothing_set_no_key(tmp_path):
    m = idf(tmp_path, patient="", study="", series="", position="Head First", coil="",
            thickness="0.00000")
    absent = ("PatientID", "StudyID", "SeriesNumber", "RxCoil", "PatientPosition", "SliceThickness")
    assert not [key for key in absent if key in m]
