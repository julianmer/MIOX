####################################################################################################
#                                    test_bruker_stated_keys.py                                    #
####################################################################################################
#                                                                                                  #
# Authors: J. P. Merkofer (j.p.merkofer@tue.nl)                                                    #
#                                                                                                  #
# Created: 27/12/26                                                                                #
#                                                                                                  #
# Purpose: The keys Bruker's parameter files state for every kind of data set: subject, study,     #
#          station, times, position, the method's switches and water suppression.                  #
#                                                                                                  #
####################################################################################################


#*************#
#   imports   #
#*************#
from __future__ import annotations

import pytest

# own
from miox.meta.meta import Meta
from miox.readers.bruker import BrukerReader

PV6 = {  # parameters as ParaVision 6 writes them
    "acqp": {"ACQ_institution": "<UPT AV CR>", "ACQ_station": "<BioSpec94/30>",
             "ACQ_protocol_name": "<svs>", "PULPROG": "<STEAM.ppg>",
             "ACQ_abs_time": [1607423685, 306, 60], "ACQ_time": "<2020-12-08T11:34:45,306+0100>"},
    "method": {"PVM_NAverages": 16, "PVM_ScanTime": 40000, "StTM": 10,
               "PVM_TriggerModule": "Off", "PVM_DecOnOff": "On", "PVM_WsMode": "VAPOR",
               "PVM_WsOnOff": "On"},
    "subject": {"SUBJECT_name_string": "<lego_rod>", "SUBJECT_id": "<rod 1>",
                "SUBJECT_weight": 0.25, "SUBJECT_study_name": "<head_supine>",
                "SUBJECT_study_instance_uid": "<2.16.756.5.5.100.1>",
                "SUBJECT_referral": "<psorn>", "SUBJECT_date": "<2020-12-08T10:52:01,808+0100>",
                "SUBJECT_entry": "SUBJ_ENTRY_FeetFirst", "SUBJECT_position": "SUBJ_POS_Prone"},
}
PV360 = {  # the parameters ParaVision 360 states differently
    "acqp": {"ACQ_abs_time": [1715711321, 35, 120], "ACQ_time": "<1970-01-01T00:00:00,000+0000>"},
    "subject": {"SUBJECT_study_weight": 0.03, "SUBJECT_study_date": [1715710221, 360, 120],
                "SUBJECT_study_instrument_position": "Head_Supine"},
    "visu_pars": {"VisuStudyId": 1, "VisuCoilTransmitName": "<RF RES 300 1H>",
                  "VisuCoilReceiveName": "<RF ARR 300 1H>", "VisuSystemOrderNumber": "<406455>",
                  "VisuSeriesFrameOfReferenceUid": "<2.16.756.5.5.200.7>",
                  "VisuAcqScanTime": 81920, "VisuAcqDate": "<2024-05-14T20:28:41,035+0200>",
                  "VisuMagneticFieldStrength": 7.0537, "VisuUid": "<2.16.756.5.5.200.9>"},
}


#**************************************************************************************************#
#                                             helpers                                              #
#**************************************************************************************************#
def _keys(header: dict, **already) -> Meta:
    meta = Meta(header)
    for key, value in already.items():
        meta.set(key, value, "set before")
    BrukerReader()._stated_keys(meta, header)
    return meta


#**************************************************************************************************#
#                                              tests                                               #
#**************************************************************************************************#
def test_paravision_6_parameters():
    m = _keys(PV6)
    assert m["PatientName"] == "lego_rod" and m["PatientID"] == "rod 1"
    assert m["PatientWeight"] == 0.25 and m["InstitutionName"] == "UPT AV CR"
    assert m["ManufacturersModelName"] == m["StationName"] == "BioSpec94/30"
    assert m["ProtocolName"] == "svs" and m["PulseSequenceName"] == "STEAM.ppg"
    assert m["NumberOfAverages"] == 16 and m["StudyID"] == "head_supine"
    assert m["StudyInstanceUID"] == "2.16.756.5.5.100.1"
    assert m["ReferringPhysicianName"] == "psorn"
    assert m["ScanDuration"] == 40.0 and m["MixingTime"] == 0.01  # stated in ms
    assert m["AcquisitionDateTime"] == "2020-12-08T11:34:45.306000"
    assert m["AcquisitionTime"] == "11:34:45.306000"
    assert m.fields["AcquisitionDateTime"] == "acqp/ACQ_abs_time"
    assert m["StudyDateTime"] == "2020-12-08T10:52:01.808000"
    assert m["PatientPosition"] == "FFP"
    assert m["SequenceTriggered"] is False and m["Decoupling"] == "YES"
    assert m["WaterSuppressed"] is True and m["WaterSuppressionType"] == "VAPOR"
    assert m.source["WaterSuppressed"] == "Bruker parameters: method/PVM_WsMode"


def test_paravision_360_parameters():
    m = _keys(PV360)
    assert m["AcquisitionDateTime"] == "2024-05-14T20:28:41.035000"  # not ACQ_time's zero
    assert m["StudyDateTime"] == "2024-05-14T20:10:21.360000"
    assert m["PatientWeight"] == 0.03 and m["PatientPosition"] == "HFS"
    assert m["StudyID"] == "1" and m["DeviceSerialNumber"] == "406455"
    assert m["TxCoil"] == "RF RES 300 1H" and m["RxCoil"] == "RF ARR 300 1H"
    assert m["FrameOfReferenceUID"] == "2.16.756.5.5.200.7" and m["ScanDuration"] == 81.92
    assert "WaterSuppressed" not in m and "Decoupling" not in m and "PatientName" not in m


def test_operator_receiver_gain_series_uid_and_slice_gap():
    header = {"acqp": {"ACQ_operator": "<nmrsu>", "RG": 101, "OWNER": "pciuser"},
              "subject": {"SUBJECT_study_operator": "<other>"},
              "method": {"PVM_SPackArrSliceGap": [0.5, 0.5]}, "visu_pars": PV360["visu_pars"]}
    m = _keys(header)
    assert m["OperatorsName"] == "nmrsu" and m.fields["OperatorsName"] == "acqp/ACQ_operator"
    assert m["DataOwner"] == "pciuser" and m.fields["DataOwner"] == "acqp/OWNER"
    assert m["ReceiverGain"] == 101.0 and m["SliceGap"] == 0.5
    assert "SeriesInstanceUID" not in m  # the UID of a reconstruction is not the raw data's
    meta = Meta(header)
    BrukerReader()._stated_keys(meta, header, processed=True)
    assert meta["SeriesInstanceUID"] == "2.16.756.5.5.200.9"
    header["method"]["PVM_SPackArrSliceGap"] = [0.5, 1.0]  # slice packages that differ
    assert "SliceGap" not in _keys(header)
    assert _keys({"method": {"PVM_SPackArrSliceGap": 0}})["SliceGap"] == 0.0


def test_stated_field_strength_replaces_the_derived_one():
    m = _keys(PV360, FieldStrength=7.0529)
    assert m["FieldStrength"] == 7.0537
    assert m.fields["FieldStrength"] == "visu_pars/VisuMagneticFieldStrength"
    assert _keys(PV6, FieldStrength=9.4025).source["FieldStrength"] == "set before"


@pytest.mark.parametrize("mode, switch, suppressed", [
    ("VAPOR", "On", True), ("VAPOR", None, True), ("CHESS", "On", True),
    ("VAPOR", "Off", False),  # a water reference: the module named, none played
    ("NO_SUPPRESSION", "On", False),
])
def test_water_suppression(mode, switch, suppressed):
    method = {"PVM_WsMode": mode} | ({"PVM_WsOnOff": switch} if switch else {})
    m = _keys({"method": method})
    assert m["WaterSuppressed"] is suppressed
    assert m.get("WaterSuppressionType") == (mode if suppressed else None)


def test_a_key_already_set_stays_and_an_empty_value_is_none():
    header = {"subject": {"SUBJECT_name_string": "<other>", "SUBJECT_id": "<>",
                          "SUBJECT_entry": "SUBJ_ENTRY_Sideways",
                          "SUBJECT_position": "SUBJ_POS_Supine"},
              "acqp": {"ACQ_abs_time": 1322673646, "ACQ_time": "<12:20:46 30 Nov 2011>"},
              "visu_pars": {"VisuSubjectId": "<phantom>"}}
    m = _keys(header, PatientName="first", AcquisitionTime="10:00:00.000000")
    assert m["PatientName"] == "first" and m.source["PatientName"] == "set before"
    assert m["PatientID"] == "phantom" and m.fields["PatientID"] == "visu_pars/VisuSubjectId"
    assert "PatientPosition" not in m and "AcquisitionDateTime" not in m  # forms not known
    assert m["AcquisitionTime"] == "10:00:00.000000"


@pytest.mark.parametrize("value, stamp", [
    ("<2020-12-08T11:32:08,077+0100>", "2020-12-08T11:32:08.077000"),
    ("<2020-12-08T11:32:08>", "2020-12-08T11:32:08.000000"),
    ([1607421255, 507, 60], "2020-12-08T10:54:15.507000"),
    ([1752858111, 449, 120], "2025-07-18T19:01:51.449000"),
    ([0, 0, 0], None), (0, None), (None, None), ("<00:00:00 01 Jan 2000>", None),
    ("<1970-01-01T00:00:00,000+0000>", None),
])
def test_time_forms(value, stamp):
    assert BrukerReader.stamp(value) == stamp
