####################################################################################################
#                                     test_review_siemens.py                                       #
####################################################################################################
#                                                                                                  #
# Authors: J. P. Merkofer (j.p.merkofer@tue.nl)                                                    #
#                                                                                                  #
# Created: 02/12/26                                                                                #
#                                                                                                  #
# Purpose: Siemens twix, DICOM and raw twix edge cases on synthetic streams and changed copies of  #
#          public files: the patient sex of the Meas buffer, streams other than the scan, sLASER   #
#          dkd and HYPER / ISTHMUS scans of other transient counts, spatial counters of a voxel,   #
#          optional header keys left out, DICOM without coil, echo or protocol items, grid files   #
#          at several slice positions, reflected readouts and the MDH fields kept per readout.     #
#                                                                                                  #
####################################################################################################


#*************#
#   imports   #
#*************#
from __future__ import annotations

import shutil
import struct
import warnings
from pathlib import Path

import numpy as np
import pydicom
import pytest
from mapvbvd import mapVBVD

# own
import miox
from miox.readers.dicom_mrs import DicomMrsReader
from miox.readers.siemens_dicom_mrs import SiemensDicomMrs
from miox.readers.siemens_twix import SiemensTwixReader
from miox.readers.siemens_twix_raw import SiemensTwixRaw
from miox.sniffing import Sniff
from tests.conftest import PUBLIC_DATA
from tests.readers.test_twix_items import Stream, measurement, signal

SIEMENS = PUBLIC_DATA / "spec2nii_test_data" / "Siemens"
XA30 = SIEMENS / "XAData/XA30/meas_MID00479_FID106847_svs_se_135sws"
COWS = PUBLIC_DATA / "cows/sub-01_acq-01_svs_slaser_vapor7_metab_PFL.dat"
VE_TWIX = SIEMENS / "VEData/Twix/meas_MID00235_FID62740_svs_se_t_c15_s10_R10.dat"
VE_SVS = SIEMENS / "VEData/DICOM/svs_se_t>c15>s10_R10_10_1"
VE_CSI = SIEMENS / "VEData/DICOM/csi_se_t>c23.5>s20.3_R10_4_1"
DKD2 = SIEMENS / "special_cases_slaser_dkd/DICOM/svs_slaserVOI_dkd2_von_wrsw4_1_25_None"
XA_CSI = SIEMENS / "enhanced_dcm_csi/rk_enhanced/1.dcm"
RADIAL = (PUBLIC_DATA / "gadgetron/radial_phantom"
          / "meas_MID00133_FID20080_CV_Radial_Fixed_Angle_128_x8_32phs.dat")
GRE = PUBLIC_DATA / "gadgetron/simple_gre/meas_MiniGadgetron_GRE.dat"
GRE_ISMRMRD = PUBLIC_DATA / "gadgetron/simple_gre/simple_gre_in_20220831.mrd"
HYPER_WIP = {("sWipMemBlock", "alFree", "6"): 35000.0, ("sWipMemBlock", "alFree", "12"): 20000.0,
             ("sWipMemBlock", "adFree", "11"): 1.5}


def load(path: Path) -> list:
    if not path.exists():
        pytest.skip(f"{path.name} not fetched")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return miox.load(path)


def changed(source: Path, folder: Path, change, name: str = "file.dcm") -> Path:
    """A copy of a DICOM file with ``change`` applied to its dataset."""
    if not source.exists():
        pytest.skip(f"{source.name} not fetched")
    ds = pydicom.dcmread(source, force=True)
    change(ds)
    folder.mkdir(exist_ok=True)
    ds.save_as(folder / name)
    return folder / name


#**************************************************************************************************#
#                                           patient sex                                            #
#**************************************************************************************************#
def test_twix_patient_sex_is_the_dicom_one():
    """Meas PatientSex 2 of the XA30 twix is the "M" of its DICOM; 0 (not entered) no key."""
    twix, dicom = load(XA30.with_suffix(".dat"))[0], load(XA30.with_suffix(".dcm"))[0]
    assert twix.meta["PatientSex"] == dicom.meta["PatientSex"] == "M"
    assert "PatientSex" not in load(COWS)[0].meta


@pytest.mark.parametrize("sex, expected", [(1.0, "F"), (2.0, "M"), (3.0, "O"), (0.0, None),
                                           ("XXXXXXXXXXX", None)])
def test_vx_patient_sex(sex, expected):
    meas = {"Frequency": 123.2e6, "ResonantNucleus": "1H", "PatientSex": sex}
    values = measurement(meas=meas, image=Stream(signal(8), ["Col"])).values("image")
    assert values.get("PatientSex", (None,))[0] == expected


#**************************************************************************************************#
#                                     streams but the scan                                         #
#**************************************************************************************************#
@pytest.mark.parametrize("sequence", ("mgs_svs_ed", "svs_slaser_dkd"))
def test_a_noise_stream_is_laid_out_plainly(sequence):
    """Noise is (points, coils, frames) whatever the sequence: no edit conditions, no reference
    blocks."""
    noise = signal(8, 4, 3, 2)
    yaps = {("sSpecPara", "lAutoRefScanMode"): 8.0, ("sSpecPara", "lAutoRefScanNo"): 4.0,
            ("lAverages",): 16.0}
    mrs = measurement(sequence=sequence, yaps=yaps,
                      image=Stream(signal(8, 2, 32), ["Col", "Cha", "Ave"]),
                      noise=Stream(noise, ["Col", "Cha", "Lin", "Ave"]))
    [d] = mrs.spectra("noise")
    assert d.name == "meas_noise" and d.tags == ("DIM_COIL", "DIM_DYN")
    assert np.array_equal(d.data[0, 0, 0], noise.conj().reshape(8, 4, 6))


#**************************************************************************************************#
#                                  sLASER dkd and HYPER / ISTHMUS                                  #
#**************************************************************************************************#
@pytest.mark.parametrize("sequence, mode, stored, split", [
    ("svs_slaser_dkd", 8.0, 16, ["", "_rf_off", "_rf_grads_ovs_off"]),
    ("svs_slaser_dkd", 8.0, 14, [""]),
    ("svs_slaserVOI_dkd2", 2.0, 12, ["", "_vapor_ovs_rfoff"]),
    ("svs_slaserVOI_dkd2", 2.0, 11, [""]),
])
def test_dkd_references_are_split_off_only_from_a_complete_stream(sequence, mode, stored, split):
    """8 transients and 2 references per block: 16 stored in mode 8, 12 in mode 2; a stopped
    scan stores fewer and is kept whole, noted."""
    data = signal(8, 2, stored)
    yaps = {("sSpecPara", "lAutoRefScanMode"): mode, ("sSpecPara", "lAutoRefScanNo"): 2.0,
            ("lAverages",): 8.0}
    mrs = measurement(sequence=sequence, yaps=yaps, image=Stream(data, ["Col", "Cha", "Set"]))
    spectra = mrs._single("image", np.eye(4), {})
    assert [s.name for s in spectra] == split
    if split == [""]:
        assert np.array_equal(spectra[0].data[0, 0, 0], data.conj())
        [note] = mrs.notes
        expected = 8 + (4 if mode == 8.0 else 2) * 2
        assert f"{stored} transients stored, {expected} expected" in note


def isthmus(data: np.ndarray, counters: list[str], software: str = "syngo MR XA60"):
    mrs = measurement(software, sequence="smm_svs_isthmus_gls",
                      image=Stream(data, ["Col"] + counters))
    mrs.hdr["Phoenix"] |= HYPER_WIP
    return mrs


def test_isthmus_of_one_coil_is_the_layout_of_several():
    data = signal(8, 264)
    one = isthmus(data, ["Ave"]).spectra("image")
    coils = isthmus(data[:, None], ["Cha", "Ave"]).spectra("image")
    assert [d.name for d in one] == ["meas_short_te", "meas_edited", "meas_ref_edited",
                                     "meas_ref_short_te"]
    assert [d.data.shape[3:] for d in one] == [(8, 32), (8, 4, 56), (8, 4), (8, 4)]
    for a, b in zip(one, coils, strict=True):
        assert np.array_equal(a.data, b.data[:, :, :, :, 0]) and a.tags == b.tags[1:]


def test_isthmus_of_half_the_transients_holds_what_is_stored():
    full = signal(8, 2, 264)
    mrs = isthmus(full[..., :132], ["Cha", "Ave"])
    spectra = mrs.spectra("image")
    assert [d.data.shape[3:] for d in spectra] == [(8, 2, 32), (8, 2, 4, 24), (8, 2, 2),
                                                   (8, 2, 2)]
    assert any("132 of 264 transients stored" in n for n in mrs.notes)
    assert np.array_equal(mrs._isthmus_phase(full[..., :132]), mrs._isthmus_phase(full)[..., :132])


def test_a_hyper_block_left_out_is_noted():
    """A counter beyond the transients: the edited block has four dimensions after the points."""
    mrs = isthmus(signal(8, 2, 3, 264), ["Cha", "Rep", "Ave"], software="syngo MR XA30")
    assert [d.name for d in mrs.spectra("image")] == ["meas_short_te", "meas_ref_edited",
                                                      "meas_ref_short_te"]
    assert any(n.startswith("HYPER / ISTHMUS block _edited left out") for n in mrs.notes)


#**************************************************************************************************#
#                                     grids and voxel counters                                     #
#**************************************************************************************************#
def test_a_grid_without_slice_matrix_is_a_grid():
    meas = {"lFinalMatrixSizePhase": 8.0, "lFinalMatrixSizeRead": 8.0, "lFinalMatrixSizeSlice": ""}
    assert measurement(sequence="csi_se", meas=meas).kind == "mrsi"


@pytest.mark.parametrize("version, counter", [("vd", "Lin"), ("vd", "Par"), ("vb", "Phs"),
                                              ("vb", "Seg")])
def test_phase_encoding_counters_of_a_voxel_are_user_dimensions(version, counter):
    stream = Stream(signal(8, 2, 3), ["Col", "Cha", counter])
    stream.softwareVersion = version
    [d] = measurement(image=stream).spectra("image")
    assert d.tags == ("DIM_COIL", "DIM_USER_0")


#**************************************************************************************************#
#                                        optional twix keys                                        #
#**************************************************************************************************#
@pytest.mark.parametrize("inversion, expected", [(0.0, None), (300000.0, 0.3)])
def test_inversion_time_only_where_there_is_one(inversion, expected):
    mrs = measurement(yaps={("alTI", "0"): inversion}, image=Stream(signal(8), ["Col"]))
    assert mrs.values("image").get("InversionTime", (None,))[0] == expected


def test_twix_without_optional_header_keys():
    mrs = measurement(image=Stream(signal(8), ["Col"]))
    del mrs.hdr["Dicom"]["InstitutionAddress"]
    for key in ("PatientBirthDay", "flUsedPatientWeight", "tICEProgramName"):
        del mrs.hdr["Meas"][key]
    values = mrs.values("image")
    assert not {"InstitutionAddress", "PatientDoB", "PatientWeight", "IceProgramFile"} & set(values)
    assert values["SpectrometerFrequency"] == ([123.2], "Dicom/lFrequency")


def test_twix_without_the_keys_the_spectra_do_not_need():
    """Neither echo time, scanner, protocol, sequence nor patient: those keys are left out."""
    mrs = measurement(image=Stream(signal(8, 4), ["Col", "Ave"]))
    hdr = mrs.hdr
    for key in ("Manufacturer", "ManufacturersModelName", "DeviceSerialNumber", "InstitutionName",
                "tProtocolName"):
        del hdr["Dicom"][key]
    for key in ("tSequenceString", "tSequenceFileName", "tPatientPosition", "tPatientName"):
        del hdr["Meas"][key]
    for key in (("alTR", "0"), ("adFlipAngleDegree", "0")):
        del hdr["MeasYaps"][key]
    del hdr["Phoenix"][("alTE", "0")], hdr["Config"]["SequenceFileName"]
    values = mrs.values("image")
    assert not {"EchoTime", "Manufacturer", "ManufacturersModelName", "DeviceSerialNumber",
                "InstitutionName", "SequenceName", "ProtocolName", "PulseSequenceFile",
                "RepetitionTime", "ExcitationFlipAngle", "PatientPosition", "PatientName"} & \
        set(values)
    assert values["SpectrometerFrequency"] == ([123.2], "Dicom/lFrequency")
    [d] = mrs.spectra("image")
    assert d.data.shape == (1, 1, 1, 8, 4) and d.tags == ("DIM_DYN",)


def test_vx_keys_stay_vx_without_the_optional_ones():
    """Frequency and nucleus in the Meas buffer, no repetition time, flip angle or patient."""
    meas = {"Frequency": 123.2e6, "ResonantNucleus": "1H"}
    values = measurement(meas=meas, image=Stream(signal(8), ["Col"])).values("image")
    assert values["SpectrometerFrequency"] == ([123.2], "Meas/Frequency")
    assert not {"RepetitionTime", "ExcitationFlipAngle", "PatientPosition"} & set(values)


def test_twix_distance_factor_and_performing_physician():
    fields = {"MeasYaps/sGroupArray.asGroup[0].dDistFact": 0.2, "Meas/tPerfPhysiciansName": "NEURO",
              "MeasYaps/sRXSPEC.lGain": 1.0, "Meas/SeriesLOID": '"2.0.3"',
              "Meas/StudyLOID": "2.0.2", "Meas/PatientLOID": "0.0.000000000"}
    values = SiemensTwixReader()._header_values(fields)
    assert values["ReceiverGainSetting"] == (1, "MeasYaps/sRXSPEC.lGain")
    assert values["SeriesLOID"] == ("2.0.3", "Meas/SeriesLOID")
    assert values["StudyLOID"][0] == "2.0.2" and values["PatientLOID"][0] == "0.0.000000000"
    assert values["SliceDistanceFactor"] == (0.2, "MeasYaps/sGroupArray.asGroup[0].dDistFact")
    assert values["PerformingPhysicianName"] == ("NEURO", "Meas/tPerfPhysiciansName")
    assert not {"SliceDistanceFactor", "PerformingPhysicianName"} & \
        set(SiemensTwixReader()._header_values({"Meas/tPerfPhysiciansName": ""}))


@pytest.mark.parametrize("path", [COWS, VE_TWIX, VE_SVS, XA_CSI])
def test_distance_factor_as_the_protocol_states_it(path):
    m = load(path)[0].meta
    field = m.fields["SliceDistanceFactor"]
    assert field.endswith("/sGroupArray.asGroup[0].dDistFact")
    assert m["SliceDistanceFactor"] == m.vendor_fields()[field] == 0.2


def test_dkd_without_reference_scan_mode_is_kept_whole():
    """The protocol leaves out lAutoRefScanMode 0."""
    data = signal(8, 2, 6)
    mrs = measurement(sequence="svs_slaser_dkd", image=Stream(data, ["Col", "Cha", "Set"]))
    [d] = mrs.spectra("image")
    assert np.array_equal(d.data[0, 0, 0], data.conj())


def test_mega_without_the_pulses_it_does_not_use():
    mrs = measurement(sequence="mgs_svs_ed", image=Stream(signal(8, 2, 4), ["Col", "Cha", "Ave"]))
    for index in ("9", "10"):
        del mrs.hdr["Phoenix"][("sWipMemBlock", "adFree", index)]
    [d] = mrs.spectra("image")
    assert d.values["EditPulse"][0]["ON"]["PulseOffset"] == 1.9


#**************************************************************************************************#
#                                              DICOM                                               #
#**************************************************************************************************#
def test_xa_dicom_without_coil_and_echo_sequences(tmp_path):
    def coils(ds):
        for name in ("MRTransmitCoilSequence", "MRReceiveCoilSequence"):
            del ds.SharedFunctionalGroupsSequence[0][name]

    def echo_per_frame(ds):
        shared = ds.SharedFunctionalGroupsSequence[0]
        ds.PerFrameFunctionalGroupsSequence[0].MREchoSequence = shared.MREchoSequence
        del shared.MREchoSequence

    def no_echo(ds):
        del ds.SharedFunctionalGroupsSequence[0].MREchoSequence

    source = XA30.with_suffix(".dcm")
    [d] = load(changed(source, tmp_path / "coils", coils))
    assert "TxCoil" not in d.meta and "RxCoil" not in d.meta
    [d] = load(changed(source, tmp_path / "frame", echo_per_frame))
    assert d.meta["EchoTime"] == load(source)[0].meta["EchoTime"]
    assert d.meta.fields["EchoTime"].startswith("dicom/PerFrameFunctionalGroupsSequence/0/")
    [d] = load(changed(source, tmp_path / "none", no_echo))
    assert "EchoTime" not in d.meta


def test_xa_grid_of_one_localisation_slab(tmp_path):
    def one_slab(ds):
        ds.VolumeLocalizationSequence = pydicom.Sequence(list(ds.VolumeLocalizationSequence)[:1])

    [d] = load(changed(XA_CSI, tmp_path / "slab", one_slab))
    assert d.data.shape[:3] == (16, 16, 1) and "VOI" not in d.meta


def test_vx_dicom_without_series_header(tmp_path):
    """No CSA series header: the echo time and sequence of the CSA image header."""
    def no_series_header(ds):
        del ds[0x0029, 0x1120]

    [source] = VE_SVS.glob("*") if VE_SVS.is_dir() else [VE_SVS]
    [d] = load(changed(source, tmp_path / "svs", no_series_header))
    assert d.meta["EchoTime"] == pytest.approx(0.033)
    assert d.meta["PulseSequenceFile"]["Value"] == "*svs_se"


def test_dkd_series_without_instance_numbers(tmp_path):
    files = sorted(DKD2.glob("*")) if DKD2.is_dir() else []
    if not files:
        pytest.skip("sLASER special cases not fetched")
    for i, path in enumerate(files):
        changed(path, tmp_path / "series", lambda ds: ds.__delitem__("InstanceNumber"), f"{i}.dcm")
    [d] = load(tmp_path / "series")
    assert d.data.shape[-1] == len(files)
    assert any("without InstanceNumber" in n for n in d.provenance.notes)


def test_dkd_series_stopped_early_is_noted(tmp_path):
    """Instances 1 to 5 of 6 (one reference, four transients, one reference): the scan and the
    first reference split as stored, the missing last reference noted; one file alone is no
    stopped series."""
    files = sorted(DKD2.glob("*")) if DKD2.is_dir() else []
    if len(files) != 6:
        pytest.skip("sLASER special cases not fetched")
    for path in files:
        if int(pydicom.dcmread(path, stop_before_pixels=True).InstanceNumber) <= 5:
            (tmp_path / "series").mkdir(exist_ok=True)
            shutil.copy(path, tmp_path / "series" / path.name)
    scan, reference = load(tmp_path / "series")
    assert scan.data.shape[-1] == 4 and reference.data.ndim == 4
    for d in (scan, reference):
        assert any("5 of 6 files stored, the series stopped early" in n
                   for n in d.provenance.notes)
    assert not any("stopped early" in n for d in load(files[2]) for n in d.provenance.notes)
    assert not any("stopped early" in n for d in load(DKD2) for n in d.provenance.notes)


def test_dicom_pulse_sequence_file_is_the_twix_one():
    assert load(VE_SVS)[0].meta["PulseSequenceFile"] == load(VE_TWIX)[0].meta["PulseSequenceFile"]


def test_vx_grid_files_of_two_slice_positions_stay_apart(tmp_path):
    """Two files of one series: at one position stacked along DIM_DYN, at two kept apart."""
    [source] = VE_CSI.glob("*") if VE_CSI.is_dir() else [VE_CSI]

    def second(shift: bool):
        def change(ds):
            ds.InstanceNumber, ds.SOPInstanceUID = 2, ds.SOPInstanceUID + ".2"
            if shift:
                header = ds[0x0029, 0x1110].value
                ds[0x0029, 0x1110].value = header.replace(b"-47.08677616", b"-37.08677616")
        return change

    for shift in (False, True):
        folder = tmp_path / f"shift_{shift}"
        changed(source, folder, lambda ds: None, "1.dcm")
        changed(source, folder, second(shift), "2.dcm")
        datasets = load(folder)
        if not shift:
            [d] = datasets
            assert d.data.shape[-1] == 2 and d.dim_tags[0] == "DIM_DYN"
            continue
        assert [d.name[-4:] for d in datasets] == ["_000", "_001"]
        assert [d.meta["OriginalFile"] for d in datasets] == [["1.dcm"], ["2.dcm"]]
        assert datasets[1].affine[2, 3] - datasets[0].affine[2, 3] == pytest.approx(10.0)
        assert SiemensDicomMrs.csa(pydicom.dcmread(folder / "2.dcm"))["ImagePositionPatient"][
            2] == pytest.approx(-37.08677616)


def test_dicom_performing_physician_and_distance_factor_of_either_protocol():
    reader, sniff = DicomMrsReader(), Sniff(Path("x.dcm"), miox.Format.DICOM_MRS)
    for name in ("MrPhoenixProtocol", "MrProtocol"):
        vendor = {"dicom": {"PerformingPhysicianName": "NEURO"},
                  name: {"sGroupArray.asGroup[0].dDistFact": 0.3, "sRXSPEC.lGain": 1.0}}
        d = reader.dataset(sniff, np.ones((1, 1, 1, 8), complex), 1e-3, {}, vendor, "", [], "test")
        reader._header_keys(d)
        assert d.meta["PerformingPhysicianName"] == "NEURO"
        assert d.meta["SliceDistanceFactor"] == 0.3
        assert d.meta["ReceiverGainSetting"] == 1 and type(d.meta["ReceiverGainSetting"]) is int
        assert d.meta.fields["SliceDistanceFactor"] == f"{name}/sGroupArray.asGroup[0].dDistFact"


#**************************************************************************************************#
#                                             raw twix                                             #
#**************************************************************************************************#
def test_reflected_readout_is_kept_as_acquired(tmp_path):
    """The REFLECT bit (25th of the evaluation mask) set on readout 3 of a copy: the same data."""
    if not RADIAL.exists():
        pytest.skip(f"{RADIAL.name} not fetched")
    copy = tmp_path / RADIAL.name
    shutil.copy(RADIAL, copy)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        position = int(mapVBVD(str(RADIAL), quiet=True)["image"].memPos[3])
    with open(copy, "r+b") as fh:
        fh.seek(position + 40)
        mask = struct.unpack("<Q", fh.read(8))[0]
        fh.seek(position + 40)
        fh.write(struct.pack("<Q", mask | 1 << 24))
    original, reflected = load(RADIAL)[0], load(copy)[0]
    assert reflected.flagged("REFLECT")[3] and not original.flagged("REFLECT")[3]
    assert np.array_equal(reflected.data, original.data)


@pytest.mark.parametrize("sex, expected", [(1.0, "F"), (2.0, "M"), (3.0, "O"), (0.0, None),
                                           ("XXXXXXXXXXX", None)])
def test_raw_twix_patient_sex(sex, expected):
    """As the spectroscopy reader: 1 F, 2 M, 3 O; unknown or anonymised left out."""
    raw = object.__new__(SiemensTwixRaw)
    raw.vendor = {"Meas": {"PatientSex": sex}}
    assert raw._meta({}, (1, 1, 8)).get("PatientSex") == expected


def test_raw_twix_subject_study_and_start_time():
    """The keys the spectroscopy reader takes from the same header fields; the age in whole
    years where it is, the height in metres, neither where 0; the first time stamp as the time
    of day (2.5 ms ticks from midnight)."""
    raw = object.__new__(SiemensTwixRaw)
    raw.vendor = {
        "Meas": {"lAverages": 2.0, "flPatientHeight": 1930.0, "StudyInstanceUID": "1.3.12.2",
                 "tPerfPhysiciansName": "NEURO", "PatientLOID": "2.0.1", "StudyLOID": "2.0.2",
                 "SeriesLOID": "2.0.3"},
        "Phoenix": {"sGroupArray.asGroup[0].dDistFact": 0.2, "sRXSPEC.lGain": 1.0},
        "Dicom": {"flPatientAge": 30.0, "TransmittingCoil": "Body", "Department": "Radiology",
                  "atCoilSelectInfoText": "HEA;HEP", "tStudyDescription": "study"},
        "Config": {"PatientID": "id7", "FrameOfReference": "1.3.12.9"},
    }
    headers = {"acquisition_time_stamp": np.array([13679966, 13679366])}
    m = raw._meta(headers, (2, 1, 8))
    assert m["NumberOfAverages"] == 2 and m["PatientAge"] == 30 and m["PatientHeight"] == 1.93
    assert type(m["NumberOfAverages"]) is int and type(m["PatientAge"]) is int
    assert m["TxCoil"] == "Body" and m["ReceiveCoilActiveElements"] == "HEA;HEP"
    assert m["PatientID"] == "id7" and m["StudyInstanceUID"] == "1.3.12.2"
    assert m["FrameOfReferenceUID"] == "1.3.12.9" and m["StudyDescription"] == "study"
    assert m["InstitutionalDepartmentName"] == "Radiology"
    assert m["PerformingPhysicianName"] == "NEURO" and m["SliceDistanceFactor"] == 0.2
    assert m["ReceiverGainSetting"] == 1 and type(m["ReceiverGainSetting"]) is int
    assert [m[key] for key in ("PatientLOID", "StudyLOID", "SeriesLOID")] == [
        "2.0.1", "2.0.2", "2.0.3"]
    assert m["AcquisitionTime"] == "09:29:58.415000"
    raw.vendor = {"Meas": {"flPatientHeight": 0.0}, "Dicom": {"flPatientAge": 44.999317}}
    m = raw._meta({}, (1, 1, 8))
    assert m["PatientAge"] == 44.999317 and "PatientHeight" not in m and "AcquisitionTime" not in m


def test_vd_mdh_fields_beyond_the_ismrmrd_layout_are_kept():
    [raw] = load(RADIAL)
    kept = raw.meta.vendor["acquisitions"]
    n = len(raw.headers)
    assert kept["count"] == n and kept["ice_program_para"].shape == (n, 24)
    assert np.array_equal(kept["ice_program_para"][:, :8], raw.headers["user_int"])
    for name in ("reserved_para", "application_counter", "application_mask", "coil_select",
                 "system_type", "ptab_pos_delay"):
        assert len(kept[name]) == n, name


def test_vb_table_position_and_mdh_fields_are_kept():
    """ushPTABPosNeg of the VB scan header is the conversion's table position along z."""
    image, noise = load(GRE)
    [converted] = load(GRE_ISMRMRD)
    is_noise = converted.flagged("IS_NOISE_MEASUREMENT")
    assert np.array_equal(image.headers["patient_table_position"],
                          converted.headers["patient_table_position"][~is_noise])
    assert set(image.headers["patient_table_position"][:, 2]) == {14750.0}
    kept = image.meta.vendor["acquisitions"]
    assert kept["free_para"].shape == (len(image.headers), 4)
    assert len(kept["coil_select"]) == len(kept["channel_id"]) == len(image.headers)
    assert noise.meta.vendor["acquisitions"]["count"] == len(noise.headers)
