####################################################################################################
#                                  test_philips_siemens_fixes.py                                   #
####################################################################################################
#                                                                                                  #
# Authors: J. P. Merkofer (j.p.merkofer@tue.nl)                                                    #
#                                                                                                  #
# Created: 19/11/26                                                                                #
#                                                                                                  #
# Purpose: Philips SPAR/SDAT and data/list, Siemens and UIH DICOM spectroscopy: SPAR texts kept as #
#          written, a short SDAT, an inversion time of 0, a data/list read by itself, rows that    #
#          are not the stated grid; DICOM study time, patient size and whole-body SAR, and what an #
#          RDA header states of averages, age and study. Synthetic files, and the public HYPER     #
#          sample.                                                                                 #
#                                                                                                  #
####################################################################################################


#*************#
#   imports   #
#*************#
from __future__ import annotations

import shutil
from pathlib import Path

import numpy as np
import pydicom
import pytest

# own
import miox
from miox.data import MRSData
from miox.readers import PhilipsSparSdatReader
from miox.readers.base import Reader, ReaderError
from miox.readers.dicom_mrs import DicomMrsReader
from miox.readers.siemens_dicom_mrs import SiemensDicomMrs
from miox.readers.siemens_rda import SiemensRdaReader
from miox.readers.uih_dicom_mrs import UihDicomMrs
from miox.sniffing import Format, Sniff

SPAR = {"samples": 8, "rows": 1, "synthesizer_frequency": 127748760, "nucleus": "1H",
        "echo_time": 30, "repetition_time": 2000, "offset_frequency": 0, "sample_frequency": 2000,
        "volume_selection_enable": '"no"'}


def _pair(folder: Path, sdat_bytes: int, **fields) -> Path:
    """A SPAR/SDAT pair of zeros with these fields; the SDAT's path."""
    lines = [f"{key} : {value}" for key, value in (SPAR | fields).items()]
    (folder / "scan.SPAR").write_text("\n".join(lines) + "\n")
    (folder / "scan.SDAT").write_bytes(bytes(sdat_bytes))
    return folder / "scan.SDAT"


#**************************************************************************************************#
#                                            SPAR values                                           #
#**************************************************************************************************#
def test_spar_texts_stay_as_written(tmp_path):
    sdat = _pair(tmp_path, 64, patient_name="1024_2", scan_id="2020_01_15", examination_name="1e3",
                 patient_birth_date="01011970", scan_date="1,5", equipment_sw_verions="5_7",
                 patient_position='"head_first"', patient_orientation='""')
    header = PhilipsSparSdatReader.read_spar(sdat.with_suffix(".SPAR"))
    assert header["patient_name"] == "1024_2" and header["scan_id"] == "2020_01_15"
    assert header["examination_name"] == "1e3" and header["patient_birth_date"] == "01011970"
    assert header["scan_date"] == "1,5" and header["equipment_sw_verions"] == "5_7"
    assert header["patient_position"] == "head_first" and header["patient_orientation"] is None
    d = miox.load(sdat)[0]
    assert d.meta["PatientName"] == "1024_2" and d.meta["ProtocolName"] == "2020_01_15"
    assert d.meta["PatientDoB"] == "01011970" and d.meta["SoftwareVersions"] == "5_7"


def test_spar_averages_examination_and_decoupling(tmp_path):
    sdat = _pair(tmp_path, 64, averages=64, scan_date="2023.07.24 17:06:25",
                 examination_name="Phantom", de_coupling='"NO"')
    d = miox.load(sdat)[0]
    assert d.meta["NumberOfAverages"] == 64 and d.meta["StudyDateTime"] == "2023-07-24T17:06:25"
    assert d.meta["StudyDescription"] == "Phantom" and d.meta["Decoupling"] == "NO"
    sdat = _pair(tmp_path, 64, averages=0, scan_date="1,5")
    d = miox.load(sdat)[0]
    assert not {"NumberOfAverages", "StudyDateTime", "StudyDescription", "Decoupling"} & set(d.meta)


def test_spar_numbers_are_numbers():
    value = PhilipsSparSdatReader.value
    assert value("rows", "16") == 16 and isinstance(value("rows", "16"), int)
    assert value("echo_time", "-30.500000") == -30.5 and value("x", "1.5e-3") == 0.0015
    assert value("x", "1e3") == 1000.0 and value("x", ".5") == 0.5 and value("x", "+2") == 2
    assert value("x", "") is None and value("nucleus", "1H") == "1H"
    assert value("patient_name", "12") == "12" and value("x", "0x10") == "0x10"


#**************************************************************************************************#
#                                               SDAT                                               #
#**************************************************************************************************#
def test_short_sdat_is_a_reader_error(tmp_path):
    sdat = _pair(tmp_path, 60)
    with pytest.raises(ReaderError, match=r"scan\.SDAT: 60 bytes.*1 rows of 8 samples \(64 bytes"):
        miox.load(sdat)


def test_rows_off_the_stated_grid_are_noted(tmp_path):
    fields = {"phase_encoding_enable": '"yes"', "dim2_direction": "x", "dim2_pnts": 2,
              "dim3_direction": "y", "dim3_pnts": 2}
    d = miox.load(_pair(tmp_path, 3 * 64, rows=3, **fields))[0]
    assert d.data.shape == (1, 1, 1, 8, 3)
    assert any("3 rows are not the 2 x 2 x 1 grid" in note for note in d.provenance.notes)
    (tmp_path / "grid").mkdir()
    d = miox.load(_pair(tmp_path / "grid", 4 * 64, rows=4, **fields))[0]
    assert d.data.shape == (2, 2, 1, 8)
    assert not any("are not the" in note for note in d.provenance.notes)


#**************************************************************************************************#
#                                          inversion time                                          #
#**************************************************************************************************#
def _siemens_values(inversion: list) -> dict:
    reader = SiemensDicomMrs()
    reader.protocol = lambda ds: {("alTE", "0"): 30000}
    reader._dicom_values = lambda ds, patient_id: {}
    csa = {"ImagingFrequency": [123.2], "ImagedNucleus": ["1H"], "RepetitionTime": [2000.0],
           "FlipAngle": [90.0], "TransmittingCoil": ["Body"], "SequenceName": ["svs_se"],
           "ReceivingCoil": ["Head"], "InversionTime": inversion}
    return reader._values_vx(pydicom.Dataset(), csa)


def test_siemens_inversion_time_of_zero_is_left_out():
    assert "InversionTime" not in _siemens_values([0.0])
    assert "InversionTime" not in _siemens_values([])
    assert _siemens_values([150.0])["InversionTime"][0] == pytest.approx(0.15)


def _uih_values(inversion) -> dict:
    ds = pydicom.Dataset()
    ds.TransmitterFrequency, ds.ResonantNucleus, ds.EchoTime = 128.2, "1H", 30.0
    ds.RepetitionTime, ds.FlipAngle, ds.SpectralWidth = 2000.0, 90.0, 2000.0
    for keyword in ("Manufacturer", "ManufacturerModelName", "DeviceSerialNumber",
                    "SoftwareVersions", "InstitutionName", "InstitutionAddress", "SequenceName",
                    "ProtocolName", "PatientPosition"):
        setattr(ds, keyword, "X")
    if inversion is not None:
        ds.InversionTime = inversion
    return UihDicomMrs().values(ds, Path("x.dcm"))


def test_uih_inversion_time_of_zero_is_left_out():
    assert "InversionTime" not in _uih_values(0.0)
    assert "InversionTime" not in _uih_values(None)
    assert _uih_values(150.0)["InversionTime"][0] == pytest.approx(0.15)


#**************************************************************************************************#
#                                            data/list                                             #
#**************************************************************************************************#
def test_data_list_is_read_by_itself(public_data, tmp_path):
    """The public HYPER data/list laid out as the .list states it (the scan name tells HYPER), the
    keys the .list does not state missing, with a note, and to be given."""
    source = public_data / "spec2nii_test_data" / "philips" / "hyper"
    if not (source / "raw_226.data").exists():
        pytest.skip("spec2nii test data not fetched")
    (tmp_path / "raw").mkdir()
    for suffix in (".data", ".list"):
        shutil.copy(source / f"raw_226{suffix}", tmp_path / "raw" / f"raw_226{suffix}")
    alone = miox.load(tmp_path / "raw" / "raw_226.data")
    assert [d.name for d in alone] == ["raw_226_hyper_short_te", "raw_226_hyper_edited",
                                       "raw_226_hyper_water_ref", "raw_226_NOI"]
    assert alone[0].meta["ProtocolName"] == "RawExp - HYPER"
    assert alone[0].meta["SoftwareVersions"] == "5.7-1" and alone[0].meta["EchoTime"] == 0.035
    assert all(d.missing == ("SpectrometerFrequency", "ResonantNucleus", "DwellTime")
               for d in alone)
    assert all(any("states neither frequency" in n for n in d.provenance.notes) for d in alone)
    assert alone[0].meta["OriginalFile"] == ["raw_226.data", "raw_226.list"]
    given = {"SpectrometerFrequency": 127.76, "ResonantNucleus": "1H", "DwellTime": 5e-4}
    [*_, noise] = miox.load(tmp_path / "raw" / "raw_226.data", given=given, complete=True)
    assert noise.dwelltime == 5e-4 and noise.meta.source["DwellTime"] == "given"


#**************************************************************************************************#
#                                       keys a header states                                       #
#**************************************************************************************************#
WHOLE_BODY = {"SpecificAbsorptionRateDefinition": "IEC_WHOLE_BODY",
              "SpecificAbsorptionRateValue": 0.04}
HEAD = {"SpecificAbsorptionRateDefinition": "IEC_HEAD", "SpecificAbsorptionRateValue": 0.2}


def _dicom_dataset(dicom: dict, **groups: dict) -> MRSData:
    """A dataset with this DICOM header, after the keys of DicomMrsReader are set."""
    sniff = Sniff(Path("x.dcm"), Format.DICOM_MRS)
    d = Reader().dataset(sniff, np.ones((1, 1, 1, 16), complex), None, {},
                         {"dicom": dicom} | groups, "", [], "test")
    reader = DicomMrsReader()
    reader._date_time(d, "Study")
    reader._stated_keys(d)
    return d


def _shared(*rates: dict) -> dict:
    """The shared functional groups with these SAR items."""
    timing = {"SpecificAbsorptionRateSequence": list(rates)}
    return {"SharedFunctionalGroupsSequence": [{"MRTimingAndRelatedParametersSequence": [timing]}]}


def test_dicom_study_time_and_patient_size():
    d = _dicom_dataset({"StudyDate": "20190117", "StudyTime": "090153.651000", "PatientSize": 1.93})
    assert d.meta["StudyDateTime"] == "2019-01-17T09:01:53.651000"
    assert d.meta["PatientHeight"] == 1.93 and d.meta.fields["PatientHeight"] == "dicom/PatientSize"
    d = _dicom_dataset({"StudyDate": "20190117", "PatientSize": 0.0})
    assert "StudyDateTime" not in d.meta and "PatientHeight" not in d.meta


@pytest.mark.parametrize("dicom, csa, expected", [
    (WHOLE_BODY, {}, 0.04), (HEAD, {}, None), (_shared(WHOLE_BODY, HEAD), {}, 0.04),
    (_shared(HEAD, WHOLE_BODY), {}, 0.04), (_shared(HEAD), {}, None),
    ({"SAR": 0.07}, {"SAR": 0.5}, 0.07),
    ({}, {"SAR": 0.07}, 0.07), ({}, {}, None)])
def test_dicom_sar_is_the_whole_body_value(dicom, csa, expected):
    d = _dicom_dataset(dicom, csa_image=csa)
    assert d.meta.get("SAR") == expected


def test_rda_averages_age_comment_and_study_time():
    header = {"NumberOfAverages": "16.000000", "PatientAge": "030Y", "InstanceComments": "_pwc_32 ",
              "StudyDate": "20190117", "StudyTime": "090153.651000"}
    values = SiemensRdaReader()._values(header, [])
    assert values == {"NumberOfAverages": (16, "NumberOfAverages"),
                      "PatientAge": ("030Y", "PatientAge"),
                      "ImageComments": ("_pwc_32", "InstanceComments"),
                      "StudyDateTime": ("2019-01-17T09:01:53.651000", "StudyTime")}
    assert "StudyDateTime" not in SiemensRdaReader()._values({"StudyDate": "20190117"}, [])

