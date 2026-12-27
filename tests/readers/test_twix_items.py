####################################################################################################
#                                        test_twix_items.py                                        #
####################################################################################################
#                                                                                                  #
# Authors: J. P. Merkofer (j.p.merkofer@tue.nl)                                                    #
#                                                                                                  #
# Created: 19/11/26                                                                                #
#                                                                                                  #
# Purpose: Siemens twix spectroscopy: the scan before what is stored with it, phase correction     #
#          streams as stored, one slice normal for grid and affine, k-space where a grid is not    #
#          reconstructed, layouts of rare counter sets (synthetic streams), MEGA conditions on a   #
#          counter of their own named, an unknown sex, and age, height, transmit coil and the      #
#          time of the first readout.                                                              #
#                                                                                                  #
####################################################################################################


#*************#
#   imports   #
#*************#
from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
import pytest
from mapvbvd import mapVBVD

# own
import miox
from miox.readers.siemens_twix import TwixCsi
from miox.readers.siemens_twix_mrs import SiemensGsl, TwixMrs
from tests.conftest import PUBLIC_DATA

SIEMENS = PUBLIC_DATA / "spec2nii_test_data" / "Siemens"
XA20 = SIEMENS / "XAData/XA20/twix/meas_MID00027_FID07653_svs_se_30_WS_on.dat"
ISTHMUS = SIEMENS / "hyper_isthmus/meas_MID00034_FID65022_smm_svs_isthmus_gls_scnh.dat"
SLASER = SIEMENS / "special_cases_slaser_dkd/twix"
VB_CSI = SIEMENS / "VBData/Twix/meas_MID139_csi_se_3D_T_C23_5_S20_3_10_FID108729.dat"
COLUMBIA = PUBLIC_DATA / "cows" / "sub-01_acq-01_svs_slaser_vapor7_metab_PFL.dat"


class Stream:
    """A stream as pyMapVBVD gives it: the squeezed data by any index, its dimensions."""
    softwareVersion, filename = "vd", "/x/meas.dat"
    timestamp = np.array([13679366.0, 13679966.0])  # 09:29:58.415, then 1.5 s later

    def __init__(self, data: np.ndarray, dims: list[str]):
        self.data, self.sqzDims = data, dims

    def __getitem__(self, key) -> np.ndarray:
        return self.data


def measurement(software: str = "syngo MR E11", sequence: str = "svs_se", yaps: dict | None = None,
                meas: dict | None = None, **streams: Stream) -> TwixMrs:
    hdr = {
        "Dicom": {"SoftwareVersions": software, "lFrequency": 123.2e6, "Manufacturer": "",
                  "ManufacturersModelName": "", "DeviceSerialNumber": 1.0,
                  "InstitutionName": "", "InstitutionAddress": "", "tProtocolName": ""},
        "Meas": {"tSequenceString": sequence, "tSequenceFileName": f"%SiemensSeq%\\{sequence}",
                 "tPatientPosition": "HFS", "tPatientName": "", "PatientBirthDay": 1.0,
                 "tICEProgramName": "", "flUsedPatientWeight": 70.0} | (meas or {}),
        "MeasYaps": {("sRXSPEC", "alDwellTime", "0"): 250000.0, ("alTR", "0"): 2e6,
                     ("adFlipAngleDegree", "0"): 90.0,
                     ("sTXSPEC", "asNucleusInfo", "0", "tNucleus"): '"1H"'} | (yaps or {}),
        "Phoenix": {("alTE", "0"): 30000.0, ("sWipMemBlock", "adFree", "8"): 1.9,
                    ("sWipMemBlock", "adFree", "9"): 4.56, ("sWipMemBlock", "adFree", "10"): 3.67},
        "Config": {"SequenceFileName": ""},
    }
    return TwixMrs({"hdr": hdr} | streams, Path("meas.dat"))


def signal(*shape: int) -> np.ndarray:
    rng = np.random.default_rng(0)
    return (rng.normal(size=shape) + 1j * rng.normal(size=shape)).astype(np.complex64)


def load(path: Path) -> list:
    if not path.exists():
        pytest.skip(f"{path.name} not fetched")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return miox.load(path)


def stored(path: Path, stream: str) -> tuple[np.ndarray, list[str]]:
    """The stream as pyMapVBVD reads it (oversampling kept) and its dimensions."""
    twix = mapVBVD(str(path), quiet=True)
    source = (twix[-1] if isinstance(twix, list) else twix)[stream]
    source.flagRemoveOS, source.squeeze = False, True
    return source[""], list(source.sqzDims)


#**************************************************************************************************#
#                                          dataset order                                           #
#**************************************************************************************************#
@pytest.mark.parametrize("path, suffixes", [
    (XA20, ["", "_ref", "_meas1", "_meas1_noise", "_meas1_rtfeedback"]),
    (ISTHMUS, ["_short_te", "_edited", "_ref_edited", "_ref_short_te", "_meas1_noise"]),
    (SLASER / "meas_MID00054_FID16507_svs_slaser_dkd_von_wrs1.dat",
     ["", "_rf_off", "_rf_grads_ovs_off", "_phasecor", "_meas1_noise"]),
    (COLUMBIA, ["", "_ref", "_meas1_noise"]),
])
def test_the_scan_comes_first_then_what_is_stored_with_it(path, suffixes):
    """ISTHMUS stores the 80 ms water reference at transient 0, the short-TE one at 33; the
    adjustment measurement stored before the scan follows it."""
    assert [d.name.removeprefix(path.stem) for d in load(path)] == suffixes


def test_xa_reference_follows_the_scan_in_a_synthetic_stream():
    data = signal(8, 2, 4, 2)
    mrs = measurement("syngo MR XA30", image=Stream(data, ["Col", "Cha", "Ave", "Phs"]))
    scan, ref = mrs._single("image", np.eye(4), {})
    assert (scan.name, ref.name) == ("", "_ref")
    assert np.array_equal(scan.data[0, 0, 0], data[..., 1].conj())


#**************************************************************************************************#
#                                        phase correction                                          #
#**************************************************************************************************#
@pytest.mark.parametrize("sequence", ("svs_slaserVOI_dkd2", "mgs_svs_ed"))
def test_phase_correction_stream_is_points_coils_frames(sequence):
    data = signal(8, 2, 3)
    yaps = {("sSpecPara", "lAutoRefScanMode"): 8.0, ("sSpecPara", "lAutoRefScanNo"): 4.0,
            ("lAverages",): 16.0}
    mrs = measurement(sequence=sequence, yaps=yaps,
                      image=Stream(signal(8, 2, 32), ["Col", "Cha", "Set"]),
                      phasecor=Stream(data, ["Col", "Set", "Cha"]))
    [phasecor] = mrs.spectra("phasecor")
    assert phasecor.name == "meas_phasecor" and phasecor.tags == ("DIM_COIL", "DIM_DYN")
    assert np.array_equal(phasecor.data[0, 0, 0], data.conj().transpose(0, 2, 1))
    [one] = measurement(sequence=sequence, yaps=yaps,
                        phasecor=Stream(data[:, 0], ["Col", "Cha"])).spectra("phasecor")
    assert one.data.shape == (1, 1, 1, 8, 3) and one.tags == ("DIM_COIL",)


def test_slaser_phase_correction_streams_convert():
    files = sorted(SLASER.glob("*.dat"))
    if not files:
        pytest.skip("sLASER special cases not fetched")
    for path in files:
        datasets = load(path)
        [phasecor] = [d for d in datasets if d.name == path.stem + "_phasecor"]
        data, dims = stored(path, "phasecor")
        assert dims == ["Col", "Cha"] and np.array_equal(phasecor.data[0, 0, 0], data.conj())
        assert not any("not converted" in n for d in datasets for n in d.provenance.notes)


#**************************************************************************************************#
#                                              grids                                               #
#**************************************************************************************************#
def test_grid_orientation_is_the_affines_slice_normal():
    """A coronal slice without a VoI: the reconstruction's orientation is the slice's."""
    slice_normal = {("sSliceArray", "asSlice", "0", "sNormal", "dCor"): 1.0}
    csi = TwixCsi(measurement(sequence="csi_se", yaps=slice_normal))
    assert csi.orientation() == SiemensGsl.CORONAL
    tilted = slice_normal | {("sSpecPara", "sVoI", "sNormal", "dTra"): 1.0,
                             ("sSliceArray", "asSlice", "0", "sNormal", "dSag"): 0.2}
    mrs = measurement(sequence="csi_se", yaps=tilted)
    assert TwixCsi(mrs).orientation() == SiemensGsl.orientation(mrs.normal(True))


def test_unreconstructed_grid_is_the_stored_k_space():
    [d] = load(VB_CSI)
    data, dims = stored(VB_CSI, "image")
    assert dims == ["Col", "Cha", "Lin", "Phs", "Seg"]
    assert d.name == VB_CSI.stem + "_kspace" and d.meta["kSpace"] == [True, True, True]
    assert np.any(d.data) and np.array_equal(d.data, data.conj().transpose(2, 3, 4, 0, 1))
    assert list(d.dim_tags)[:1] == ["DIM_COIL"]
    stated = d.meta.vendor["MeasYaps"]["sRXSPEC.alDwellTime[0]"]  # ns, of the stored points
    assert d.dwelltime == pytest.approx(stated / 1e9) and d.data.shape[3] == 1056
    assert sum(n.startswith("k-space, not reconstructed") for n in d.provenance.notes) == 1


def test_k_space_of_a_synthetic_grid():
    data = signal(8, 2, 5, 3, 4)  # Col, Cha, Lin, Ave, Seg
    yaps = {("sSliceArray", "asSlice", "0", "sNormal", "dTra"): 1.0}
    meas = {"lFinalMatrixSizePhase": 8.0, "lFinalMatrixSizeRead": 8.0, "lFinalMatrixSizeSlice": 1.0}
    mrs = measurement(sequence="csi_se", yaps=yaps, meas=meas,
                      image=Stream(data, ["Col", "Cha", "Lin", "Ave", "Seg"]))
    assert mrs.kind == "mrsi"
    kspace = mrs._kspace("image", np.eye(4), {})
    assert kspace.name == "_kspace" and kspace.tags == ("DIM_COIL", "DIM_DYN")
    assert kspace.values["kSpace"] == ([True, True, False], None)
    assert kspace.dwelltime == pytest.approx(2.5e-4) and mrs.dwelltime() == pytest.approx(5e-4)
    assert np.array_equal(kspace.data[:, :, 0], data.conj().transpose(2, 4, 0, 1, 3))
    [note] = kspace.notes
    assert note.startswith("k-space, not reconstructed") and "Lin, Seg" in note


#**************************************************************************************************#
#                                        rare counter sets                                         #
#**************************************************************************************************#
def test_edited_scan_with_more_counters_than_dimensions_is_split_by_its_last_counter():
    """(points, Cha, Ide, Ave) of a MEGA scan: two conditions, the transients one dataset each."""
    data = signal(8, 2, 3, 4)
    mrs = measurement(sequence="mgs_svs_ed", image=Stream(data, ["Col", "Cha", "Ide", "Ave"]))
    spectra = mrs._single("image", np.eye(4), {})
    assert [s.name for s in spectra] == ["_Ave000", "_Ave001"]
    for n, s in enumerate(spectra):
        assert s.data.shape == (1, 1, 1, 8, 2, 3, 2)
        assert s.tags[:2] == ("DIM_COIL", "DIM_USER_0") and s.tags[2][0] == "DIM_EDIT"
        assert np.array_equal(s.data[0, 0, 0], data[..., 2 * n:2 * n + 2].conj())


@pytest.mark.parametrize("sequence, counters, wip, expected, pulses", [
    ("svs_edit_859G", ["Col", "Cha", "Ave", "Ide"], {"7": 1.7, "8": 100.0, "9": 4.7},
     ["ON", "OFF"], {"ON": 1.7, "OFF": 7.7}),
    ("svs_edit_859G", ["Col", "Cha", "Ave", "Ide"], {"9": 4.7}, ["ON", "OFF"], None),
    ("eja_svs_mslaser", ["Col", "Cha", "Eco", "Set"], {"2": 7.7, "3": 1.7, "6": 100.0},
     ["OFF", "ON"], {"OFF": 7.7, "ON": 1.7}),
    ("eja_svs_mslaser", ["Col", "Cha", "Eco", "Set"], {"2": 1.9, "3": 7.5}, ["ON", "OFF"],
     {"ON": 1.9, "OFF": 7.5}),
    ("eja_svs_mpress", ["Col", "Cha", "Eco", "Set"], {"2": 7.5, "3": 1.9},  # CMRR's protocols
     ["OFF", "ON"], {"OFF": 7.5, "ON": 1.9}),
    ("eja_svs_mpress", ["Col", "Cha", "Eco", "Set"], {"2": 1.9, "3": 7.5}, ["ON", "OFF"],
     {"ON": 1.9, "OFF": 7.5}),
    ("svs_edit_529", ["Col", "Cha", "Eco", "Set"], {"0": 1.9, "1": 60.0, "2": 4.68},
     ["ON", "OFF"], {"ON": 1.9, "OFF": 7.46}),
    ("svs_edit_529", ["Col", "Cha", "Eco", "Set"], {"0": 1.9, "1": 45.0, "2": 1.7},  # MM
     ["ON", "OFF"], {"ON": 1.9, "OFF": 1.5}),  # suppressed: both pulses below water
])
def test_mega_conditions_on_a_counter_of_their_own_are_named(sequence, counters, wip, expected,
                                                             pulses):
    shape = [8, 2, 2, 4] if counters[2] == "Eco" else [8, 2, 4, 2]
    mrs = measurement(sequence=sequence, image=Stream(signal(*shape), counters))
    phoenix = mrs.hdr["Phoenix"]
    for index in ("8", "9", "10"):  # the helper's MEGA pulses of mgs_svs_ed
        del phoenix[("sWipMemBlock", "adFree", index)]
    phoenix |= {("sWipMemBlock", "adFree", k): v for k, v in wip.items()}
    [d] = mrs._single("image", np.eye(4), {})
    tag = d.tags[counters.index("Ide" if "Ide" in counters else "Eco") - 1]  # tags follow Col
    assert tag[0] == "DIM_EDIT" and tag[2] == {"EditCondition": expected}
    if pulses is None:
        assert "EditPulse" not in d.values
    else:
        stated = {c: p["PulseOffset"] for c, p in d.values["EditPulse"][0].items()}
        assert stated == pytest.approx(pulses) and list(stated) == expected



def test_wip_block_spelt_as_on_vb_is_read():
    """VB headers spell the block sWiPMemBlock."""
    mrs = measurement(sequence="svs_edit_529", image=Stream(signal(8, 2, 2, 4),
                                                          ["Col", "Cha", "Eco", "Set"]))
    mrs.hdr["Phoenix"] = {("alTE", "0"): 68000.0, ("sWiPMemBlock", "adFree", "0"): 1.9,
                          ("sWiPMemBlock", "adFree", "2"): 4.68}
    [d] = mrs._single("image", np.eye(4), {})
    pulse, source = d.values["EditPulse"]
    assert source == "Phoenix/sWiPMemBlock.adFree[0]"
    offsets = {c: p["PulseOffset"] for c, p in pulse.items()}
    assert offsets == pytest.approx({"ON": 1.9, "OFF": 7.46})


@pytest.mark.parametrize("sequence, counters, shape, wip, tags", [
    ("svs_edit_859G", ["Col", "Cha", "Ave", "Ide"], [8, 2, 4, 3], {},  # not two conditions
     ("DIM_COIL", "DIM_DYN", "DIM_USER_0")),
    ("eja_svs_mslaser", ["Col", "Cha", "Eco", "Set"], [8, 2, 2, 4], {},  # no pulse stated
     ("DIM_COIL", "DIM_EDIT", "DIM_DYN")),
    ("eja_svs_mslaser", ["Col", "Cha", "Eco", "Set"], [8, 2, 2, 4], {"2": 7.7},  # one stated
     ("DIM_COIL", "DIM_EDIT", "DIM_DYN")),
    ("eja_svs_mpress", ["Col", "Cha", "Eco", "Set"], [8, 2, 2, 4], {"2": 1.9, "3": 1.7},
     ("DIM_COIL", "DIM_EDIT", "DIM_DYN")),  # both below water
])
def test_mega_conditions_left_unnamed(sequence, counters, shape, wip, tags):
    mrs = measurement(sequence=sequence, image=Stream(signal(*shape), counters))
    mrs.hdr["Phoenix"] |= {("sWipMemBlock", "adFree", k): v for k, v in wip.items()}
    [d] = mrs._single("image", np.eye(4), {})
    assert d.tags == tags


def test_split_names_follow_the_counters_of_the_axes():
    data = signal(8, 2, 3, 4, 2, 2)

    def one(name, array, keys, tags):
        return name, array

    pieces = TwixMrs._split(data, ["Cha", "Ave", "Eco", "Ide", "Idb"], [], one, {})
    assert [name for name, _ in pieces] == ["_Ide000_Idb000", "_Ide000_Idb001", "_Ide001_Idb000",
                                           "_Ide001_Idb001"]
    assert np.array_equal(pieces[2][1], data[..., 1, 0])


@pytest.mark.parametrize("coils", (1, 3))
def test_xa_reference_of_one_or_several_coils(coils):
    """(points[, coils], transients, Phs): Phs 0 holds 2 reference transients, the rest zero."""
    shape = (8, coils, 4, 2) if coils > 1 else (8, 4, 2)
    order = ["Cha", "Ave", "Phs"] if coils > 1 else ["Ave", "Phs"]
    data = signal(*shape)
    data[..., 2:, 0] = 0
    mrs = measurement("syngo MR XA30", image=Stream(data, ["Col"] + order))
    scan, reference, counters = mrs._xa_reference(data, order)
    assert counters == order[:-1] and np.array_equal(scan, data[..., 1])
    assert np.array_equal(reference, data[..., :2, 0])
    scan, ref = mrs._single("image", np.eye(4), {})
    assert ref.tags == (("DIM_COIL", "DIM_DYN") if coils > 1 else ("DIM_DYN",))
    assert ref.data.shape == (1, 1, 1) + shape[:-2] + (2,)


#**************************************************************************************************#
#                                               keys                                               #
#**************************************************************************************************#
@pytest.mark.parametrize("sex, expected", [(1.0, "F"), (2.0, "M"), (3.0, "O"), (0.0, None),
                                           ("", None), (None, None)])
def test_xa_unknown_sex_leaves_the_key_out(sex, expected):
    meas = {} if sex is None else {"PatientSex": sex}
    mrs = measurement("syngo MR XA30", meas=meas, image=Stream(signal(8), ["Col"]))
    values = mrs.values("image")
    assert values.get("PatientSex", (None,))[0] == expected
    assert values["PatientName"] == ("", "Meas/tPatientName")


AGES = [(30.0, 1930.0, (30, 1.93)), (30.001369, 1651.003418, (30.001369, 1.651003418)),
        (0.0, 0.0, (None, None)), ("xxx", "", (None, None)), (None, None, (None, None))]
TX = ("sCoilSelectMeas", "aTxCoilSelectData", "0", "asList", "0", "sCoilElementID", "tCoilID")
TX_FIELD = "MeasYaps/sCoilSelectMeas.aTxCoilSelectData[0].asList[0].sCoilElementID.tCoilID"


@pytest.mark.parametrize("age, height, expected", AGES)
def test_age_in_years_and_height_in_metres_where_stated(age, height, expected):
    mrs = measurement(meas={} if height is None else {"flPatientHeight": height},
                      image=Stream(signal(8), ["Col"]))
    if age is not None:
        mrs.hdr["Dicom"]["flPatientAge"] = age
    values = mrs.values("image")
    assert (values.get("PatientAge", (None,))[0],
            values.get("PatientHeight", (None,))[0]) == pytest.approx(expected)


@pytest.mark.parametrize("yaps, expected", [({}, ("Body", "Dicom/TransmittingCoil")),
                                            ({TX: '"Tx_1"'}, ("Tx_1", TX_FIELD))])
def test_transmit_coil_from_the_dicom_buffer_unless_the_protocol_names_it(yaps, expected):
    mrs = measurement("syngo MR XA30", yaps=yaps, image=Stream(signal(8), ["Col"]))
    mrs.hdr["Dicom"]["TransmittingCoil"] = "Body"
    assert mrs.values("image")["TxCoil"] == expected


def test_acquisition_time_is_the_first_time_stamp_of_the_stream():
    mrs = measurement(image=Stream(signal(8), ["Col"]))
    assert mrs.values("image")["AcquisitionTime"] == ("09:29:58.415000", None)
