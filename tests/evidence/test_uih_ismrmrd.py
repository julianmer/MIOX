####################################################################################################
#                                       test_uih_ismrmrd.py                                        #
####################################################################################################
#                                                                                                  #
# Authors: J. P. Merkofer (j.p.merkofer@tue.nl)                                                    #
#                                                                                                  #
# Created: 30/11/26                                                                                #
#                                                                                                  #
# Purpose: UIH spectroscopy stored as ISMRMRD raw data against the scanner's DICOM of the same     #
#          scans (spec2nii test data): the single voxel's water reference point for point at       #
#          500 µs and its voxel in the same place, the 2-D CSI reconstruction voxel for voxel with #
#          the same geometry, and the 3-D grid, not checked, given as the k-space stored.          #
#                                                                                                  #
####################################################################################################


#*************#
#   imports   #
#*************#
from __future__ import annotations

import numpy as np
import pytest

# own
from miox import MRSData, load
from tests.conftest import PUBLIC_DATA

UIH = PUBLIC_DATA / "spec2nii_test_data" / "UIH"
SVS = UIH / "mrs_data" / "UID_191716063826303_svs_press_te144.h5"
SVS_DICOM = UIH / "mrs_data" / "dicom" / "svs_press_te144_SVS_801" / "00000001.dcm"
CSI = UIH / "mrs_data" / "UID_191716063827322_csi_hise_te144.h5"
CSI_DICOM = UIH / "mrs_data" / "dicom" / "csi_hise_te144_CSI_1201" / "00000000.dcm"
CSI_3D = UIH / "mrs_3d" / "UID_191716063827984_csi_hise_3d_te144.h5"


def datasets(path) -> dict[str, MRSData]:
    if not path.exists():
        pytest.skip(f"{path.name} not fetched")
    found = load(path)
    stem = path.stem if all(d.name.startswith(path.stem) for d in found) else found[0].name
    return {d.name.removeprefix(stem): d for d in found}  # by suffix


def combined(data: np.ndarray, reference: np.ndarray) -> np.ndarray:
    """Coils (last axis) combined with the conjugate of the reference's first points."""
    first = reference[..., :8, :].mean(axis=-2)
    weights = np.conj(first) / (np.linalg.norm(first, axis=-1, keepdims=True) + 1e-30)
    return (data * weights[..., None, :]).sum(axis=-1)


def match(x: np.ndarray, y: np.ndarray) -> float:
    return abs(np.vdot(x, y)) / (np.linalg.norm(x) * np.linalg.norm(y))


def test_single_voxel_water_reference_matches_the_scanner():
    ours = datasets(SVS)
    scanner = datasets(SVS_DICOM)
    assert set(ours) == {"", "_wref", "_noise"}
    assert ours[""].shape == (1, 1, 1, 2048, 17, 128)
    assert ours[""].dwelltime == pytest.approx(scanner[""].dwelltime) == pytest.approx(500e-6)
    water = np.asarray(ours["_wref"].data)[0, 0, 0, :, :, 0]  # the reference before the scan
    x = combined(water, water)
    assert match(x, np.asarray(scanner["_wref"].data).ravel()) > 0.999
    assert ours[""].meta.source["ResonantNucleus"] == "assumed: 1H"
    assert ours[""].meta["ReferencePPM"] == scanner[""].meta["ReferencePPM"] == 4.7
    # the raw header's voxel centre; the DICOM's once its slice axis rule is applied
    assert np.allclose(ours[""].affine, scanner[""].affine, atol=1e-6)


def test_2d_csi_matches_the_scanner():
    ours = datasets(CSI)[""]
    scanner = datasets(CSI_DICOM)[""]
    assert ours.dim_tags[0] == "DIM_COIL"
    assert np.allclose(ours.affine, scanner.affine, atol=1e-3)
    data = np.asarray(ours.data)
    x, y = combined(data, data), np.asarray(scanner.data)
    signal = np.abs(y[..., :32]).sum(axis=-1)
    voxels = [i for i in np.ndindex(signal.shape) if signal[i] > 0.3 * signal.max()]
    found = [match(x[i], y[i]) for i in voxels]
    assert np.median(found) > 0.995 and min(found) > 0.97


def test_3d_csi_is_given_as_the_k_space_stored():
    found = datasets(CSI_3D)
    kspace = found["_kspace"]
    assert kspace.shape == (8, 8, 8, 1024, 17) and np.any(kspace.data)
    assert kspace.meta["kSpace"] == [True, True, True]
    assert any(note.startswith("k-space, not reconstructed") for note in kspace.provenance.notes)
