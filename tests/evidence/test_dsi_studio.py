####################################################################################################
#                                       test_dsi_studio.py                                         #
####################################################################################################
#                                                                                                  #
# Authors: J. P. Merkofer (j.p.merkofer@tue.nl)                                                    #
#                                                                                                  #
# Created: 13/10/26                                                                                #
#                                                                                                  #
# Purpose: DSI Studio files against each other: a tensor fitted to NiiVue's demo .src (its         #
#          diffusion images and b-table) gives the FA its .fib holds, voxel by voxel (a wrong      #
#          voxel order drops the agreement to nothing, shuffled gradients to well below); the      #
#          CMU60 template's trans puts its grid on DSI Studio's MNI box; the 87 HCP1065 tracts as  #
#          .tt equal their .trk but for half a voxel (the .trk's TrackVis voxel corner).           #
#                                                                                                  #
####################################################################################################


#*************#
#   imports   #
#*************#
from __future__ import annotations

import zipfile
from pathlib import PurePosixPath

import numpy as np
import pytest

# own
from miox import load
from tests.conftest import PUBLIC_DATA

NIIVUE = PUBLIC_DATA / "niivue" / "packages" / "niivue" / "demos" / "images"
CMU60 = PUBLIC_DATA / "dsistudio_templates" / "CMU60.2mm.fib.gz"
HCP1065 = PUBLIC_DATA / "hcp1065"
TT_ZIP = HCP1065 / "hcp1065_avg_tracts_tt.zip"
TRK_ZIP = HCP1065 / "hcp1065_avg_tracts_trk.zip"


def fractional_anisotropy(signal: np.ndarray, bvalues: np.ndarray, directions: np.ndarray):
    """Log-linear tensor fit per voxel (rows of signal), FA of the eigenvalues."""
    g = directions
    design = np.c_[np.ones(len(bvalues)), -bvalues[:, None] * np.stack(
        [g[:, 0] ** 2, g[:, 1] ** 2, g[:, 2] ** 2, 2 * g[:, 0] * g[:, 1], 2 * g[:, 0] * g[:, 2],
         2 * g[:, 1] * g[:, 2]], axis=1)]
    coef = np.linalg.lstsq(design, np.log(np.maximum(signal, 1)).T, rcond=None)[0].T
    tensor = np.zeros((len(coef), 3, 3))
    for i, j, k in ((0, 0, 1), (1, 1, 2), (2, 2, 3), (0, 1, 4), (0, 2, 5), (1, 2, 6)):
        tensor[:, i, j] = tensor[:, j, i] = coef[:, k]
    values = np.linalg.eigvalsh(tensor)
    spread = ((values - values.mean(axis=1, keepdims=True)) ** 2).sum(axis=1)
    return np.sqrt(1.5 * spread / np.maximum((values ** 2).sum(axis=1), 1e-12))


def test_src_tensor_fit_gives_the_fib_fa():
    if not (NIIVUE / "dsistudio.src.gz").exists():
        pytest.skip("niivue demos not fetched")
    source = load(NIIVUE / "dsistudio.src.gz")[0]
    fa = next(d for d in load(NIIVUE / "dsistudio.fib.gz") if d.name.endswith("_dti_fa"))
    table = np.asarray(source.meta.vendor["b_table"], dtype=float).reshape(4, -1)
    signal = np.asarray(source.data, dtype=float).reshape(-1, source.data.shape[-1])
    b0 = signal[:, table[0] == 0].mean(axis=1)
    brain = b0 > np.percentile(b0, 70)
    ours = fractional_anisotropy(signal[brain], table[0], table[1:4].T)
    assert source.meta["DiffusionBValue"][:2] == [0.0, 2000.0]
    assert np.corrcoef(ours, np.asarray(fa.data, dtype=float).ravel()[brain])[0, 1] > 0.85


def test_template_trans_maps_onto_the_mni_box():
    if not CMU60.exists():
        pytest.skip("DSI Studio templates not fetched")
    image = load(CMU60)[0]
    assert image.data.shape == (79, 95, 69) and image.name.endswith("_fa0")
    corners = np.array([[0, 0, 0, 1], [78, 94, 68, 1]], dtype=float) @ image.affine.T
    assert np.allclose(corners[:, :3], [[78, 76, -50], [-78, -112, 86]])


def hcp1065_tracts() -> list[str]:
    """The tracts in the .tt zip, by their path inside it without the ending (none when the zip
    is not fetched)."""
    if not TT_ZIP.exists():
        return []
    with zipfile.ZipFile(TT_ZIP) as archive:
        return [n.removesuffix(".tt.gz") for n in archive.namelist() if n.endswith(".tt.gz")]


@pytest.mark.parametrize("tract", hcp1065_tracts() or [pytest.param(
    "", marks=pytest.mark.skip(reason="HCP1065 tract zips not fetched"))])
def test_hcp1065_tt_equals_its_trk_but_for_half_a_voxel(tmp_path, tract):
    """The HCP1065 tracts as .tt and as .trk.gz: the same grid, transform, streamlines and
    points. DSI Studio writes a .trk's voxel mm as the .tt voxel coordinates times the voxel
    size, without TrackVis's half voxel to the voxel corner, which nibabel takes off: in voxel
    coordinates every .trk point lies exactly half a voxel below its .tt point."""
    if not TRK_ZIP.exists():
        pytest.skip("HCP1065 .trk zip not fetched")
    paths = []
    for archive_path, ending in ((TT_ZIP, ".tt.gz"), (TRK_ZIP, ".trk.gz")):
        path = tmp_path / f"{PurePosixPath(tract).name}{ending}"
        with zipfile.ZipFile(archive_path) as archive:
            path.write_bytes(archive.read(tract + ending))
        paths.append(path)
    [tt], [trk] = load(paths[0]), load(paths[1])
    affine = np.array(tt.reference["voxel_to_rasmm"])
    assert np.array_equal(affine, trk.reference["voxel_to_rasmm"])
    assert tt.reference["dimensions"] == list(trk.reference["dimensions"])
    assert tt.name == trk.name and np.array_equal(tt.offsets, trk.offsets)
    to_voxels = np.linalg.inv(affine)
    tt_voxels, trk_voxels = (p @ to_voxels[:3, :3].T + to_voxels[:3, 3]
                             for p in (tt.points, trk.points))
    assert np.array_equal(trk_voxels, tt_voxels - 0.5)
