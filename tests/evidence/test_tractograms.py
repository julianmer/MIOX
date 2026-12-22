####################################################################################################
#                                      test_tractograms.py                                         #
####################################################################################################
#                                                                                                  #
# Authors: J. P. Merkofer (j.p.merkofer@tue.nl)                                                    #
#                                                                                                  #
# Created: 12/10/26                                                                                #
#                                                                                                  #
# Purpose: trx-test-data's gold standard: the same 13 streamlines as .trk, .tck, .trx (zip and     #
#          folder) and .vtk equal the published RAS mm points (the .vtk in LPS), their per-point   #
#          and per-streamline data equal the published JSON, and the stated reference maps the     #
#          published voxel coordinates to the RAS points and equals the reference image's affine.  #
#          A gzipped .trk, .tck or .tsf reads as the file it holds. NiiVue's demos: a .tsf has its #
#          .tck's point counts; a DSI Studio .tt tract lies where its name says.                   #
#                                                                                                  #
####################################################################################################


#*************#
#   imports   #
#*************#
from __future__ import annotations

import gzip
import json

import nibabel as nib
import numpy as np
import pytest

# own
from miox import load
from miox.sniffing import Format, sniff
from tests.conftest import PUBLIC_DATA

DATA = PUBLIC_DATA / "trx_test_data"
LPS = np.array([-1.0, -1.0, 1.0])


def needed(*paths):
    for path in paths:
        if not path.exists():
            pytest.skip(f"{path.name} not fetched")


@pytest.mark.parametrize("name", ["gs.trk", "gs.tck", "gs.trx", "gs_fldr.trx", "gs.vtk"])
def test_points_equal_the_gold_standard(name):
    path, gold = DATA / name, DATA / "gs_rasmm_space.txt"
    needed(path, gold)
    [t] = load(path)
    points = t.points * LPS if name.endswith(".vtk") else t.points
    assert t.n_streamlines == 13
    assert np.array_equal(t.offsets, np.arange(0, 105, 8))
    assert np.allclose(points, np.loadtxt(gold), atol=1e-5)


@pytest.mark.parametrize("name", ["gs.trk", "gs.trx", "gs_fldr.trx"])
def test_point_and_streamline_data_equal_the_gold_standard(name):
    path = DATA / name
    needed(path, DATA / "points_data.txt", DATA / "streamlines_data.txt")
    [t] = load(path)
    for key, values in json.loads((DATA / "points_data.txt").read_text()).items():
        assert np.array_equal(t.point_data[key].ravel(), np.concatenate(values).ravel())
    random = json.loads((DATA / "streamlines_data.txt").read_text())["random_coord"]
    assert np.array_equal(t.streamline_data["random_coord"], random)


@pytest.mark.parametrize("name", ["gs.trk", "gs.trx"])
def test_reference_maps_voxels_to_ras(name):
    """The stated voxel-to-RAS affine takes the published voxel coordinates to the published RAS
    points and equals the affine of the reference image gs.nii."""
    path = DATA / name
    needed(path, DATA / "gs_vox_space.txt", DATA / "gs.nii")
    [t] = load(path)
    affine = np.array(t.reference["voxel_to_rasmm"])
    voxels = np.loadtxt(DATA / "gs_vox_space.txt")
    assert np.allclose(voxels @ affine[:3, :3].T + affine[:3, 3], t.points, atol=1e-5)
    assert np.allclose(affine, nib.load(DATA / "gs.nii").affine, atol=1e-6)
    assert list(t.reference["dimensions"]) == [5, 10, 20]


@pytest.mark.parametrize(("name", "fmt"), [("gs.trk", Format.TRK), ("gs.tck", Format.TCK)])
def test_gzipped_tracks_read_as_the_file_they_hold(tmp_path, name, fmt):
    """A .trk.gz (as DSI Studio writes them) or .tck.gz gives the streamlines, data and
    reference of the file it holds, under the same name."""
    needed(DATA / name)
    gzipped = tmp_path / f"{name}.gz"
    gzipped.write_bytes(gzip.compress((DATA / name).read_bytes()))
    [plain], [t] = load(DATA / name), load(gzipped)
    assert sniff(gzipped).format == fmt and t.name == plain.name == "gs"
    assert np.array_equal(t.points, plain.points) and np.array_equal(t.offsets, plain.offsets)
    assert t.point_data.keys() == plain.point_data.keys()
    assert all(np.array_equal(t.point_data[k], plain.point_data[k]) for k in t.point_data)
    assert t.reference == plain.reference


NIIVUE = PUBLIC_DATA / "niivue" / "packages" / "niivue" / "demos" / "images"


def test_track_scalars_follow_their_tck():
    """NiiVue's demo .tsf was sampled on its .tck: one value per point, streamline by
    streamline."""
    if not (NIIVUE / "mni152.SLF1_R.tsf").exists():
        pytest.skip("niivue demos not fetched")
    scalars, tracks = load(NIIVUE / "mni152.SLF1_R.tsf")[0], load(NIIVUE / "tract.SLF1_R.tck")[0]
    assert scalars.points is None
    assert np.array_equal(np.diff(scalars.offsets), np.diff(tracks.offsets))
    assert len(scalars.point_data["values"]) == tracks.n_points


def test_gzipped_track_scalars_read_as_the_tsf_they_hold(tmp_path):
    """A .tsf.gz gives the offsets, values and header of the .tsf it holds, under the same
    name."""
    path = NIIVUE / "mni152.SLF1_R.tsf"
    needed(path)
    gzipped = tmp_path / f"{path.name}.gz"
    gzipped.write_bytes(gzip.compress(path.read_bytes()))
    [plain], [t] = load(path), load(gzipped)
    assert sniff(gzipped).format == Format.TSF and t.name == plain.name == "mni152.SLF1_R"
    assert np.array_equal(t.offsets, plain.offsets)
    assert np.array_equal(t.point_data["values"], plain.point_data["values"])
    assert t.meta == plain.meta


def test_dsi_studio_tract_lies_where_its_name_says():
    """TR_S_R (superior thalamic radiation, right) in DSI Studio's MNI mm: right hemisphere, from
    the thalamus up to the cortex."""
    if not (NIIVUE / "TR_S_R.tt.gz").exists():
        pytest.skip("niivue demos not fetched")
    tract = load(NIIVUE / "TR_S_R.tt.gz")[0]
    low, high = tract.points.min(axis=0), tract.points.max(axis=0)
    assert tract.n_streamlines == 1159 and low[0] > 0  # right of the midline
    assert low[2] < 5 and high[2] > 60  # thalamus to the cortex
    assert np.all(np.abs(tract.points) < 120)  # inside the MNI box
