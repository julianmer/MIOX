####################################################################################################
#                                     test_decisions_bruker.py                                     #
####################################################################################################
#                                                                                                  #
# Authors: J. P. Merkofer (j.p.merkofer@tue.nl)                                                    #
#                                                                                                  #
# Created: 03/12/26                                                                                #
#                                                                                                  #
# Purpose: Bruker further acquisition jobs of spectroscopy scans laid out by their own entry of    #
#          ACQ_jobs, the note on ParaVision 360 complex 2dseq spectra and gradient shape files.    #
#                                                                                                  #
####################################################################################################


#*************#
#   imports   #
#*************#
from __future__ import annotations

import re
import shutil
from pathlib import Path

import numpy as np
import pytest

# own
import miox
from miox.readers.rf_pulse import BrukerShapeReader
from miox.sniffing import Format, Kind, Sniff

BRUKER = "spec2nii_test_data/bruker"
SHAPES = "bruker_data_test/data/zipped/ibuprofen/fid/cosy/3"


#**************************************************************************************************#
#                                             helpers                                              #
#**************************************************************************************************#
def _sample(public_data: Path, name: str) -> Path:
    path = public_data / name
    if not path.exists():
        pytest.skip(f"{name} not fetched")
    return path


def _scan(public_data: Path, tmp_path: Path, scan: str, *names: str) -> Path:
    """A copy of the entries ``names`` of the Bruker scan folder ``scan`` (e.g. PV-6.0.1/9)."""
    source = _sample(public_data, f"{BRUKER}/{scan}")
    target = tmp_path / scan
    target.mkdir(parents=True)
    for name in names:
        copy = shutil.copytree if (source / name).is_dir() else shutil.copy
        copy(source / name, target / name)
    return target


def _set(path: Path, name: str, text: str) -> None:
    """The JCAMP-DX parameter ``name`` of ``path`` set to ``text``."""
    content = path.read_bytes().decode("latin-1")
    pattern = re.compile(rf"##\${re.escape(name)}=.*?(?=\n##|\n\$\$)\n?", re.S)
    assert pattern.search(content), name
    content = pattern.sub(lambda _: f"##${name}={text}\n", content, count=1)
    path.write_bytes(content.encode("latin-1"))


#**************************************************************************************************#
#                                    further acquisition jobs                                      #
#**************************************************************************************************#
def test_bruker_navigator_job_laid_out_by_its_entry(public_data):
    # PV 6.0.1 STEAM: job1 is the navigator, (272, 1, 1, 16, 12.7, 4401.4, -1, 16): 136 complex
    # points per scan, 16 scans; its signal is largest at the first point, so the 68 points
    # PVM_DigShift states for job0 are not left out
    path = _sample(public_data, f"{BRUKER}/PV-6.0.1/9/rawdata.job1")
    [d] = miox.load(path)
    values = np.fromfile(path, "<i4").reshape(16, 136, 2)
    expected = (values[..., 0] + 1j * values[..., 1]).conj().T
    assert d.shape == (1, 1, 1, 136, 16) and d.dim_tags[0] == "DIM_DYN"
    assert np.array_equal(d.data[0, 0, 0], expected)
    assert np.argmax(np.abs(expected).sum(axis=1)) == 0
    assert d.dwelltime == pytest.approx(1 / 4401.40845070423)
    assert d.name == "Rawdata_job1_9" and d.meta["OriginalFile"] == ["9/rawdata.job1"]
    assert any("every point kept" in n for n in d.provenance.notes)


def test_bruker_labelled_job_takes_its_own_entry(public_data, tmp_path):
    # ParaVision 360 labels its jobs: rawdata.job1 is the entry labelled <job1> (third here), with
    # its own sample rate and its own points before the echo (ACQ_RxFilterInfo of that entry)
    scan = _scan(public_data, tmp_path, "PV-360.1.1/7", "acqp", "method")
    _set(scan / "acqp", "ACQ_jobs", "( 3 )\n(4096, 1, 0, 1, 101, 3333.33333333333, 1, 1, <job0>) "
         "(272, 1, 0, 1, 36, 3333.33333333333, 1, 1, <Navigator>) "
         "(200, 1, 0, 2, 36, 20000, 2, 1, <job1>)")
    _set(scan / "acqp", "ACQ_RxFilterInfo", "( 3 )\n(76.08, 0, 8, 20.07, 31) (0, 15.08, 33, 20.07, "
         "31) (3, 15.08, 33, 20.07, 31)")
    rng = np.random.default_rng(0)
    values = rng.integers(-1000, 1000, size=(2, 4, 100, 2), dtype="<i4")  # scans, receivers
    values.tofile(scan / "rawdata.job1")
    [d] = miox.load(scan / "rawdata.job1")
    fids = (values[..., 0] + 1j * values[..., 1]).conj()[:, :, 3:]  # 3 points before the echo
    assert d.shape == (1, 1, 1, 97, 4, 2) and d.dim_tags[0] == "DIM_COIL"
    assert np.array_equal(d.data[0, 0, 0], np.transpose(fids, (2, 1, 0)))
    assert d.dwelltime == pytest.approx(1 / 20000)


def test_bruker_pv360_navigator_file(public_data):
    # rawdata.Navigator holds the job labelled <Navigator>: 272 values per scan for each of the 4
    # receivers, one scan, sampled at the job's rate; not the fid of the scan
    path = _sample(public_data, f"{BRUKER}/PV-360.1.1/7/rawdata.Navigator")
    [d] = miox.load(path)
    values = np.fromfile(path, "<i4").reshape(4, 136, 2)
    assert d.shape == (1, 1, 1, 136, 4) and d.dim_tags[0] == "DIM_COIL"
    assert np.array_equal(d.data[0, 0, 0], (values[..., 0] + 1j * values[..., 1]).conj().T)
    assert d.name == "Rawdata_Navigator_7"


#**************************************************************************************************#
#                                  ParaVision 360 complex 2dseq                                    #
#**************************************************************************************************#
def test_bruker_pv360_complex_2dseq_noted_as_unverified(public_data, tmp_path):
    scan = _scan(public_data, tmp_path, "PV-6.0.1/9", "method", "pdata")
    [before] = miox.load(scan / "pdata/2/2dseq")
    assert not any("unverified" in n for n in before.provenance.notes)
    _set(scan / "pdata/2/visu_pars", "VisuAcqSoftwareVersion", "( 65 )\n<PV-360.3.5>")
    [d] = miox.load(scan / "pdata/2/2dseq")
    assert np.array_equal(d.data, before.data)  # read as before
    assert any("ParaVision 360 complex 2dseq" in n and "unverified (no sample)" in n
               for n in d.provenance.notes)


#**************************************************************************************************#
#                                        gradient shapes                                           #
#**************************************************************************************************#
def test_bruker_gradient_shape_is_read(tmp_path):
    path = tmp_path / "gpnam1"
    path.write_text("##TITLE= SMSQ10.100\n##JCAMP-DX= 5.00 Bruker JCAMP library\n"
                    "##DATA TYPE= Shape Data\n##$SHAPE_EXMODE= Gradient\n##NPOINTS= 3\n"
                    "##XYDATA= (X++(Y..Y))\n0.0\n1.0\n-0.5\n##END=\n")
    [pulse] = BrukerShapeReader().read(Sniff(path, Format.BRUKER_SHAPE, Kind.SEQUENCE))
    assert np.array_equal(pulse.amplitude, [0.0, 1.0, -0.5])
    assert np.array_equal(pulse.phase, [0.0, 0.0, 0.0])
    assert pulse.amplitude_unit == "relative" and pulse.duration is None
    assert pulse.name == "SMSQ10.100"
    assert pulse.provenance.notes[0] == "gradient shape: one amplitude per sample, no phase " \
                                        "(stored as 0)"


def test_bruker_gradient_shape_samples(public_data):
    [ramp] = miox.load(_sample(public_data, f"{SHAPES}/gpnam1"))
    assert ramp.n_samples == 100 and ramp.amplitude.max() == 1.0
    assert ramp.amplitude[:4] == pytest.approx([0.0, 3.015369e-02, 1.169778e-01, 0.25])
    [echo_antiecho] = miox.load(_sample(public_data, f"{SHAPES}/EA"))
    assert np.array_equal(echo_antiecho.amplitude, [1.0, -1.0])
