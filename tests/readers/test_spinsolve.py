####################################################################################################
#                                        test_spinsolve.py                                         #
####################################################################################################
#                                                                                                  #
# Authors: J. P. Merkofer (j.p.merkofer@tue.nl)                                                    #
#                                                                                                  #
# Created: 10/10/26                                                                                #
#                                                                                                  #
# Purpose: Spinsolve reader on synthetic Prospa files: an FID with its acqu.par, a spectrum        #
#          written with the shift rising, an experiment folder with both, and the sniffing.        #
#                                                                                                  #
####################################################################################################


#*************#
#   imports   #
#*************#
from __future__ import annotations

import struct
from pathlib import Path

import numpy as np
import pytest

# own
import miox

ACQU = """b1Freq = 43.5
bandwidth = 5
dwellTime = 200
lowestFrequency = -2282.5
nrPnts = 8
nrScans = 4
rxChannel = "1H"
Solvent = "D2O"
startTime = "2021-08-06T09:22:37.745"
Protocol = "1D PROTON"
"""


def prospa(path: Path, axis: np.ndarray, values: np.ndarray) -> Path:
    header = b"SORPATAD1V1V" + struct.pack("<5i", 504, values.size, 1, 1, 1)
    pairs = np.empty(2 * values.size, "<f4")
    pairs[0::2], pairs[1::2] = values.real, values.imag
    path.write_bytes(header + axis.astype("<f4").tobytes() + pairs.tobytes())
    return path


FID = (np.arange(8) - 1j * np.arange(8, 0, -1)).astype(np.complex64)


def test_fid_with_acquisition_parameters(tmp_path):
    (tmp_path / "acqu.par").write_text(ACQU)
    path = prospa(tmp_path / "data.1d", np.arange(8) * 2e-4, FID)
    sniff = miox.sniff(path)
    assert (sniff.format, sniff.kind) == (miox.Format.SPINSOLVE, miox.Kind.SPECTROSCOPY)
    [d] = miox.load(path)
    assert isinstance(d, miox.MRSData) and np.array_equal(d.data[0, 0, 0], FID)  # as stored
    assert d.dwelltime == pytest.approx(2e-4)
    assert d.spectrometer_frequency == pytest.approx(43.5)
    assert d.meta["ReferencePPM"] == pytest.approx((-2282.5 + 2500.0) / 43.5)
    assert d.meta["NumberOfAverages"] == 4 and d.meta["Solvent"] == "D2O"
    assert d.meta["AcquisitionDateTime"] == "2021-08-06T09:22:37.745"


def test_spectrum_is_reversed(tmp_path):
    (tmp_path / "acqu.par").write_text(ACQU)
    axis = np.linspace(-1.0, 6.0, 8)  # rising, as Spinsolve writes it
    [image] = miox.load(prospa(tmp_path / "spectrum.1d", axis, FID))
    assert isinstance(image, miox.MRImage) and image.dims[3] == "frequency"
    assert np.array_equal(image.data[0, 0, 0], FID[::-1])
    assert image.meta["ReferencePPM"] == pytest.approx(axis[::-1][4])
    assert image.meta["SpectralWidth"] == pytest.approx(1.0 * 43.5 * 8)


def test_experiment_folder(tmp_path):
    (tmp_path / "acqu.par").write_text(ACQU)
    prospa(tmp_path / "data.1d", np.arange(8) * 2e-4, FID)
    prospa(tmp_path / "spectrum.1d", np.linspace(-1.0, 6.0, 8), FID)
    assert miox.sniff(tmp_path).format == miox.Format.SPINSOLVE
    datasets = miox.load(tmp_path)
    assert [type(d).__name__ for d in datasets] == ["MRSData", "MRImage"]


def test_other_files_are_not_spinsolve(tmp_path):
    path = tmp_path / "plot.pt1"
    path.write_bytes(b"SORPD1LP" + bytes(64))
    assert miox.sniff(path).format != miox.Format.SPINSOLVE


def test_keys_of_spinsolve_and_spinsolve_expert(tmp_path):
    spinsolve = ACQU + """Sample = "EtOH"
repTime = 7000
totalAcquisitionTime = 28.8
pulseAngle = 90
decouple = "no"
Spectrometer = "SPA566"
InstrumentType = "43 PROTON"
Software = "1.18.1.3062"
"""
    expert = """b1Freq = 61.589
b1Freq1H        = 61.589
dwellTime = 200
duration = 2.75107
experiment = "Proton"
nrScans = 1
repTime = 1000
rxChannel = "1H"
softwareVersion = "1.40.9"
rxGain = 31
UserName = "bs-flowlab"
specID = "SPA1903"
specType = "C60Ultra"
"""
    for name, text in (("a", spinsolve), ("b", expert)):
        (tmp_path / name).mkdir()
        (tmp_path / name / "acqu.par").write_text(text)
        prospa(tmp_path / name / "data.1d", np.arange(8) * 2e-4, FID)
    [d] = miox.load(tmp_path / "a" / "data.1d")
    assert d.meta["SampleID"] == "EtOH" and d.meta["SequenceName"] == "1D PROTON"
    assert d.meta["RepetitionTime"] == 7.0 and d.meta["ScanDuration"] == 28.8
    assert d.meta["ExcitationFlipAngle"] == 90 and d.meta["Decoupling"] == "NO"
    assert d.meta["DeviceSerialNumber"] == "SPA566"
    assert d.meta["ManufacturersModelName"] == "43 PROTON"
    assert d.meta["SoftwareVersions"] == "1.18.1.3062"
    assert "H1ResonanceFrequency" not in d.meta
    assert not {"ReceiverGain", "OperatorsName"} & set(d.meta)
    [d] = miox.load(tmp_path / "b" / "data.1d")
    assert d.meta["RepetitionTime"] == 1.0 and d.meta["ScanDuration"] == 2.75107
    assert d.meta["H1ResonanceFrequency"] == 61.589 and d.meta["SequenceName"] == "Proton"
    assert d.meta["DeviceSerialNumber"] == "SPA1903"
    assert d.meta["ManufacturersModelName"] == "C60Ultra"
    assert d.meta["SoftwareVersions"] == "1.40.9"
    assert d.meta.fields["ScanDuration"] == "duration" and "Decoupling" not in d.meta
    assert d.meta["ReceiverGain"] == 31.0 and d.meta["OperatorsName"] == "bs-flowlab"
