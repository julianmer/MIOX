####################################################################################################
#                                             vasf.py                                              #
####################################################################################################
#                                                                                                  #
# Authors: J. P. Merkofer (j.p.merkofer@tue.nl)                                                    #
#                                                                                                  #
# Created: 02/10/26                                                                                #
#                                                                                                  #
# Purpose: Reader for VASF spectroscopy pairs (.rsp text header, .rsd binary data), the format of  #
#          the Duke tools that preceded Vespa. The vendor header keeps every section and key of    #
#          the .rsp file.                                                                          #
#                                                                                                  #
####################################################################################################


#*************#
#   imports   #
#*************#
from __future__ import annotations

from pathlib import Path

import numpy as np

# own
from miox.data import MRSData
from miox.readers.base import Reader, ReaderError
from miox.sniffing import Format, Sniff


#**************************************************************************************************#
#                                            VasfReader                                            #
#**************************************************************************************************#
#                                                                                                  #
# Reads one .rsp/.rsd pair. Times in the header are in ms, the frequency in Hz, the patient's      #
# weight in kg. The voxel geometry stays in the vendor header (not converted to an affine). The    #
# .rsd must hold whole FIDs, as many as the measure_size grid states; other files are refused.     #
#                                                                                                  #
#**************************************************************************************************#
class VasfReader(Reader):
    FORMATS = (Format.VASF,)
    SOURCE = "VASF header"
    MEASUREMENT = "MEASUREMENT INFORMATION"
    PATIENT = "PATIENT INFORMATION"
    TEXTS = {  # standard key: section/key of the header, read as written
        "PatientName": "PATIENT INFORMATION/patient_name",
        "PatientID": "PATIENT INFORMATION/patient_id",
        "RxCoil": "MEASUREMENT INFORMATION/receiver_coil",
    }
    SEXES = ("M", "F", "O")
    TYPES = {"complex float": "f4", "complex double": "f8"}
    ORDER = {"xdr": ">", "ieee": "<"}  # data_format: byte order
    GRID = ("measure_size_column", "measure_size_line", "measure_size_partition")

    def read(self, sniff: Sniff) -> list[MRSData]:
        rsp, rsd = self._pair(sniff)
        header = self._header(rsp)
        info, m = header["FILE INFORMATION"], header[self.MEASUREMENT]
        data_format, data_type = info.get("data_format", ""), info.get("data_type", "")
        order = self.ORDER.get(data_format.strip().lower())
        kind = self.TYPES.get(data_type.strip().lower())
        if order is None:
            raise ReaderError(f"{rsp.name}: data_format {data_format!r} is not read "
                              f"({', '.join(self.ORDER)})")
        if kind is None:
            raise ReaderError(f"{rsp.name}: data_type {data_type!r} is not read "
                              f"({', '.join(self.TYPES)})")
        values = np.fromfile(rsd, dtype=order + kind)
        points = int(float(m["measure_size_spectral"]))
        if points < 1 or not values.size or values.size % (2 * points):
            raise ReaderError(f"{rsd.name}: truncated: {values.size} values do not make whole "
                              f"FIDs of {points} complex points (measure_size_spectral)")
        data = self._shape(values[0::2] + 1j * values[1::2], m, rsd)
        field = f"{self.MEASUREMENT}/"
        frequency = float(m["frequency"]) / 1e6
        keys = {
            "SpectrometerFrequency": ([frequency], field + "frequency"),
            "ResonantNucleus": ([m["nucleus"].strip()], field + "nucleus"),
        }
        for key, name, factor in (("EchoTime", "echo_time_1", 1e-3),
                                  ("RepetitionTime", "repetition_time_1", 1e-3),
                                  ("ExcitationFlipAngle", "flip_angle", 1.0)):
            if m.get(name):
                keys[key] = (float(m[name]) * factor, field + name)
        if m.get("averages"):
            keys["NumberOfAverages"] = (int(float(m["averages"])), field + "averages")
        if float(m.get("inversion_time_1", 0) or 0) > 0:
            inversion = float(m["inversion_time_1"]) * 1e-3
            keys["InversionTime"] = (inversion, field + "inversion_time_1")
        for key, path in self.TEXTS.items():
            section, name = path.split("/")
            if header.get(section, {}).get(name):
                keys[key] = (header[section][name], path)
        if m.get("receiver_gain"):
            keys["ReceiverGain"] = (float(m["receiver_gain"]), field + "receiver_gain")
        patient = header.get(self.PATIENT, {})
        if patient.get("patient_sex") in self.SEXES:
            keys["PatientSex"] = (patient["patient_sex"], f"{self.PATIENT}/patient_sex")
        if float(patient.get("patient_weight") or 0) > 0:
            weight = float(patient["patient_weight"])
            keys["PatientWeight"] = (weight, f"{self.PATIENT}/patient_weight")
        notes = ["voxel geometry kept in the vendor header, not converted"]
        dwelltime = 1 / float(m["sweep_width"])
        d = self.dataset(sniff, data, dwelltime, keys, header, rsp.stem, notes, self.SOURCE)
        d.meta.set("DwellTime", dwelltime, f"{self.SOURCE}: 1 / sweep_width", field + "sweep_width")
        return [d]

    def _pair(self, sniff: Sniff) -> tuple[Path, Path]:
        files = (sniff.path,) + sniff.companions
        rsp = next((f for f in files if f.suffix.lower() == ".rsp"), None)
        rsd = next((f for f in files if f.suffix.lower() == ".rsd"), None)
        if rsp is None or rsd is None:
            raise ReaderError(f"incomplete .rsp/.rsd pair: {sniff.path.name}")
        return rsp, rsd

    @staticmethod
    def _header(path: Path) -> dict[str, dict[str, str]]:
        """``[SECTION]`` lines and ``key=value ;comment`` lines, values as written."""
        header, section = {}, ""
        for line in path.read_text(errors="replace").splitlines():
            line = line.strip()
            if line.startswith("[") and line.endswith("]"):
                section = line[1:-1]
                header.setdefault(section, {})
            elif "=" in line:
                key, _, value = line.partition("=")
                header.setdefault(section, {})[key.strip()] = value.split(";")[0].strip()
        return header

    def _shape(self, fid: np.ndarray, m: dict[str, str], rsd: Path) -> np.ndarray:
        """The FIDs on the stated grid; a ReaderError where the file holds another number."""
        points = int(float(m["measure_size_spectral"]))
        grid = tuple(int(float(m.get(key, 1) or 1)) for key in self.GRID)
        if np.prod(grid) * points != fid.size:
            raise ReaderError(f"{rsd.name}: {fid.size // points} FIDs, the grid "
                              f"{' x '.join(map(str, grid))} ({', '.join(self.GRID)}) states "
                              f"{np.prod(grid)}")
        return fid.reshape(grid[::-1] + (points,)).transpose(2, 1, 0, 3)
