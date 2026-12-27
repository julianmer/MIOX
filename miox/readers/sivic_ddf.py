####################################################################################################
#                                           sivic_ddf.py                                           #
####################################################################################################
#                                                                                                  #
# Authors: J. P. Merkofer (j.p.merkofer@tue.nl)                                                    #
#                                                                                                  #
# Created: 02/10/26                                                                                #
#                                                                                                  #
# Purpose: Reader for UCSF / SIVIC spectroscopy (.ddf text header, .cmplx big-endian float32       #
#          complex data), often MRSI. The vendor header keeps every header line by section.        #
#                                                                                                  #
####################################################################################################


#*************#
#   imports   #
#*************#
from __future__ import annotations

import re
from pathlib import Path

import numpy as np

# own
from miox.data import MRSData
from miox.readers.base import Reader, ReaderError
from miox.sniffing import Format, Sniff


#**************************************************************************************************#
#                                          SivicDdfReader                                          #
#**************************************************************************************************#
#                                                                                                  #
# Data are stored point fastest, then x, y, z (and frames). Spectra (first dimension of type       #
# frequency) are turned into FIDs: SIVIC orders points from the highest frequency down, which is   #
# the order of fftshift(fft(fid)) in the NIfTI-MRS convention: fid = ifft(ifftshift(spectrum)).    #
# The geometry is LPS (toplc is the centre of the first voxel) and becomes a RAS affine. "ppm      #
# reference" is ReferencePPM: SIVIC reads and writes it as the DICOM Chemical Shift Reference. The #
# dimensions are the first "number of dimensions" dimension lines (a header can follow the first); #
# the dwell time is "dwelltime(ms)", else 1 / "sweepwidth(Hz)"; only complex data (2 components)   #
# are read. The patient, study, series, coil, sequence and localization lines are read as written, #
# the stated field strength replaces the one derived from the frequency, and "patient entry" with  #
# "patient position" gives the DICOM position code (head or feet first, supine or prone).          #
#                                                                                                  #
#**************************************************************************************************#
class SivicDdfReader(Reader):
    FORMATS = (Format.SIVIC_DDF,)
    SOURCE = "UCSF DDF header"
    DIMENSION = re.compile(
        r"dimension (\d+): type: (\w+) npoints: (\d+)(?: pixel spacing\(mm\): ([-\d.eE+]+))?"
    )
    LPS_TO_RAS = np.diag([-1.0, -1.0, 1.0, 1.0])
    TEXTS = {  # standard key: section/line of the header, read as written
        "PatientID": "DATA DESCRIPTOR FILE/patient id",
        "PatientName": "DATA DESCRIPTOR FILE/patient name",
        "StudyID": "DATA DESCRIPTOR FILE/study id",
        "AccessionNumber": "DATA DESCRIPTOR FILE/accession number",
        "SeriesDescription": "DATA DESCRIPTOR FILE/series description",
        "RxCoil": "MR Parameters/coil name",
        "SequenceName": "MR Parameters/pulse sequence name",
        "VolumeLocalizationTechnique": "Spectroscopy Parameters/localization type",
    }
    SEXES = ("M", "F", "O")
    ENTRIES = {"head first": "HF", "feet first": "FF"}  # patient entry
    POSITIONS = {"supine": "S", "prone": "P"}  # patient position

    def read(self, sniff: Sniff) -> list[MRSData]:
        ddf, cmplx = self._pair(sniff)
        header, dims = self._header(ddf)
        components = header.get("DATA DESCRIPTOR FILE", {}).get("number of components", "2")
        if components != "2":
            raise ReaderError(f"{ddf.name}: {components} components per value; complex data (2) "
                              "are read")
        values = np.fromfile(cmplx, dtype=">f4")
        points = dims[0][1]
        grid = [n for _, n, _ in dims[1:4]] + [1] * (3 - len(dims[1:4]))
        frames = values.size // 2 // (points * int(np.prod(grid)))
        data = (values[0::2] + 1j * values[1::2]).reshape(frames, *grid[::-1], points)
        data = np.moveaxis(data, 0, -1).transpose(2, 1, 0, 3, 4)  # x, y, z, points, frames
        notes = []
        if dims[0][0] == "frequency":
            data = np.fft.ifft(np.fft.ifftshift(data, axes=3), axis=3)
            notes.append("stored as spectra; converted to FIDs")
        else:
            notes.append("stored as FIDs; their sign convention is not verified")
        if frames == 1:
            data = data[..., 0]
        mr, spec = header.get("MR Parameters", {}), header.get("Spectroscopy Parameters", {})
        keys = {
            "SpectrometerFrequency": (
                [float(mr["transmitter frequency(MHz)"])],
                "MR Parameters/transmitter frequency(MHz)",
            ),
        }
        if mr.get("isotope"):
            keys["ResonantNucleus"] = ([mr["isotope"]], "MR Parameters/isotope")
        for key, name, factor in (
            ("EchoTime", "echo time(ms)", 1e-3),
            ("RepetitionTime", "repetition time(ms)", 1e-3),
            ("InversionTime", "inversion time(ms)", 1e-3),
            ("ExcitationFlipAngle", "flip angle", 1.0),
        ):
            if mr.get(name):
                keys[key] = (float(mr[name]) * factor, f"MR Parameters/{name}")
        if float(mr.get("field strength(T)") or 0) > 0:
            name = "field strength(T)"
            keys["FieldStrength"] = (float(mr[name]), f"MR Parameters/{name}")
        if mr.get("slice gap(mm)"):
            name = "slice gap(mm)"
            keys["SliceGap"] = (float(mr[name]) + 0.0, f"MR Parameters/{name}")  # -0 as 0
        top = "DATA DESCRIPTOR FILE"
        main = header.get(top, {})
        for key, field in self.TEXTS.items():
            section, name = field.split("/")
            if header.get(section, {}).get(name):
                keys[key] = (header[section][name], field)
        if main.get("series number", "").isdigit():
            keys["SeriesNumber"] = (int(main["series number"]), f"{top}/series number")
        if main.get("sex") in self.SEXES:
            keys["PatientSex"] = (main["sex"], f"{top}/sex")
        position = (self.ENTRIES.get(main.get("patient entry"), "")
                    + self.POSITIONS.get(main.get("patient position"), ""))
        if len(position) == 3:
            keys["PatientPosition"] = (position, f"{top}/patient entry, patient position")
        if spec.get("ppm reference"):
            reference = "Spectroscopy Parameters/ppm reference"
            keys["ReferencePPM"] = (float(spec["ppm reference"]), reference)
        field = "Spectroscopy Parameters/dwelltime(ms)"
        if spec.get("dwelltime(ms)"):
            dwelltime, how = float(spec["dwelltime(ms)"]) * 1e-3, field
        elif spec.get("sweepwidth(Hz)"):
            field = "Spectroscopy Parameters/sweepwidth(Hz)"
            dwelltime, how = 1 / float(spec["sweepwidth(Hz)"]), f"1 / {field}"
        else:
            raise ReaderError(f"{ddf.name}: neither dwelltime(ms) nor sweepwidth(Hz) is stated")
        tags = ("DIM_DYN",) if frames > 1 else ()
        d = self.dataset(
            sniff,
            data,
            dwelltime,
            keys,
            header,
            ddf.stem,
            notes,
            self.SOURCE,
            affine=self.affine(header, dims),
            dim_tags=tags,
        )
        d.meta.set("DwellTime", dwelltime, f"{self.SOURCE}: {how}", field)
        return [d]

    def affine(self, header: dict, dims: list[tuple]) -> np.ndarray:
        """RAS affine from the LPS position of the first voxel, spacing and direction cosines."""
        main = header["DATA DESCRIPTOR FILE"]
        toplc = [float(v) for v in main["toplc(lps, mm)"].split()]
        cosines = [[float(v) for v in main[f"dcos{i}"].split()] for i in range(3)]
        spacing = [s for _, _, s in dims[1:4]] + [1.0] * (3 - len(dims[1:4]))
        lps = np.eye(4)
        for axis in range(3):
            lps[:3, axis] = np.asarray(cosines[axis]) * spacing[axis]
        lps[:3, 3] = toplc
        return self.LPS_TO_RAS @ lps

    def _pair(self, sniff: Sniff) -> tuple[Path, Path]:
        files = (sniff.path,) + sniff.companions
        ddf = next((f for f in files if f.suffix.lower() == ".ddf"), None)
        cmplx = next((f for f in files if f.suffix.lower() == ".cmplx"), None)
        if ddf is None or cmplx is None:
            raise ReaderError(f"incomplete .ddf/.cmplx pair: {sniff.path.name}")
        return ddf, cmplx

    def _header(self, path: Path) -> tuple[dict, list[tuple]]:
        """Header lines by section (sections are separated by lines of '='), and the dimensions."""
        lines = path.read_text(errors="replace").splitlines()
        header, section, dims = {}, lines[0].strip(), []
        expect_title, count = False, None
        for line in lines[1:]:
            if line.startswith("==="):
                expect_title = True
                continue
            if expect_title and line.strip() and ":" not in line:
                section, expect_title = line.strip(), False
                continue
            expect_title = False
            match = self.DIMENSION.match(line.strip())
            if match and (count is None or len(dims) < count):  # not those of an appended header
                _, kind, n, spacing = match.groups()
                dims.append((kind, int(n), float(spacing) if spacing else 1.0))
            key, colon, value = line.partition(":")
            if colon:
                header.setdefault(section, {})[key.strip()] = value.strip()
            if key.strip() == "number of dimensions" and count is None:
                count = int(value)
        if not dims:
            raise ReaderError(f"{path.name}: no dimension lines")
        return header, dims
