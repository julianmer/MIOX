####################################################################################################
#                                          lcmodel_raw.py                                          #
####################################################################################################
#                                                                                                  #
# Authors: J. P. Merkofer (j.p.merkofer@tue.nl)                                                    #
#                                                                                                  #
# Created: 02/10/26                                                                                #
#                                                                                                  #
# Purpose: Reader for LCModel .RAW / .H2O files: Fortran namelists ($SEQPAR, $NMID, ...) followed  #
#          by the FID as real/imaginary pairs. LCModel keeps the frequency and dwell time in the   #
#          control file (or a MakeBasis .IN or .BASIS) when the .RAW does not; such a file next to #
#          the .RAW is read too. The vendor header keeps every namelist, any text before the first #
#          namelist, and the side file's namelists.                                                #
#                                                                                                  #
####################################################################################################


#*************#
#   imports   #
#*************#
from __future__ import annotations

import re
from pathlib import Path

import f90nml
import numpy as np

# own
from miox.data import MRSData
from miox.readers.base import Reader, ReaderError
from miox.sniffing import Format, Sniff


#**************************************************************************************************#
#                                         LcmodelRawReader                                         #
#**************************************************************************************************#
#                                                                                                  #
# Reads one .RAW file into one MRSData. Several FIDs in one file, as LCModel writes for MRSI, are  #
# split when the header (NumberOfPoints) or the control file (NUNFIL) states the number of points: #
# onto the control file's NDCOLS x NDROWS x NDSLIC grid when it holds them all, else along         #
# DIM_USER_0. The format stores no nucleus and no voxel, so 1H is assumed and the geometry is a    #
# 10 m voxel, both noted. LCModel's sign convention is NIfTI-MRS's, so the data stay as written    #
# unless the file says BRUKER=T.                                                                   #
#                                                                                                  #
#**************************************************************************************************#
class LcmodelRawReader(Reader):
    FORMATS = (Format.LCMODEL_RAW,)
    PACKAGES = Reader.PACKAGES + ("f90nml",)
    SOURCE = "LCModel namelist"
    NUCLEUS = "1H"
    FIELD = re.compile(r"\(\s*(\d*)\s*[EFGD](\d+)", re.I)  # FMTDAT repeat count and field width
    NUMBER = re.compile(r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[EeDd][-+]?\d+)?")
    DWELL = ("dwelltime", "deltat", "badelt")  # header keys stating the dwell time in s
    GRID = ("ndcols", "ndrows", "ndslic")  # MRSI grid of the control file, columns fastest
    SIDE_LIMIT = 50_000_000  # bytes; control, MakeBasis and basis files
    SIDE_HEAD = 65_536  # bytes searched for SIDE_MARKERS
    SIDE_MARKERS = ("$LCMODL", "&LCMODL", "$SEQPAR", "&SEQPAR", "$NMALL", "&NMALL")
    HZPPPM_GROUPS = ("LCMODL", "SEQPAR", "NMALL")  # namelists stating HZPPPM and DELTAT
    END = re.compile(r"[$&]END\b", re.I)
    # one namelist, up to $END, &END or a "/" ending a line; data lines skipped
    GROUP = re.compile(r"[$&](\w+)\b(.*?)(?:[$&]END\b|/\s*$)", re.S | re.I | re.M)
    FILRAW = re.compile(r"\bFILE?RAW\s*=\s*'([^']*)'", re.I)  # the .RAW files a side file names


    def __init__(self):
        self._side_cache: dict = {}
    def read(self, sniff: Sniff) -> list[MRSData]:
        notes = [f"nucleus not stored in LCModel .RAW files; {self.NUCLEUS} assumed"]
        text = sniff.path.read_text(errors="replace")
        ends = list(self.END.finditer(text))
        if not ends:
            raise ReaderError(f"no namelist ($NMID ... $END) in {sniff.path.name}")
        end = ends[-1].end()
        start = re.search(r"[$&]\w", text).start()  # the lines before are free text, any letters
        header = {
            "text": [line for line in text[: text.find("$")].splitlines() if line.strip()],
            "namelists": self._namelists(text[start:end]),
        }
        side = self._side_file(sniff.path, header["namelists"])
        if side is not None:
            header["side_file"] = side.name
            header["side_namelists"] = self._side_namelists(side)
            notes.append(f"frequency and dwell time looked up in {side.name}")
        frequency, frequency_field = self._find(header, "hzpppm")
        dwell, dwell_field = self._dwell(header)
        if frequency is None or dwell is None:
            missing = " and ".join(
                name for name, v in (("HZPPPM", frequency), ("dwell time", dwell)) if v is None
            )
            notes.append(
                f"no {missing} in the file or a control file ($LCMODL, $SEQPAR or $NMALL "
                "namelist) next to it"
            )
        nmid = header["namelists"].get("nmid", {})
        fid = self._fid(text[end:], nmid.get("fmtdat"), sniff.path.name)
        if nmid.get("bruker", False):  # Bruker sign convention: LCModel conjugates these
            fid = fid.conj()
        points = header["namelists"].get("seqpar", {}).get("numberofpoints")
        if points is None:
            points = self._find(header, "nunfil")[0]
        grid = [self._find(header, key)[0] for key in self.GRID]
        data = self._shape(fid, int(points) if points else None, grid, notes)
        values = {"ResonantNucleus": ([self.NUCLEUS], None)}
        if frequency is not None:
            values["SpectrometerFrequency"] = ([float(frequency)], frequency_field)
        if dwell is not None:
            values["DwellTime"] = (dwell, dwell_field)
        echo, echo_field = self._find(header, "echot")
        if echo is not None:
            values["EchoTime"] = (float(echo) * 1e-3, echo_field)
        dim_tags = ()
        if data.ndim == 5:
            dim_tags = (("DIM_USER_0", "FIDs in file order (MRSI grid in .CONTROL)", None),)
        d = self.dataset(
            sniff,
            data,
            dwell,
            values,
            header,
            sniff.path.stem,
            notes,
            self.SOURCE,
            dim_tags=dim_tags,
        )
        d.meta.set("ResonantNucleus", [self.NUCLEUS], f"assumed: {self.NUCLEUS}")
        d.meta.set("OriginalFile", [sniff.path.name], "file name")
        return [d]

    def _namelists(self, text: str) -> dict:
        return {group: dict(values) for group, values in f90nml.reads(text).todict().items()}

    def _side_file(self, path: Path, namelists: dict) -> Path | None:
        """The best-ranked sibling (see _rank) stating HZPPPM or DELTAT, of equal rank the one
        stating both, when the .RAW lacks the frequency or the dwell time."""
        raw = {"namelists": namelists}
        if self._find(raw, "hzpppm")[0] is not None and self._dwell(raw)[0] is not None:
            return None
        best = None
        for candidate in sorted(path.parent.iterdir()):
            if candidate == path or not candidate.is_file():
                continue
            if candidate.stat().st_size > self.SIDE_LIMIT:
                continue
            with candidate.open("rb") as file:
                head = file.read(self.SIDE_HEAD).decode(errors="replace").upper()
            if not any(marker in head for marker in self.SIDE_MARKERS):
                continue
            text = candidate.read_text(errors="replace")
            rank = self._rank(candidate, text, path)
            if rank is None or (best is not None and rank > best[0][0]):
                continue
            stated = {}
            for group in self.GROUP.finditer(text):
                if group[1].upper() not in self.HZPPPM_GROUPS:
                    continue
                try:
                    stated.update(self._namelists(f"${group[1]}{group[2]}$END"))
                except Exception:  # not a namelist after all
                    continue
            unstated = sum(self._find({"namelists": stated}, key)[0] is None
                           for key in ("hzpppm", "deltat"))
            if unstated < 2 and (best is None or (rank, unstated) < best[0]):
                best = ((rank, unstated), candidate)
                if best[0] == (0, 0):
                    break
        return best[1] if best else None

    def _rank(self, candidate: Path, text: str, path: Path) -> int | None:
        """How well a sibling fits as this .RAW's side file, 0 best, None for not at all: 0 the
        same stem, 1 it names the file in a FILRAW (control and MakeBasis files) or FILERAW
        (basis files, by stem) entry, 2 the stem with an addition (X.RAW with X.control,
        X_nohdr.RAW with X.RAW), 3 it names several other files of the folder (the basis set
        made of the folder's .RAW files, whose field and sampling are the set's). Another file
        naming other .RAW files only belongs to those."""
        ours, theirs = path.stem.lower(), candidate.stem.lower()
        if ours == theirs:
            return 0
        named = {Path(name.strip()).name.lower() for name in self.FILRAW.findall(text)}
        if named and path.name.lower() not in named and ours not in named:
            siblings = {sibling.name.lower() for sibling in path.parent.iterdir()}
            return 3 if len(named & siblings) > 1 else None
        if named:
            return 1
        short, long = sorted((ours, theirs), key=len)
        if long.startswith(short) and not long[len(short):len(short) + 1].isalnum():
            return 2
        return None

    def _side_namelists(self, path: Path) -> dict:
        """Every namelist of a side file, parsed once per file version (data lines skipped)."""
        key = (path, path.stat().st_mtime_ns)
        if key not in self._side_cache:
            text = path.read_text(errors="replace")
            groups = "\n".join(f"${g[1]}{g[2]}$END" for g in self.GROUP.finditer(text))
            self._side_cache[key] = self._namelists(groups)
        return self._side_cache[key]

    @staticmethod
    def _find(header: dict, key: str) -> tuple:
        """First value of ``key`` in the file's namelists, then the side file's."""
        for part in ("namelists", "side_namelists"):
            for group, values in header.get(part, {}).items():
                if key in values and values[key] not in (None, ""):
                    return values[key], f"{part}/{group}/{key}"
        return None, None

    def _dwell(self, header: dict) -> tuple:
        for key in self.DWELL:
            value, field = self._find(header, key)
            if value is not None:
                return abs(float(value)), field
        return None, None

    def _fid(self, text: str, fmtdat: str | None, name: str) -> np.ndarray:
        match = self.FIELD.search(fmtdat or "")
        values = []
        for line in text.splitlines():
            line = line.rstrip()
            if not line:
                continue
            if match:
                width = int(match[2])
                fields = [line[i : i + width] for i in range(0, len(line), width)]
            else:
                fields = self.NUMBER.findall(line)
            values.extend(float(f.strip().replace("D", "E").replace("d", "e")) for f in fields)
        if len(values) % 2:
            raise ReaderError(f"{name}: odd number of values ({len(values)}), not real/imaginary "
                              "pairs")
        values = np.asarray(values)
        return values[0::2] + 1j * values[1::2]

    def _shape(
        self, fid: np.ndarray, points: int | None, grid: list, notes: list[str]
    ) -> np.ndarray:
        """FIDs of ``points`` points on the NDCOLS x NDROWS x NDSLIC grid when it is stated and
        holds them all, else along the fifth dimension."""
        if not points or len(fid) <= points or len(fid) % points:
            return fid.reshape(1, 1, 1, -1)
        count = len(fid) // points
        cols, rows, slices = (int(n) if n else 1 for n in grid)
        notes.append(f"{count} FIDs of {points} points in one file")
        if any(grid) and cols * rows * slices == count:
            notes.append(f"laid out on the NDCOLS x NDROWS x NDSLIC grid {cols} x {rows} x "
                         f"{slices}")
            return fid.reshape(slices, rows, cols, points).transpose(2, 1, 0, 3)
        if any(grid):
            notes.append(f"NDCOLS x NDROWS x NDSLIC {cols} x {rows} x {slices} does not hold them")
        return fid.reshape(-1, points).T.reshape(1, 1, 1, points, -1)
