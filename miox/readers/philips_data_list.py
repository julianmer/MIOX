####################################################################################################
#                                       philips_data_list.py                                       #
####################################################################################################
#                                                                                                  #
# Authors: J. P. Merkofer (j.p.merkofer@tue.nl)                                                    #
#                                                                                                  #
# Created: 02/10/26                                                                                #
#                                                                                                  #
# Purpose: Reader for Philips .data/.list raw spectroscopy, read by itself: the pair states no     #
#          frequency, dwell time or geometry, which stay unset. The vendor header holds every line #
#          of the .list file.                                                                      #
#                                                                                                  #
####################################################################################################


#*************#
#   imports   #
#*************#
from __future__ import annotations

import re
from collections import Counter
from pathlib import Path

import numpy as np

# own
from miox.data import MRSData, RawData
from miox.readers.base import Reader, ReaderError
from miox.readers.philips_list_raw import PhilipsListRaw
from miox.readers.philips_spar_sdat import PhilipsSparSdatReader
from miox.sniffing import Format, Sniff


#**************************************************************************************************#
#                                      PhilipsDataListReader                                       #
#**************************************************************************************************#
#                                                                                                  #
# Imaging scans (the readout spans the kx range of the .list) are read as raw k-space              #
# (PhilipsListRaw). Spectroscopy is read from the pair alone (no SPAR, SDAT or DICOM beside it is  #
# looked at): the data and their dimensions as acquired, with the scan name and software release   #
# the head of the .list states, and without frequency, dwell time, voxel (a 10 m box) and the      #
# other scan keys, which it does not state (noted). Every vector of the .list is a complex float32 #
# readout at its offset in the .data. Vectors of one type and mix (STD_0, STD_1, ..., NOI) form    #
# one dataset of (points, chan, aver, dyn, card, echo, loca, extr1, extr2), each counter holding   #
# the values it takes in order; counters with one value are dropped (more than three left is       #
# refused), the data conjugated as the SDAT. The scan's datasets (STD) come first, then the other  #
# vector types (the noise, NOI) in the order of the .list. Tags: chan DIM_COIL, aver and dyn       #
# DIM_DYN, echo DIM_INDIRECT_0, the others DIM_USER_n. HYPER (protocol name with hyper): STD_0     #
# splits as the SPAR/SDAT reader splits the act file, STD_1 holds the water references, echo time  #
# alternating 80 / 35 ms per index. Edited scans (MEGA: extr1 the transient, extr2 its edit        #
# condition) become transient pairs (extr1 // 2, DIM_DYN) by condition (DIM_EDIT, ON = extr2 1     #
# first, as the scan's DICOM flags its frames). Spectroscopic imaging (k-space ranges in the       #
# .list) is refused.                                                                               #
#                                                                                                  #
#**************************************************************************************************#
class PhilipsDataListReader(Reader):
    FORMATS = (Format.PHILIPS_DATA_LIST,)
    INFO = re.compile(r"^\.\s+(\d+)\s+(\d+)\s+(\d+)\s+(\S.*?)\s*:\s*(.*)$")  # general info
    HEADER = re.compile(r"^#\s+([^:=]+?)\s*:\s*(.*)$")  # comment header line
    COUNTERS = ("chan", "aver", "dyn", "card", "echo", "loca", "extr1", "extr2")
    OTHER_COLUMNS = ("ky", "kz", "na", "sign", "rf", "grad", "enc", "rtop", "rr")  # no counters
    TAGS = {"chan": "DIM_COIL", "aver": "DIM_DYN", "dyn": "DIM_DYN", "echo": "DIM_INDIRECT_0"}
    SOURCE = "data/list"
    UNSTATED = ("the data/list states neither frequency, dwell time, voxel nor scan parameters: "
                "the data as acquired (pass the missing keys in given)")
    WATER_REFERENCES = "HYPER water references, echo time alternating 80 / 35 ms"

    def __init__(self):
        self.spar = PhilipsSparSdatReader()

    def read(self, sniff: Sniff) -> list[MRSData | RawData]:
        data, list_file = self._pair(sniff)
        parsed = self._list(list_file)
        rows = PhilipsListRaw.vectors(parsed["list_vectors"])
        if PhilipsListRaw.imaging(parsed["list_info"], rows):
            raw = PhilipsListRaw(data, list_file, parsed["list_info"], self.provenance(sniff))
            return raw.datasets(rows)
        info = parsed["list_info"]
        if any(len(set(r.split())) > 1 for k in ("kx_range", "ky_range", "kz_range")
               for r in info.get(k, {}).values()):
            raise ReaderError(f"{data.name}: spectroscopic imaging k-space (kx, ky, kz), which is "
                              "not reconstructed here: read the scan's SPAR/SDAT or DICOM")
        notes = [self.UNSTATED]
        values, vendor = self._alone(parsed["list_header"]), dict(parsed)
        values["OriginalFile"] = ([data.name, list_file.name], None)
        hyper = "hyper" in str(values.get("ProtocolName", ("",))[0]).lower()
        size = data.stat().st_size
        end = max((row["offset"] + row["size"] for row in rows), default=0)
        if end > size:
            raise ReaderError(f"{data.name} holds {size} bytes, the .list addresses {end}")
        blob = np.fromfile(data, dtype="<c8")
        datasets = []
        for name, array, counters in self._arrays(blob, rows):
            for suffix, part, part_values, tags, part_notes in self._parts(
                    name, array, counters, values, hyper):
                part_notes = notes + part_notes
                part, tags = self._edit_pairs(part, tags, counters.get("extr1"), part_notes)
                part, tags = self.without_zero_indices(part, tags, part_notes)
                datasets.append(self.dataset(sniff, part, None, part_values, vendor,
                                             f"{data.stem}_{suffix}", part_notes, self.SOURCE,
                                             dim_tags=tags))
        return datasets

    # --- data ------------------------------------------------------------------------------------

    def _arrays(self, blob: np.ndarray, rows: list[dict]) -> list[tuple[str, np.ndarray, dict]]:
        """One array per vector type and mix, (1, 1, 1, points, counters...) conjugated, with the
        counters kept and the values each takes; the scan's (STD) first, then the other types in
        file order. Vectors that share every counter are told apart by the first other column
        that does, else refused."""
        groups: dict[str, dict[int, list[dict]]] = {}
        for row in rows:
            groups.setdefault(row["typ"], {}).setdefault(row["mix"], []).append(row)
        arrays = []
        for typ in sorted(groups, key=lambda typ: typ != "STD"):
            mixes = groups[typ]
            for mix in sorted(mixes):
                vectors = mixes[mix]
                name = typ if typ == "NOI" else f"{typ}_{mix}"
                counters = self._counters(name, vectors)
                taken = [sorted({row[c] for row in vectors}) for c in counters]
                position = [{value: n for n, value in enumerate(v)} for v in taken]
                array = np.zeros((max(row["size"] for row in vectors) // 8,)
                                 + tuple(len(v) for v in taken), np.complex64)
                for row in vectors:
                    start, size = row["offset"] // 8, row["size"] // 8
                    index = tuple(p[row[c]] for p, c in zip(position, counters, strict=True))
                    array[(slice(0, size),) + index] = blob[start:start + size]
                kept = {c: v for c, v in zip(counters, taken, strict=True) if len(v) > 1}
                if len(kept) > 3:
                    raise ReaderError(f"{typ}_{mix}: more than three counters vary ({list(kept)}); "
                                      "NIfTI-MRS has three dimensions for them")
                shape = (1, 1, 1, array.shape[0]) + tuple(len(v) for v in taken if len(v) > 1)
                arrays.append((name, array.reshape(shape).conj(), kept))
        return arrays

    def _counters(self, name: str, vectors: list[dict]) -> tuple[str, ...]:
        """COUNTERS, with the first other column that tells apart vectors sharing them all."""
        keys = Counter(tuple(row[c] for c in self.COUNTERS) for row in vectors)
        shared = next((key for key, n in keys.items() if n > 1), None)
        if shared is None:
            return self.COUNTERS
        for column in self.OTHER_COLUMNS:
            counters = self.COUNTERS + (column,)
            if len({tuple(row[c] for c in counters) for row in vectors}) == len(vectors):
                return counters
        values = ", ".join(f"{c} {v}" for c, v in zip(self.COUNTERS, shared, strict=True))
        raise ReaderError(f"{name}: {keys[shared]} vectors share every counter ({values}) and no "
                          "other column tells them apart")

    def _parts(self, name: str, array: np.ndarray, counters: dict, values: dict,
               hyper: bool) -> list[tuple[str, np.ndarray, dict, tuple, list]]:
        """The datasets of one array: (name suffix, data, values, dimension tags, notes)."""
        lead = ("DIM_COIL",) if "chan" in counters else ()  # a single coil is no dimension
        if hyper and name == "STD_0":
            blocks, notes = self.spar.hyper_blocks(array, values, lead)
            return [(suffix.removeprefix("_"), data, block_values, tags, notes)
                    for suffix, data, block_values, tags in blocks]
        if hyper and name == "STD_1":
            n = array.shape[-1]
            times = [(self.spar.HYPER_EDITED_TE, self.spar.HYPER_SHORT_TE)[i % 2] for i in range(n)]
            tags = lead + (("DIM_USER_0", self.WATER_REFERENCES, {"EchoTime": times}),)
            references = dict({k: v for k, v in values.items() if k != "EchoTime"},
                              WaterSuppressed=(False, None))
            return [("hyper_water_ref", array, references, tags, [])]
        tags, users = [], 0
        for counter in counters:
            tag = self.TAGS.get(counter)
            if tag is None:
                tag, users = f"DIM_USER_{users}", users + 1
            tags.append((tag, f"data/list dim {counter}", None))
        return [(name, array, values, tuple(tags), [])]

    @staticmethod
    def _edit_pairs(data: np.ndarray, tags: tuple, extr1: list[int] | None,
                    notes: list[str]) -> tuple[np.ndarray, tuple]:
        """Edited scans (MEGA) hold every transient on its own extr1 index, in the extr2 slot of
        its edit condition, the other slot empty. Here transient pairs (extr1 // 2, ``extr1`` the
        values along that axis) are DIM_DYN and extr2 DIM_EDIT, ON (extr2 1) first; a pair with a
        transient (or a coil of one) missing from the export is left out, with a note. Coils
        without any data do not count."""
        infos = [tag[1] if isinstance(tag, tuple) else None for tag in tags]
        if (data.ndim != 7 or data.shape[6] != 2
                or infos[1:] != ["data/list dim extr1", "data/list dim extr2"]):
            return data, tags
        per_coil = np.abs(data).sum(axis=(0, 1, 2, 3)) > 0  # (coils, extr1, extr2)
        per_coil = per_coil[per_coil.any(axis=(1, 2))]
        filled = per_coil.any(axis=0)
        complete = per_coil.all(axis=0) & filled
        if (filled.sum(axis=1) > 1).any():
            return data, tags
        position = {value: i for i, value in enumerate(extr1)}
        pairs, missing = [], []
        for j in sorted({value // 2 for value in extr1}):
            members = [position[v] for v in (2 * j, 2 * j + 1) if v in position]
            slots = [next((i for i in members if complete[i, e]), None) for e in (1, 0)]
            if None in slots:
                missing += [extr1[i] for i in members if filled[i].any()]
                continue
            pairs.append([data[..., i, e] for i, e in zip(slots, (1, 0), strict=True)])
        if not pairs:
            return data, tags
        if missing:
            notes.append(f"transients {', '.join(map(str, missing))} (extr1) left out: their pair "
                         "is incomplete in the export (a transient or a coil of one missing)")
        data = np.stack([np.stack(p, axis=-1) for p in pairs], axis=-2)  # (..., pairs, 2)
        return data, ("DIM_COIL", ("DIM_DYN", "transient pairs (extr1 // 2)", None),
                      ("DIM_EDIT", "edit condition (extr2)", {"EditCondition": ["ON", "OFF"]}))

    def _pair(self, sniff: Sniff) -> tuple[Path, Path]:
        files = (sniff.path,) + sniff.companions
        data = next((f for f in files if f.suffix.lower() == ".data"), None)
        list_file = next((f for f in files if f.suffix.lower() == ".list"), None)
        if data is None or list_file is None:
            raise ReaderError(f"incomplete .data/.list pair: {sniff.path.name}")
        return data, list_file

    @staticmethod
    def _alone(header: dict) -> dict:
        """The keys of a data/list read by itself: what the head of the .list states."""
        values = {
            "Manufacturer": ("Philips", None),
            **Reader.conversion(),
            "kSpace": ([False, False, False], None),
        }
        for key, name in (("ProtocolName", "Scan name"),
                          ("SoftwareVersions", "Gyroscan SW release")):
            if header.get(name):
                values[key] = (header[name], f"list_header/{name}")
        return values

    def _list(self, path: Path) -> dict:
        """The .list header and general information, and its vector table as raw lines."""
        header, info, vectors = {}, {}, []
        for line in path.read_text(errors="replace").splitlines():
            if match := self.INFO.match(line):
                mix, echo, other, name, value = match.groups()
                info.setdefault(name, {})[f"{mix} {echo} {other}"] = value.strip()
            elif line.startswith("#"):
                if match := self.HEADER.match(line):
                    header[match[1]] = match[2]
            elif line.strip():
                vectors.append(line)
        return {"list_header": header, "list_info": info, "list_vectors": vectors}
