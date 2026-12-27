####################################################################################################
#                                            topspin.py                                            #
####################################################################################################
#                                                                                                  #
# Authors: J. P. Merkofer (j.p.merkofer@tue.nl)                                                    #
#                                                                                                  #
# Created: 09/10/26                                                                                #
#                                                                                                  #
# Purpose: Reader for Bruker TopSpin (and XWIN-NMR) experiments through nmrglue: the acquired FIDs #
#          (fid, ser) with their acquNs parameters, and the processed spectra of pdata/<n> (1r/1i, #
#          2rr, ...) with their procNs parameters.                                                 #
#                                                                                                  #
####################################################################################################


#*************#
#   imports   #
#*************#
from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import nmrglue as ng
import numpy as np

# own
from miox.data import MRImage, MRSData, Protocol
from miox.meta import Meta
from miox.readers.base import Reader, ReaderError
from miox.sniffing import Format, Sniff, Sniffer


#**************************************************************************************************#
#                                          TopSpinReader                                           #
#**************************************************************************************************#
#                                                                                                  #
# An experiment folder gives its FID (fid, or ser for nD) and every processed spectrum under       #
# pdata, or its parameters as a Protocol when it holds neither; a pdata/<n> folder gives its       #
# spectrum alone; a folder of experiments gives all of theirs. nmrglue lays out the FIDs with the  #
# direct dimension last and as Bruker stores them; here the direct dimension comes first, each     #
# further dimension (acqu2s, acqu3s, ...) on dims 5 to 7 as DIM_INDIRECT_0 to 2, rows as acquired. #
# FIDs are conjugated into the NIfTI-MRS convention: their spectra then lie on the chemical shift  #
# axis of TopSpin's own processing. Each FID row is cut to TD / 2 complex points (Bruker pads rows #
# to 1024-byte blocks) and an indirect dimension to its TD (an acquisition stopped early keeps the #
# rows it allocated). The first GroupDelay points of a digitally filtered FID hold the filter's    #
# delay; the FIDs are stored as acquired, integers unscaled (acqus NC). Processed spectra are      #
# scaled by 2^NC_proc as TopSpin shows them and keep TopSpin's order: the chemical shift falls     #
# with the index (frequency rises), the centre point (index SI / 2) lies at ReferencePPM. qf and   #
# qseq FIDs (AQ_mod 0, 2) hold TD real samples 1 / (2 SW_h) apart. A ser holding fewer rows than   #
# acqu2s TD (an acquisition stopped early) gives the whole rows it holds. The acquisition started  #
# at the local time its audit trail (audita.txt) states after "started at"; a time stated with the #
# offset +0000 gives none (TopSpin 4.5 writes UTC there, whatever the zone). The stamp in the      #
# comment lines of acqus is the time the file was last written, in the zone of the computer that   #
# wrote it.                                                                                        #
#                                                                                                  #
#**************************************************************************************************#
class TopSpinReader(Reader):
    FORMATS = (Format.TOPSPIN, Format.TOPSPIN_PROCESSED)
    PACKAGES = Reader.PACKAGES + ("nmrglue",)
    ACQUS = ("acqus", "acqu2s", "acqu3s", "acqu4s")  # direct dimension first
    PROCS = ("procs", "proc2s", "proc3s", "proc4s")
    INDIRECT = ("DIM_INDIRECT_0", "DIM_INDIRECT_1", "DIM_INDIRECT_2")
    COMPONENTS = {  # real part first, then the other quadrature components
        1: ("1r", "1i"),
        2: ("2rr", "2ri", "2ir", "2ii"),
        3: ("3rrr", "3rri", "3rir", "3rii", "3irr", "3iri", "3iir", "3iii"),
    }
    QUADRATURE = {0: "qf", 1: "qsim", 2: "qseq", 3: "DQD"}  # acqus AQ_mod
    VERSION = re.compile(r"##TITLE=\s*Parameter file,\s*(.+)")
    ORIGIN = re.compile(r"##ORIGIN=\s*(?:UXNMR,\s*)?(.+)")
    OWNER = re.compile(r"##OWNER=\s*(.*\S)")
    STARTED = re.compile(r"started at (\d{4}-\d\d-\d\d) (\d\d:\d\d:\d\d)(\.\d+)? ([+-]\d{4})")
    WHO = re.compile(r"\(\s*\d+,<[^>]*>,<([^>]*)>(?:,<[^>]*>){3},\s*<created by")
    TEXT_FILES = ("pulseprogram", "audita.txt")  # kept in the vendor header, as lines

    def read(self, sniff: Sniff) -> list[MRSData | MRImage | Protocol]:
        folder = sniff.path if sniff.path.is_dir() else sniff.path.parent
        if sniff.format == Format.TOPSPIN_PROCESSED:
            return [self._processed(sniff, folder)]
        if not (folder / "acqus").is_file():  # a folder of experiments
            sniffer = Sniffer()
            return [d for e in sniff.companions for d in self.read(sniffer.sniff(e))]
        datasets = []
        if (folder / "fid").is_file() or (folder / "ser").is_file():
            datasets.append(self._fid(sniff, folder))
        pdata = folder / "pdata"
        processed = sorted(
            (p for p in pdata.iterdir() if p.is_dir() and self._components(p)),
            key=lambda p: (not p.name.isdigit(), int(p.name) if p.name.isdigit() else 0, p.name),
        ) if pdata.is_dir() else []
        datasets += [self._processed(sniff, p) for p in processed]
        return datasets or [self._parameters(sniff, folder)]

    def _parameters(self, sniff: Sniff, folder: Path) -> Protocol:
        """An experiment without data: its acquisition parameters."""
        dic = ng.bruker.read_acqus_file(str(folder))
        acqus = [dic[name] for name in self.ACQUS if name in dic]
        meta = Meta(self._vendor(folder, dic, self.ACQUS))
        for key, (value, field) in self._acquisition(meta.vendor, acqus, len(acqus)).items():
            meta.set(key, value, f"TopSpin acquisition parameters: {field}", field)
        notes = ("parameters only: no fid, ser or processed spectrum",)
        name = f"{folder.parent.name}_{folder.name}"
        return Protocol(name, (), meta, self.provenance(sniff, notes))

    # --- FIDs ------------------------------------------------------------------------------------

    def _fid(self, sniff: Sniff, folder: Path) -> MRSData:
        notes, said = [], []
        shape, note = self._stored_rows(folder)
        with self.captured(said):
            dic, data = ng.bruker.read(str(folder), read_procs=False, **shape)
        if shape and np.ndim(data) == 1:  # a part row after the whole ones: nmrglue gives up
            data = np.asarray(data)[:int(np.prod(shape["shape"]))].reshape(shape["shape"])
            said = [s for s in said if "cannot be shaped" not in s]
            note += ", the part row after them left out"
        notes += said + ([note] if note else [])
        acqus = [dic[name] for name in self.ACQUS if name in dic]
        direct = acqus[0]
        mode = int(direct.get("AQ_mod", 3))
        if mode in (0, 2):
            notes.append(f"{self.QUADRATURE[mode]} acquisition: real samples, stored as the real "
                         "part; the spectrum needs a real (Redfield) transform")
        data = np.asarray(data, dtype=np.complex128)
        points = int(direct["TD"]) // (2 if mode in (1, 3) else 1)
        if data.shape[-1] > points:
            data = data[..., :points]
        data = np.conj(data).T  # direct dimension first, then acqu2s, acqu3s, ...
        for axis, parameters in enumerate(acqus[1:], start=1):
            rows = int(parameters.get("TD", 0))
            if axis < data.ndim and 0 < rows < data.shape[axis]:
                notes.append(f"{self.ACQUS[axis]} TD {rows}: {data.shape[axis]} stored rows cut "
                             "to the acquired ones")
                data = data.take(range(rows), axis=axis)
        if data.ndim > len(acqus):
            notes.append(f"{data.ndim} dimensions, parameters of {len(acqus)}: the shape of the "
                         "others comes from the pulse program loops")
        data = data.reshape((1, 1, 1) + data.shape)
        if data.ndim > 7:
            raise ReaderError(f"{folder}: {data.ndim - 3} dimensions, NIfTI-MRS holds at most 4")
        vendor = self._vendor(folder, dic, self.ACQUS)
        values = self._acquisition(vendor, acqus, data.ndim - 3)
        values.update(self._reference(folder, direct))
        values.update(self._indirect(folder, acqus[1:data.ndim - 3]))
        delay = self._group_delay(direct)
        if delay:
            values["GroupDelay"] = delay
        real = mode in (0, 2)  # qf, qseq: TD real samples at twice the rate
        dwelltime = 1.0 / (float(direct["SW_h"]) * (2 if real else 1))
        tags = tuple(
            (self.INDIRECT[i], self._dimension_info(acqus, i + 1), None)
            for i in range(data.ndim - 4)
        )
        name = f"{folder.parent.name}_{folder.name}"
        source = "TopSpin acquisition parameters"
        d = self.dataset(sniff, data, dwelltime, values, vendor, name, notes, source,
                         dim_tags=tags)
        d.meta.set("DwellTime", dwelltime, "acqus: 1 / (2 SW_h)" if real else "acqus: 1 / SW_h",
                   "acqus/SW_h")
        return d

    def _stored_rows(self, folder: Path) -> tuple[dict[str, Any], str | None]:
        """The shape of a ser file holding fewer rows than acqu2s TD (an acquisition stopped
        early), which nmrglue cannot guess: the whole rows in the file, each padded to 1024 bytes
        as Bruker stores them; nothing to pass for any other file."""
        if (folder / "fid").is_file() or not (folder / "acqu2s").is_file():
            return {}, None
        dic = ng.bruker.read_acqus_file(str(folder))
        direct, rows = dic["acqus"], int(dic["acqu2s"].get("TD", 0))
        size = 8 if int(direct.get("DTYPA", 0)) == 2 else 4  # float64 or int32
        row = -(-int(direct.get("TD", 1024)) * size // 1024) * 1024 // size
        stored = (folder / "ser").stat().st_size // (row * size)
        if not 0 < stored < rows:
            return {}, None
        complex_ = int(direct.get("AQ_mod", 0)) in (1, 3)
        return ({"shape": (stored, row // 2 if complex_ else row), "cplex": complex_},
                f"{stored} of acqu2s TD {rows} rows stored")

    def _acquisition(self, vendor: dict, acqus: list[dict], ndim: int) -> dict[str, tuple]:
        """Standard keys from the acquisition parameters; frequencies and nuclei per dimension
        that has its acquNs file."""
        stated = acqus[:ndim]
        values = {
            "SpectrometerFrequency": ([float(a["SFO1"]) for a in stated], "acqus/SFO1"),
            "ResonantNucleus": ([str(a["NUC1"]) for a in stated], "acqus/NUC1"),
        }
        values.update(self._scan(vendor, acqus[0]))
        return values

    def _scan(self, vendor: dict, direct: dict) -> dict[str, tuple]:
        """The keys of the acquisition a FID and the spectra processed from it share, from acqus
        and the audit trail."""
        values = {}
        for key, field in (("SequenceName", "PULPROG"), ("Solvent", "SOLVENT")):
            if text := str(direct.get(field, "")).strip():
                values[key] = (text, f"acqus/{field}")
        if probe := str(direct.get("PROBHD", "")).strip():
            values["TxCoil"] = (probe, "acqus/PROBHD")
            values["RxCoil"] = (probe, "acqus/PROBHD")
        if "NS" in direct:
            values["NumberOfAverages"] = (int(direct["NS"]), "acqus/NS")
        if "RG" in direct:
            values["ReceiverGain"] = (float(direct["RG"]), "acqus/RG")
        if "LGAIN" in direct:
            values["LockLoopGain"] = (float(direct["LGAIN"]), "acqus/LGAIN")
        if float(direct.get("TE", 0)) > 0:
            values["SampleTemperature"] = (float(direct["TE"]), "acqus/TE")
        if started := self.started("\n".join(vendor.get("audita.txt", []))):
            values["AcquisitionDateTime"] = (started, "audita.txt")
        if who := self.operator("\n".join(vendor.get("audita.txt", []))):
            values["OperatorsName"] = (who, "audita.txt")
        values.update(self._core(direct, "acqus"))
        return values

    @classmethod
    def started(cls, audit: str) -> str | None:
        """When the acquisition started, as local ISO 8601, from the text of its audit trail;
        None where it states no start, or one with the offset +0000 (UTC in TopSpin 4.5, whatever
        the zone)."""
        match = cls.STARTED.search(audit)
        if not match or match.group(4) == "+0000":
            return None
        date, clock, fraction = match.group(1, 2, 3)
        return f"{date}T{clock}" + (fraction.ljust(7, "0") if fraction else "")

    @classmethod
    def operator(cls, audit: str) -> str | None:
        """Who the audit trail names (WHO) in the entry of the command that created the data."""
        match = cls.WHO.search(audit)
        return match.group(1).strip() or None if match else None

    def _reference(self, folder: Path, direct: dict) -> dict[str, tuple]:
        """ReferencePPM: the chemical shift at the carrier SFO1 on the axis of the first
        processing (pdata/1 procs SF, the frequency of 0 ppm), else on the default axis whose
        0 ppm lies at the basic frequency BF1."""
        procs = folder / "pdata" / "1" / "procs"
        if procs.is_file():
            frequency = float(ng.bruker.read_jcamp(str(procs))["SF"])
            field = "pdata/1/procs/SF"
        else:
            frequency, field = float(direct["BF1"]), "acqus/BF1"
        shift = (float(direct["SFO1"]) - frequency) / frequency * 1e6
        return {"ReferencePPM": (shift, f"(acqus/SFO1 - {field}) / {field} * 1e6")}

    def _indirect(self, folder: Path, parameters: list[dict]) -> dict[str, tuple]:
        """IndirectSpectralWidth (acqu2s, ... SW in ppm times SFO1, which is the width TopSpin
        processes; its SW_h is not) and IndirectReferencePPM (the shift at each carrier on the
        axis of the first processing, proc2s, ... SF, else BF1) of the indirect dimensions."""
        if not parameters:
            return {}
        if not all("SW" in a and "SFO1" in a for a in parameters):
            return {}
        widths, shifts, fields = [], [], []
        for n, a in enumerate(parameters, start=2):
            procs = folder / "pdata" / "1" / f"proc{n}s"
            if procs.is_file():
                frequency = float(ng.bruker.read_jcamp(str(procs))["SF"])
                fields.append(f"pdata/1/proc{n}s/SF")
            else:
                frequency = float(a.get("BF1") or a["SFO1"])
                fields.append(f"acqu{n}s/BF1" if a.get("BF1") else f"acqu{n}s/SFO1")
            widths.append(float(a["SW"]) * float(a["SFO1"]))
            shifts.append((float(a["SFO1"]) - frequency) / frequency * 1e6)
        return {
            "IndirectSpectralWidth": (widths, "acqu2s, ...: SW * SFO1"),
            "IndirectReferencePPM": (shifts, "(acqu2s, ... SFO1 - SF) / SF * 1e6, SF of "
                                     + ", ".join(fields)),
        }

    @staticmethod
    def _group_delay(direct: dict) -> tuple[float, str] | None:
        """Points the digital filter delays the FID by: GRPDLY (DSPFVS 20 and later), else the
        table nmrglue keeps for the older firmware by DSPFVS and DECIM."""
        if float(direct.get("GRPDLY", -1)) > 0:
            return float(direct["GRPDLY"]), "acqus/GRPDLY"
        version, decimation = int(direct.get("DSPFVS", 0)), direct.get("DECIM")
        table = ng.bruker.bruker_dsp_table.get(version, {})
        if decimation is not None and int(decimation) in table:
            return float(table[int(decimation)]), "acqus/DSPFVS and DECIM, nmrglue's table"
        return None

    def _dimension_info(self, acqus: list[dict], axis: int) -> str:
        """The indirect dimension in words: nucleus, spectral width, frequency, acquisition mode."""
        if axis >= len(acqus):
            return f"no {self.ACQUS[axis]}"
        a = acqus[axis]
        if "SW" not in a or "SFO1" not in a:
            return (f"{self.ACQUS[axis]}: {a.get('NUC1')}, no SW or SFO1, FnMODE "
                    f"{a.get('FnMODE')}, rows as acquired")
        width = float(a["SW"]) * float(a["SFO1"])
        return (f"{self.ACQUS[axis]}: {a['NUC1']}, SW {width:.6g} Hz at SFO1 "
                f"{float(a['SFO1']):.9g} MHz, FnMODE {a.get('FnMODE')}, rows as acquired")

    # --- processed spectra -----------------------------------------------------------------------

    def _processed(self, sniff: Sniff, folder: Path) -> MRImage:
        components = self._components(folder)
        if not components:
            raise ReaderError(f"{folder}: no processed spectrum (1r, 2rr, ...)")
        notes = []
        with self.captured(notes):
            dic, parts = ng.bruker.read_pdata(
                str(folder), bin_files=list(components), all_components=True, scale_data=True
            )
        procs = [dic[name] for name in self.PROCS if name in dic]
        parts = parts if isinstance(parts, list) else [parts]  # one component: an array
        parts = [np.asarray(p, dtype=np.float64).T for p in parts]  # direct dimension first
        dims = ("frequency",) + tuple(f"frequency_indirect_{i}" for i in range(parts[0].ndim - 1))
        if len(parts) == 2 and parts[0].ndim == 1:
            data = parts[0] + 1j * parts[1]
        elif len(parts) > 1:
            data = np.stack(parts, axis=-1)
            dims += ("component",)
            notes.append(f"quadrature components on the last axis: {', '.join(components)}")
        else:
            data = parts[0]
        data = data.reshape((1, 1, 1) + data.shape)
        direct = procs[0]
        width, frequency = float(direct["SW_p"]), float(direct["SF"])
        meta = Meta(self._vendor(folder, dic, self.PROCS + self.ACQUS))
        source = "TopSpin processing parameters"
        meta.set("SpectrometerFrequency", [float(p["SF"]) for p in procs], f"{source}: SF", "SF")
        if all(str(p.get("AXNUC", "")).strip() for p in procs):
            meta.set("ResonantNucleus", [str(p["AXNUC"]) for p in procs],
                     f"{source}: AXNUC", "AXNUC")
        meta.set("NumberOfPoints", int(data.shape[3]), "data shape")
        meta.set("SpectralWidth", width, f"{source}: SW_p", "procs/SW_p")
        meta.set("DwellTime", 1 / width, "derived: 1 / SpectralWidth")
        reference = float(direct["OFFSET"]) - width / (2 * frequency)
        meta.set("ReferencePPM", reference, f"{source}: OFFSET - SW_p / (2 SF)", "procs/OFFSET")
        if "acqus" in dic:
            for key, (value, field) in self._scan(meta.vendor, dic["acqus"]).items():
                meta.set(key, value, f"TopSpin acquisition parameters: {field}", field)
        indirect = procs[1:data.ndim - 3]
        if indirect:
            shifts = [float(p["OFFSET"]) - float(p["SW_p"]) / (2 * float(p["SF"]))
                      for p in indirect]
            meta.set("IndirectReferencePPM", shifts,
                     f"{source}: proc2s, ... OFFSET - SW_p / (2 SF)", "proc2s/OFFSET")
            meta.set("IndirectSpectralWidth", [float(p["SW_p"]) for p in indirect],
                     f"{source}: proc2s, ... SW_p", "proc2s/SW_p")
        experiment = folder.parent.parent
        name = f"{experiment.parent.name}_{experiment.name}_pdata{folder.name}"
        return MRImage(data, self.NO_GEOMETRY, meta, self.provenance(sniff, tuple(notes)), name,
                       dims)

    def _components(self, folder: Path) -> tuple[str, ...]:
        """The processed data files in ``folder``: the real part and the further components."""
        for names in self.COMPONENTS.values():
            if (folder / names[0]).is_file():
                return tuple(n for n in names if (folder / n).is_file())
        return ()

    # --- header ----------------------------------------------------------------------------------

    def _core(self, parameters: dict, name: str) -> dict[str, tuple]:
        """Manufacturer, software version and owner from the first lines of a parameter file."""
        values = {}
        for line in parameters.get("_coreheader", []):
            if match := self.VERSION.match(line):
                version = re.sub(r"\s+", " ", match.group(1)).strip()
                values["SoftwareVersions"] = (version, f"{name}/TITLE")
            elif match := self.ORIGIN.match(line):
                values["Manufacturer"] = (match.group(1).strip(), f"{name}/ORIGIN")
            elif match := self.OWNER.match(line):
                values["DataOwner"] = (match.group(1), f"{name}/OWNER")
        return values

    def _vendor(self, folder: Path, dic: dict, names: tuple[str, ...]) -> dict[str, Any]:
        """The parameter files in ``dic`` and the text files of the folder; with those of a
        processed spectrum, the audit trail of its acquisition."""
        vendor = {name: self.plain(dic[name]) for name in names if name in dic}
        files = [folder / text for text in self.TEXT_FILES + ("title",)]
        if "procs" in names:
            files.append(folder.parent.parent / "audita.txt")
        for file in files:
            if file.is_file():
                vendor[file.name] = file.read_text(errors="replace").splitlines()
        return vendor
