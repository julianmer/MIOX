####################################################################################################
#                                             data.py                                              #
####################################################################################################
#                                                                                                  #
# Authors: J. P. Merkofer (j.p.merkofer@tue.nl)                                                    #
#                                                                                                  #
# Created: 02/10/26                                                                                #
#                                                                                                  #
# Purpose: The objects every reader returns: spectroscopy (complex FIDs in NIfTI-MRS dimension     #
#          order, dwell time, geometry, tagged higher dimensions), images, raw k-space readouts,   #
#          basis sets, priors, fit results, pulse sequences, noise covariances, physiological      #
#          recordings and measurement protocols, each with metadata and the provenance of the      #
#          read.                                                                                   #
#                                                                                                  #
####################################################################################################


#*************#
#   imports   #
#*************#
from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
from mrs_tools.constants import GYRO_MAG_RATIO

# own
from miox.meta.keys import KeyTable
from miox.meta.meta import Meta
from miox.sniffing import Format

if TYPE_CHECKING:
    from nifti_mrs.nifti_mrs import NIFTI_MRS


#**************************************************************************************************#
#                                            Provenance                                            #
#**************************************************************************************************#
#                                                                                                  #
# How a dataset was read: the input files, their format, the reader and the package versions; and  #
# the unpacked archives the files lie in, kept on disk while a provenance holds them.              #
#                                                                                                  #
#**************************************************************************************************#
@dataclass(frozen=True)
class Provenance:
    paths: tuple[Path, ...]
    format: Format
    reader: str
    versions: dict[str, str]
    notes: tuple[str, ...] = ()
    unpacked: tuple[object, ...] = field(default=(), repr=False, compare=False)


#**************************************************************************************************#
#                                             MRSData                                              #
#**************************************************************************************************#
#                                                                                                  #
# One spectroscopy dataset. ``data`` holds the complex FIDs as (x, y, z, t) plus up to three       #
# tagged dimensions (coils, dynamics, edit conditions, ...), following the NIfTI-MRS dimension and #
# conjugation conventions. ``dim_tags`` names dimensions 5 to 7, ``dim_info`` holds their          #
# description and per-index header values. A file may state no frequency, nucleus or dwell time:   #
# ``missing`` names those gaps and ``supply`` fills them from values given by the caller.          #
#                                                                                                  #
#**************************************************************************************************#
class MRSData:
    DIM_KEY = re.compile(r"^dim_([5-7])(?:_(info|header))?$")  # dimension keys of the header
    REQUIRED = ("SpectrometerFrequency", "ResonantNucleus", "DwellTime")  # NIfTI-MRS needs these
    LIST_KEYS = ("SpectrometerFrequency", "ResonantNucleus")  # one value per nucleus
    POSITIVE = ("SpectrometerFrequency", "DwellTime", "SpectralWidth", "FieldStrength")

    def __init__(
        self,
        data: np.ndarray,
        dwelltime: float | None,
        affine: np.ndarray,
        meta: Meta,
        provenance: Provenance,
        dim_tags: tuple[str | None, ...] = (None, None, None),
        dim_info: dict[int, dict] | None = None,
        name: str = "",
    ):
        self.data = data
        self.dwelltime = dwelltime
        self.affine = affine
        self.meta = meta
        self.provenance = provenance
        self.dim_tags = tuple(dim_tags)
        self.dim_info = dim_info if dim_info is not None else {}
        self.name = name

    @classmethod
    def from_nifti_mrs(
        cls,
        image: NIFTI_MRS,
        provenance: Provenance,
        source: str,
        vendor: dict | None = None,
        name: str = "",
    ) -> MRSData:
        """Build from an in-memory NIfTI-MRS image; ``source`` names where its header came from."""
        meta = Meta(vendor)
        dim_info = {}
        for key, value in image.hdr_ext.to_dict().items():
            match = cls.DIM_KEY.match(key)
            if match is None:
                meta.set(key, value, source)
            elif match[2]:
                dim_info.setdefault(int(match[1]), {})[match[2]] = value
        dwelltime = float(image.dwelltime)
        meta.set("DwellTime", dwelltime, source)
        meta.set("NumberOfPoints", int(image.shape[3]), "data shape")
        if "SpectralWidth" not in meta:
            meta.set("SpectralWidth", 1 / dwelltime, "derived: 1 / DwellTime")
        field = float(image.field_strength)
        if not np.isnan(field):
            meta.set(
                "FieldStrength", field, "derived: SpectrometerFrequency / gyromagnetic ratio"
            )
        return cls(
            image.image[:],  # as stored; ``image[:]`` would conjugate to FSL-MRS's convention
            dwelltime,
            image.getAffine("voxel", "world"),
            meta,
            provenance,
            dim_tags=tuple(image.dim_tags),
            dim_info=dim_info,
            name=name,
        )

    @property
    def shape(self) -> tuple[int, ...]:
        return self.data.shape

    @property
    def dims(self) -> tuple[str, ...]:
        """Names of the data dimensions: x, y, z, t, then the tags of dimensions 5 to 7 (dim_5,
        ... where a dimension has none)."""
        names = ("x", "y", "z", "t") + tuple(self.dim_tags)
        names += (None,) * (self.data.ndim - len(names))
        return tuple(f"dim_{n + 1}" if name is None else str(name)
                     for n, name in enumerate(names[: self.data.ndim]))

    @property
    def spectrometer_frequency(self) -> float | None:
        """MHz; None when not stated."""
        value = self.meta.get("SpectrometerFrequency")
        return None if value is None else float(value[0])

    @property
    def nucleus(self) -> str | None:
        value = self.meta.get("ResonantNucleus")
        return None if value is None else value[0]

    @property
    def spectral_width(self) -> float | None:
        """Hz; None when the dwell time is not stated."""
        return None if self.dwelltime is None else 1 / self.dwelltime

    @property
    def n_points(self) -> int:
        return self.data.shape[3]

    @property
    def time_axis(self) -> np.ndarray | None:
        """Seconds from the first point; None when the dwell time is not stated."""
        return None if self.dwelltime is None else np.arange(self.n_points) * self.dwelltime

    @property
    def missing(self) -> tuple[str, ...]:
        """The required keys (frequency, nucleus, dwell time) the file did not state, or stated
        as NaN."""
        missing = []
        for key in self.REQUIRED:
            value = self.meta.get(key)
            value = value[0] if isinstance(value, list) and value else value
            if value is None or value == [] or isinstance(value, float) and np.isnan(value):
                missing.append(key)
        return tuple(missing)

    def supply(self, values: dict[str, Any], source: str = "given") -> None:
        """Fill the standard keys in ``values`` that are not stated; stated values stay.

        Every key must be one of the key table and its value of the key's kind (numbers may
        come as text), else ValueError names the key. A SpectrometerFrequency too large for
        MHz is taken as Hz. The dwell time may come as DwellTime or SpectralWidth; the other
        one and FieldStrength are derived, and the two must not contradict each other.
        """
        keys = KeyTable()
        given = {key: self._given(key, value, keys) for key, value in values.items()}
        self._reciprocal(given)
        missing = self.missing
        for key, (value, note) in given.items():
            if key not in self.meta or key in missing:
                self.meta.set(key, value, f"{source}: {note}" if note else source)
        width = float(self.meta.get("SpectralWidth", 0))  # 0 or less states none
        if self.dwelltime is None and "DwellTime" not in self.meta and width > 0:
            self.meta.set("DwellTime", 1 / width, "derived: 1 / SpectralWidth")
        if self.dwelltime is None and "DwellTime" in self.meta:
            self.dwelltime = float(self.meta["DwellTime"])
            if "SpectralWidth" not in self.meta:
                self.meta.set("SpectralWidth", 1 / self.dwelltime, "derived: 1 / DwellTime")
        frequency, nucleus = self.spectrometer_frequency, self.nucleus
        if "FieldStrength" not in self.meta and frequency is not None and nucleus in GYRO_MAG_RATIO:
            field = frequency / GYRO_MAG_RATIO[nucleus]
            self.meta.set(
                "FieldStrength", field, "derived: SpectrometerFrequency / gyromagnetic ratio"
            )

    def _given(self, key: str, value: Any, keys: KeyTable) -> tuple[Any, str | None]:
        """A value the caller gives for ``key`` as the key table types it, and a note where it
        was changed; ValueError for a key the table does not hold, a value of another kind, an
        empty list of one value per nucleus, a number that is not finite, a time below zero or a
        frequency, dwell time, spectral width or field strength that is not positive."""
        from miox.readers.base import Reader  # here: the readers import this module

        definition = keys.get(key)
        if definition is None:
            raise ValueError(f"{key} is not a standard key (see miox.meta.KeyTable)")
        if key in self.LIST_KEYS and not isinstance(value, (list, tuple)):
            value = [value]
        if key in self.LIST_KEYS and not value:
            raise ValueError(f"{key}: one value per nucleus is needed, not {value!r}")
        value = self._typed(key, value, definition.type)
        for number in value if isinstance(value, list) else [value]:
            if not isinstance(number, float):
                continue
            if not np.isfinite(number):
                raise ValueError(f"{key}: a finite number is needed, not {number!r}")
            if number <= 0 and key in self.POSITIVE or number < 0 and definition.unit == "s":
                raise ValueError(f"{key}: {number!r} is out of range")
        if key == "SpectrometerFrequency" and any(f > Reader.MAX_MHZ for f in value):
            return [f / 1e6 for f in value], f"{value} is in Hz; divided by 1e6"
        return value, None

    @classmethod
    def _typed(cls, key: str, value: Any, kinds: tuple) -> Any:
        """``value`` as ``kinds`` (a key's type: ``list`` once per level of nesting, then the
        types of a value) say: numbers given as text converted, whole numbers and floats to the
        one numeric type a key has."""
        if kinds[0] is list:
            if not isinstance(value, (list, tuple)):
                raise ValueError(f"{key}: a list is needed, not {value!r}")
            return [cls._typed(key, v, kinds[1:]) for v in value] if kinds[1:] else list(value)
        accepted = tuple(t for kind in kinds
                         for t in (kind if isinstance(kind, tuple) else (kind,)))
        numeric = tuple(t for t in accepted if t in (int, float))
        if type(value) in accepted or (isinstance(value, bool) and bool in accepted):
            return value
        if isinstance(value, str) and numeric:
            for convert in sorted(numeric, key=lambda t: t is float):  # a whole number first
                try:
                    return convert(value)
                except ValueError:
                    pass
        elif isinstance(value, (int, float, np.number)) and not isinstance(value, bool) and numeric:
            if float in numeric and int in numeric:
                return int(value) if isinstance(value, np.integer) else float(value)
            if float in numeric or float(value).is_integer():
                return numeric[0](value)
        names = " or ".join(t.__name__ for t in accepted)
        raise ValueError(f"{key}: {names} is needed, not {value!r}")

    def _reciprocal(self, given: dict[str, tuple[Any, str | None]]) -> None:
        """ValueError where a DwellTime or SpectralWidth to be filled in is not positive or not
        the reciprocal (to 1e-6) of the other one, stated or given."""
        pair = {}
        for key in ("DwellTime", "SpectralWidth"):
            if key in self.meta:
                pair[key] = float(self.meta[key])
            elif key in given:
                pair[key] = given[key][0]
                if pair[key] <= 0:
                    raise ValueError(f"{key}: a positive number is needed, not {pair[key]!r}")
        if len(pair) == 2 and not all(key in self.meta for key in pair) and \
                abs(pair["DwellTime"] * pair["SpectralWidth"] - 1) > 1e-6:
            raise ValueError(f"DwellTime {pair['DwellTime']} s and SpectralWidth "
                             f"{pair['SpectralWidth']} Hz contradict each other")

    def acquisition(self) -> str:
        """Nucleus, frequency and dwell time in words, "unknown" where not stated."""
        nucleus = self.nucleus or "unknown nucleus"
        frequency = self.spectrometer_frequency
        frequency = "unknown frequency" if frequency is None else f"{frequency:.4f} MHz"
        dwell = self.dwelltime
        dwell = "unknown dwell time" if dwell is None else f"dwell {dwell * 1e3:.4g} ms"
        return f"{nucleus} at {frequency}, {dwell}"

    def to_dict(self) -> dict:
        """JSON-ready summary: everything except the data array and the vendor header itself."""
        return {
            "name": self.name,
            "format": self.provenance.format,
            "reader": self.provenance.reader,
            "paths": [str(p) for p in self.provenance.paths],
            "shape": list(self.shape),
            "dims": list(self.dims),
            "dwelltime": self.dwelltime,
            "affine": self.affine.tolist(),
            "dim_info": {str(k): v for k, v in self.dim_info.items()},
            "meta": dict(self.meta),
            "source": dict(self.meta.source),
            "vendor_fields": len(self.meta.vendor_fields()),
            "notes": list(self.provenance.notes),
            "versions": self.provenance.versions,
        }

    def __repr__(self) -> str:
        name = f" {self.name}" if self.name else ""
        dims = " ".join(f"{d}={n}" for d, n in zip(self.dims, self.shape, strict=True))
        return f"<MRSData{name} {self.provenance.format} {dims}, {self.acquisition()}>"


#**************************************************************************************************#
#                                             BasisSet                                             #
#**************************************************************************************************#
#                                                                                                  #
# A basis set for fitting: one FID per metabolite (or macromolecule) along dimension 5, the names  #
# in that dimension's header under "Metabolite". Edited sub-spectra, when present, follow along a  #
# further tagged dimension.                                                                        #
#                                                                                                  #
#**************************************************************************************************#
class BasisSet(MRSData):
    @property
    def metabolites(self) -> list[str]:
        return list(self.dim_info.get(5, {}).get("header", {}).get("Metabolite", []))

    def fid(self, metabolite: str) -> np.ndarray:
        """The FID(s) of one metabolite: time first, then any further dimensions."""
        index = self.metabolites.index(metabolite)
        return self.data[0, 0, 0, :, index] if self.data.ndim > 4 else self.data[0, 0, 0, :]

    def __repr__(self) -> str:
        return (
            f"<BasisSet {self.name} {self.provenance.format}: {len(self.metabolites)} metabolites, "
            f"{self.n_points} points, {self.acquisition()}>"
        )



#**************************************************************************************************#
#                                             PriorSet                                             #
#**************************************************************************************************#
#                                                                                                  #
# Prior knowledge for fitting, as peak lists instead of sampled signals: one dict per line, with   #
# at least "metabolite" and "ppm", and what the format adds ("area" or "amplitude", "phase" in     #
# degrees, "linewidth" in Hz, bounds, loop indices). Values a format gives as expressions linking  #
# lines (e.g. "BATP/2") stay strings.                                                              #
#                                                                                                  #
#**************************************************************************************************#
class PriorSet:
    def __init__(self, lines: list[dict], meta: Meta, provenance: Provenance, name: str = ""):
        self.lines = lines
        self.meta = meta
        self.provenance = provenance
        self.name = name

    @property
    def metabolites(self) -> list[str]:
        return list(dict.fromkeys(line["metabolite"] for line in self.lines))

    def lines_of(self, metabolite: str) -> list[dict]:
        return [line for line in self.lines if line["metabolite"] == metabolite]

    def to_dict(self) -> dict:
        """JSON-ready summary: everything except the vendor header itself."""
        return {
            "name": self.name,
            "format": self.provenance.format,
            "reader": self.provenance.reader,
            "paths": [str(p) for p in self.provenance.paths],
            "metabolites": self.metabolites,
            "lines": self.lines,
            "meta": dict(self.meta),
            "source": dict(self.meta.source),
            "vendor_fields": len(self.meta.vendor_fields()),
            "notes": list(self.provenance.notes),
            "versions": self.provenance.versions,
        }

    def __repr__(self) -> str:
        return (
            f"<PriorSet {self.name} {self.provenance.format}: {len(self.metabolites)} metabolites, "
            f"{len(self.lines)} lines>"
        )


#**************************************************************************************************#
#                                            FitResult                                             #
#**************************************************************************************************#
#                                                                                                  #
# The result of fitting one spectrum (one voxel): a row per metabolite with "concentration" and    #
# "sd_percent" (the tool's units; CRLB or %SD) when the format gives them and every other column   #
# under the format's own name; fit diagnostics under the format's names; and, when the format      #
# holds them, curves on a ppm axis ("ppm", "data", "fit", "baseline" and one per metabolite).      #
#                                                                                                  #
#**************************************************************************************************#
class FitResult:
    def __init__(
        self,
        rows: list[dict],
        diagnostics: dict,
        curves: dict[str, np.ndarray],
        meta: Meta,
        provenance: Provenance,
        name: str = "",
        voxel: tuple[int, ...] | None = None,
    ):
        self.rows = rows
        self.diagnostics = diagnostics
        self.curves = curves
        self.meta = meta
        self.provenance = provenance
        self.name = name
        self.voxel = voxel

    @property
    def metabolites(self) -> list[str]:
        return [row["metabolite"] for row in self.rows]

    def row(self, metabolite: str) -> dict:
        return self.rows[self.metabolites.index(metabolite)]

    def to_dict(self) -> dict:
        """JSON-ready summary: everything except the curves and the vendor header itself."""
        return {
            "name": self.name,
            "format": self.provenance.format,
            "reader": self.provenance.reader,
            "paths": [str(p) for p in self.provenance.paths],
            "voxel": self.voxel,
            "rows": self.rows,
            "diagnostics": self.diagnostics,
            "curves": {name: len(values) for name, values in self.curves.items()},
            "meta": dict(self.meta),
            "source": dict(self.meta.source),
            "vendor_fields": len(self.meta.vendor_fields()),
            "notes": list(self.provenance.notes),
            "versions": self.provenance.versions,
        }

    def __repr__(self) -> str:
        voxel = f" voxel {self.voxel}" if self.voxel else ""
        curves = f", curves {list(self.curves)[:4]}..." if self.curves else ""
        return (
            f"<FitResult {self.name}{voxel} {self.provenance.format}: "
            f"{len(self.rows)} metabolites{curves}>"
        )


#**************************************************************************************************#
#                                             MRImage                                              #
#**************************************************************************************************#
#                                                                                                  #
# One MR image (volume or series): ``data`` indexed (i, j, k, further dimensions) as the file      #
# stores the voxels, ``affine`` mapping (i, j, k) to RAS+ millimetres as in NIfTI. ``dims`` names  #
# the dimensions after the third (e.g. "time", "echo").                                            #
#                                                                                                  #
#**************************************************************************************************#
class MRImage:
    def __init__(
        self,
        data: np.ndarray,
        affine: np.ndarray,
        meta: Meta,
        provenance: Provenance,
        name: str = "",
        dims: tuple[str, ...] = (),
    ):
        self.data = data
        self.affine = np.array(affine, dtype=float)  # its own: readers pass shared defaults
        self.meta = meta
        self.provenance = provenance
        self.name = name
        names = ("i", "j", "k") + tuple(dims)
        names += tuple(f"dim{n}" for n in range(len(names), data.ndim))
        self.dims = names[: data.ndim]

    @property
    def shape(self) -> tuple[int, ...]:
        return self.data.shape

    @property
    def voxel_sizes(self) -> tuple[float, float, float]:
        """mm, the lengths of the affine's first three columns."""
        return tuple(float(v) for v in np.linalg.norm(self.affine[:3, :3], axis=0))

    def to_dict(self) -> dict:
        """JSON-ready summary: everything except the data array and the vendor header itself."""
        return {
            "name": self.name,
            "format": self.provenance.format,
            "reader": self.provenance.reader,
            "paths": [str(p) for p in self.provenance.paths],
            "shape": list(self.shape),
            "dims": list(self.dims),
            "dtype": str(self.data.dtype),
            "affine": self.affine.tolist(),
            "meta": dict(self.meta),
            "source": dict(self.meta.source),
            "vendor_fields": len(self.meta.vendor_fields()),
            "notes": list(self.provenance.notes),
            "versions": self.provenance.versions,
        }

    def __repr__(self) -> str:
        name = f" {self.name}" if self.name else ""
        sizes = " x ".join(f"{v:.3g}" for v in self.voxel_sizes)
        kind = f"{self.provenance.format} {self.shape} {self.data.dtype}"
        return f"<MRImage{name} {kind}, {sizes} mm>"


#**************************************************************************************************#
#                                             RawData                                              #
#**************************************************************************************************#
#                                                                                                  #
# Raw k-space as acquired: ``data`` holds the readouts as (readouts, coils, samples) complex       #
# values, ``headers`` one row per readout (a structured array: encoding counters, flags, time      #
# stamps, position and directions of the readout, ...), ``trajectory`` the k-space coordinates of  #
# every sample as (readouts, samples, dimensions) when the file states them. Readouts of unequal   #
# length are padded with zeros to the longest; ``samples`` gives each one's own length.            #
# ``encoding`` holds the file's encoding description (matrix sizes, fields of view in mm, limits   #
# of the counters, trajectory type), ``waveforms`` physiological or other recordings stored with   #
# the readouts (one dict per waveform: header fields and the samples), ``flag_names`` the meaning  #
# of the bits of the readouts' ``flags`` field (bit number from 1: name). Nothing is               #
# reconstructed.                                                                                   #
#                                                                                                  #
#**************************************************************************************************#
class RawData:
    HEADER = np.dtype(  # the ISMRMRD AcquisitionHeader layout of ``headers``
        [
            ("version", "<u2"), ("flags", "<u8"), ("measurement_uid", "<u4"),
            ("scan_counter", "<u4"), ("acquisition_time_stamp", "<u4"),
            ("physiology_time_stamp", "<u4", (3,)), ("number_of_samples", "<u2"),
            ("available_channels", "<u2"), ("active_channels", "<u2"),
            ("channel_mask", "<u8", (16,)), ("discard_pre", "<u2"), ("discard_post", "<u2"),
            ("center_sample", "<u2"), ("encoding_space_ref", "<u2"),
            ("trajectory_dimensions", "<u2"), ("sample_time_us", "<f4"), ("position", "<f4", (3,)),
            ("read_dir", "<f4", (3,)), ("phase_dir", "<f4", (3,)), ("slice_dir", "<f4", (3,)),
            ("patient_table_position", "<f4", (3,)),
            ("idx", [
                ("kspace_encode_step_1", "<u2"), ("kspace_encode_step_2", "<u2"),
                ("average", "<u2"), ("slice", "<u2"), ("contrast", "<u2"), ("phase", "<u2"),
                ("repetition", "<u2"), ("set", "<u2"), ("segment", "<u2"), ("user", "<u2", (8,)),
            ]),
            ("user_int", "<i4", (8,)), ("user_float", "<f4", (8,)),
        ]
    )

    def __init__(
        self,
        data: np.ndarray,
        headers: np.ndarray,
        meta: Meta,
        provenance: Provenance,
        name: str = "",
        trajectory: np.ndarray | None = None,
        samples: np.ndarray | None = None,
        encoding: dict | None = None,
        waveforms: list[dict] | None = None,
        flag_names: dict[int, str] | None = None,
    ):
        self.data = data
        self.headers = headers
        self.meta = meta
        self.provenance = provenance
        self.name = name
        self.trajectory = trajectory
        self.samples = samples if samples is not None else np.full(data.shape[0], data.shape[-1])
        self.encoding = encoding if encoding is not None else {}
        self.waveforms = waveforms if waveforms is not None else []
        self.flag_names = flag_names if flag_names is not None else {}

    @property
    def shape(self) -> tuple[int, ...]:
        return self.data.shape

    @property
    def n_readouts(self) -> int:
        return self.data.shape[0]

    @property
    def n_coils(self) -> int:
        return self.data.shape[1]

    def counters(self, name: str) -> np.ndarray:
        """The encoding counter ``name`` (e.g. "kspace_encode_step_1", "slice") of every readout."""
        return np.asarray(self.headers["idx"][name])

    def flagged(self, name: str) -> np.ndarray:
        """Whether each readout carries the flag ``name`` (a key of ``flag_names``)."""
        bit = next(b for b, n in self.flag_names.items() if n == name)
        return (np.asarray(self.headers["flags"]).astype(np.uint64) >> np.uint64(bit - 1)) & 1 == 1

    def flags_of(self, index: int) -> list[str]:
        """The names of the flags set on readout ``index``."""
        value = int(self.headers["flags"][index])
        return [name for bit, name in self.flag_names.items() if value >> (bit - 1) & 1]

    def to_dict(self) -> dict:
        """JSON-ready summary: everything except the data, headers and the vendor header itself."""
        return {
            "name": self.name,
            "format": self.provenance.format,
            "reader": self.provenance.reader,
            "paths": [str(p) for p in self.provenance.paths],
            "shape": list(self.shape),
            "dtype": str(self.data.dtype),
            "trajectory": None if self.trajectory is None else list(self.trajectory.shape),
            "encoding": self.encoding,
            "waveforms": len(self.waveforms),
            "meta": dict(self.meta),
            "source": dict(self.meta.source),
            "vendor_fields": len(self.meta.vendor_fields()),
            "notes": list(self.provenance.notes),
            "versions": self.provenance.versions,
        }

    def __repr__(self) -> str:
        name = f" {self.name}" if self.name else ""
        trajectory = ", with trajectory" if self.trajectory is not None else ""
        return (
            f"<RawData{name} {self.provenance.format}: {self.n_readouts} readouts x "
            f"{self.n_coils} coils x {self.data.shape[-1]} samples{trajectory}>"
        )


#**************************************************************************************************#
#                                          PulseSequence                                           #
#**************************************************************************************************#
#                                                                                                  #
# A pulse sequence as a Pulseq file describes it: ``version`` (major.minor.revision),              #
# ``definitions`` (the key/value pairs, FOV in metres, times in seconds), ``blocks`` (a structured #
# array with the block id, its duration in units of BlockDurationRaster or its delay event id, and #
# the rf, gx, gy, gz, adc and ext event ids), ``events`` (per table name "rf", "gradients",        #
# "trap", "adc", "delays": the events by id with the columns named as the specification names      #
# them), ``extensions`` (the linked list and the specifications by extension name), ``shapes``     #
# (the decompressed samples by shape id) and ``signature``. ``duration`` is the sum of the block   #
# durations in seconds when the file states them. ``rf``, ``gradient`` and ``adc`` lay an event    #
# out in time (seconds from its block's start), ``block_duration`` and ``starts`` place the        #
# blocks.                                                                                          #
#                                                                                                  #
#**************************************************************************************************#
class PulseSequence:
    def __init__(
        self,
        version: str,
        definitions: dict,
        blocks: np.ndarray,
        events: dict[str, dict[int, dict]],
        extensions: dict,
        shapes: dict[int, np.ndarray],
        signature: dict,
        meta: Meta,
        provenance: Provenance,
        name: str = "",
    ):
        self.version = version
        self.definitions = definitions
        self.blocks = blocks
        self.events = events
        self.extensions = extensions
        self.shapes = shapes
        self.signature = signature
        self.meta = meta
        self.provenance = provenance
        self.name = name

    @property
    def n_blocks(self) -> int:
        return len(self.blocks)

    @property
    def duration(self) -> float | None:
        """Total duration in seconds from the block durations, None for files before 1.4."""
        raster = self.definitions.get("BlockDurationRaster")
        if "duration" not in self.blocks.dtype.names or not isinstance(raster, (int, float)):
            return None
        return float(self.blocks["duration"].sum() * raster)

    @property
    def rf_raster(self) -> float:
        return float(self.definitions.get("RadiofrequencyRasterTime", 1e-6))

    @property
    def gradient_raster(self) -> float:
        return float(self.definitions.get("GradientRasterTime", 1e-5))

    def shape(self, shape_id: int) -> np.ndarray:
        return np.asarray(self.shapes[shape_id], dtype=float)

    def rf(self, rf_id: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
        """Sample times (s from the block start), magnitude (Hz), phase (rad) and end of an
        RF event."""
        event = self.events["rf"][rf_id]
        magnitude = abs(event["amp"]) * np.abs(self.shape(event["mag_id"]))
        phase = 2 * np.pi * self.shape(event["phase_id"]) + float(event.get("phase", 0.0))
        if event.get("time_id", 0) > 0:
            t = self.shape(event["time_id"]) * self.rf_raster
            end = np.ceil(t[-1] / self.rf_raster - 1e-9) * self.rf_raster
        else:
            t = (np.arange(magnitude.size) + 0.5) * self.rf_raster
            end = magnitude.size * self.rf_raster
        delay = event["delay"] * 1e-6
        return t + delay, magnitude, phase, end + delay

    def gradient(self, grad_id: int) -> tuple[np.ndarray, np.ndarray, float]:
        """Sample times (s from the block start), amplitude (Hz/m) and end of a gradient event
        (a trapezoid's corners, an arbitrary gradient's samples)."""
        trap = self.events.get("trap", {}).get(grad_id)
        if trap is not None:
            t = trap.get("delay", 0) * 1e-6 + np.cumsum(
                [0, trap["rise"], trap["flat"], trap["fall"]]) * 1e-6
            return t, trap["amp"] * np.array([0.0, 1, 1, 0]), float(t[-1])
        event = self.events["gradients"][grad_id]
        g = event["amp"] * self.shape(event["shape_id"])
        time_id = event.get("time_id", 0)
        if time_id == 0:
            t, end = (np.arange(g.size) + 0.5) * self.gradient_raster, g.size * self.gradient_raster
        elif time_id == -1:
            t = 0.5 * (np.arange(g.size) + 1) * self.gradient_raster
            end = (g.size + 1) * self.gradient_raster
        else:
            t = self.shape(time_id) * self.gradient_raster
            end = t[-1]
        delay = event["delay"] * 1e-6
        return t + delay, g, end + delay

    def adc(self, adc_id: int) -> tuple[float, float]:
        """Start and end (s from the block start) of an ADC event."""
        event = self.events["adc"][adc_id]
        start = event["delay"] * 1e-6
        return start, start + event["num"] * event["dwell"] * 1e-9

    def block_duration(self, block) -> float:
        """Seconds: the stated duration (from 1.4), else the end of the block's last event."""
        if "duration" in self.blocks.dtype.names:
            return float(block["duration"]) * self.definitions.get("BlockDurationRaster", 1e-5)
        ends = [0.0]
        if block["delay"]:
            ends.append(self.events["delays"][int(block["delay"])]["delay"] * 1e-6)
        if block["rf"]:
            ends.append(self.rf(int(block["rf"]))[3])
        ends += [self.gradient(int(block[g]))[2] for g in ("gx", "gy", "gz") if block[g]]
        if block["adc"]:
            ends.append(self.adc(int(block["adc"]))[1])
        return max(ends)

    @property
    def starts(self) -> np.ndarray:
        """Start of every block in seconds, and the end of the last one."""
        return np.concatenate(([0.0], np.cumsum([self.block_duration(b) for b in self.blocks])))

    def to_dict(self) -> dict:
        """JSON-ready summary: counts, definitions and keys, no tables."""
        return {
            "name": self.name,
            "format": self.provenance.format,
            "reader": self.provenance.reader,
            "paths": [str(p) for p in self.provenance.paths],
            "version": self.version,
            "n_blocks": self.n_blocks,
            "duration": self.duration,
            "events": {name: len(table) for name, table in self.events.items()},
            "extensions": sorted(self.extensions.get("specifications", {})),
            "shapes": len(self.shapes),
            "definitions": self.definitions,
            "meta": dict(self.meta),
            "source": dict(self.meta.source),
            "notes": list(self.provenance.notes),
            "versions": self.provenance.versions,
        }

    def __repr__(self) -> str:
        name = f" {self.name}" if self.name else ""
        duration = f", {self.duration:.4g} s" if self.duration is not None else ""
        return f"<PulseSequence{name} v{self.version}: {self.n_blocks} blocks{duration}>"


#**************************************************************************************************#
#                                             RFPulse                                              #
#**************************************************************************************************#
#                                                                                                  #
# One RF pulse shape: ``amplitude`` and ``phase`` (degrees) per sample, the amplitude in           #
# ``amplitude_unit`` as the file states it ("Hz", "uT", ..., or "relative" when it is scaled to a  #
# peak of 1), and the pulse's ``duration`` in seconds, None when the file leaves it to the         #
# sequence. Each sample holds for duration / samples; ``time`` gives the start of each.            #
#                                                                                                  #
#**************************************************************************************************#
class RFPulse:
    def __init__(
        self,
        amplitude: np.ndarray,
        phase: np.ndarray,
        amplitude_unit: str,
        duration: float | None,
        meta: Meta,
        provenance: Provenance,
        name: str = "",
    ):
        self.amplitude = amplitude
        self.phase = phase
        self.amplitude_unit = amplitude_unit
        self.duration = duration
        self.meta = meta
        self.provenance = provenance
        self.name = name

    @property
    def n_samples(self) -> int:
        return len(self.amplitude)

    @property
    def time(self) -> np.ndarray | None:
        """Start of each sample in seconds; None without a duration."""
        if self.duration is None:
            return None
        return np.arange(self.n_samples) * self.duration / self.n_samples

    @property
    def waveform(self) -> np.ndarray:
        """The complex shape: amplitude x exp(i phase)."""
        return self.amplitude * np.exp(1j * np.radians(self.phase))

    def to_dict(self) -> dict:
        """JSON-ready summary: everything except the samples and the vendor header itself."""
        return {
            "name": self.name,
            "format": self.provenance.format,
            "reader": self.provenance.reader,
            "paths": [str(p) for p in self.provenance.paths],
            "n_samples": self.n_samples,
            "amplitude_unit": self.amplitude_unit,
            "duration": self.duration,
            "meta": dict(self.meta),
            "source": dict(self.meta.source),
            "vendor_fields": len(self.meta.vendor_fields()),
            "notes": list(self.provenance.notes),
            "versions": self.provenance.versions,
        }

    def __repr__(self) -> str:
        name = f" {self.name}" if self.name else ""
        duration = f", {self.duration * 1e3:.4g} ms" if self.duration is not None else ""
        return (f"<RFPulse{name} {self.provenance.format}: {self.n_samples} samples"
                f"{duration}, amplitude in {self.amplitude_unit}>")


#**************************************************************************************************#
#                                          RelaxationData                                          #
#**************************************************************************************************#
#                                                                                                  #
# One relaxation measurement of a benchtop or low-field instrument: the ``signal`` at each of the  #
# ``times`` in seconds (echo times of a CPMG train, recovery times of an inversion or saturation   #
# recovery), the ``sequence`` as the file names it ("CPMG", "IR", "SR", ...), several curves as    #
# rows of ``signal`` (one row per repetition or sample when the file holds more than one decay).   #
#                                                                                                  #
#**************************************************************************************************#
class RelaxationData:
    def __init__(
        self,
        times: np.ndarray,
        signal: np.ndarray,
        sequence: str,
        meta: Meta,
        provenance: Provenance,
        name: str = "",
        fit: dict | None = None,
        distribution: tuple[np.ndarray, np.ndarray] | None = None,
    ):
        self.times = times
        self.signal = signal
        self.sequence = sequence
        self.meta = meta
        self.provenance = provenance
        self.name = name
        self.fit = fit
        """The vendor's fit of the decay, as reported: amplitudes, times (s), offset, errors."""
        self.distribution = distribution
        """A relaxation-time distribution (times in s, amplitudes) fitted to the decay."""

    @property
    def n_points(self) -> int:
        return len(self.times)

    @property
    def n_curves(self) -> int:
        return 1 if self.signal.ndim == 1 else int(np.prod(self.signal.shape[:-1]))

    @property
    def curves(self) -> np.ndarray:
        """The signal as (curves, points)."""
        return self.signal.reshape(-1, self.signal.shape[-1])

    def to_dict(self) -> dict:
        """JSON-ready summary: everything except the samples and the vendor header itself."""
        return {
            "name": self.name,
            "format": self.provenance.format,
            "reader": self.provenance.reader,
            "paths": [str(p) for p in self.provenance.paths],
            "sequence": self.sequence,
            "n_points": self.n_points,
            "n_curves": self.n_curves,
            "time_range": [float(self.times[0]), float(self.times[-1])] if self.n_points else [],
            "complex": bool(np.iscomplexobj(self.signal)),
            "fit": self.fit,
            "distribution_points": len(self.distribution[0]) if self.distribution else 0,
            "meta": dict(self.meta),
            "source": dict(self.meta.source),
            "vendor_fields": len(self.meta.vendor_fields()),
            "notes": list(self.provenance.notes),
            "versions": self.provenance.versions,
        }

    def __repr__(self) -> str:
        name = f" {self.name}" if self.name else ""
        curves = f" x {self.n_curves} curves" if self.n_curves > 1 else ""
        span = f" to {self.times[-1]:.4g} s" if self.n_points else ""
        return (f"<RelaxationData{name} {self.provenance.format}: {self.sequence}, "
                f"{self.n_points} points{curves}{span}>")


#**************************************************************************************************#
#                                         NoiseCovariance                                          #
#**************************************************************************************************#
#                                                                                                  #
# The noise covariance of the receive channels: ``matrix`` (channels x channels, complex), the     #
# ``coil_labels`` of its rows (number and name, as far as the file names them), the relative       #
# receiver noise ``bandwidth``, the ``dwell_time`` of the noise samples in seconds and the         #
# ``sample_count`` the matrix was estimated from.                                                  #
#                                                                                                  #
#**************************************************************************************************#
class NoiseCovariance:
    def __init__(
        self,
        matrix: np.ndarray,
        coil_labels: list[dict],
        bandwidth: float | None,
        dwell_time: float | None,
        sample_count: int | None,
        meta: Meta,
        provenance: Provenance,
        name: str = "",
    ):
        self.matrix = matrix
        self.coil_labels = coil_labels
        self.bandwidth = bandwidth
        self.dwell_time = dwell_time
        self.sample_count = sample_count
        self.meta = meta
        self.provenance = provenance
        self.name = name

    @property
    def n_coils(self) -> int:
        return self.matrix.shape[0]

    def to_dict(self) -> dict:
        """JSON-ready summary: everything except the matrix and the vendor header itself."""
        return {
            "name": self.name,
            "format": self.provenance.format,
            "reader": self.provenance.reader,
            "paths": [str(p) for p in self.provenance.paths],
            "shape": list(self.matrix.shape),
            "coil_labels": self.coil_labels,
            "bandwidth": self.bandwidth,
            "dwell_time": self.dwell_time,
            "sample_count": self.sample_count,
            "meta": dict(self.meta),
            "source": dict(self.meta.source),
            "notes": list(self.provenance.notes),
            "versions": self.provenance.versions,
        }

    def __repr__(self) -> str:
        name = f" {self.name}" if self.name else ""
        return (
            f"<NoiseCovariance{name} {self.provenance.format}: {self.n_coils} x {self.n_coils}, "
            f"{self.sample_count} samples>"
        )


#**************************************************************************************************#
#                                            PhysioData                                            #
#**************************************************************************************************#
#                                                                                                  #
# A physiological or other continuous recording at one sampling frequency: ``data`` (samples x     #
# channels, as recorded), ``channels`` (their names, as BIDS names them where it does: cardiac,    #
# respiratory, trigger, ...), ``sampling_frequency`` in Hz, ``start_time`` in seconds against the  #
# clock ``time_reference`` names (e.g. seconds since midnight on the scanner clock), and           #
# ``events`` (per event name the indices of the samples at or right after each event: triggers,    #
# volume markers). Either may be None when the file does not state it.                             #
#                                                                                                  #
#**************************************************************************************************#
class PhysioData:
    def __init__(
        self,
        data: np.ndarray,
        channels: tuple[str, ...],
        sampling_frequency: float | None,
        start_time: float | None,
        time_reference: str,
        events: dict[str, np.ndarray],
        meta: Meta,
        provenance: Provenance,
        name: str = "",
    ):
        self.data = data
        self.channels = tuple(channels)
        self.sampling_frequency = sampling_frequency
        self.start_time = start_time
        self.time_reference = time_reference
        self.events = events
        self.meta = meta
        self.provenance = provenance
        self.name = name

    @property
    def n_samples(self) -> int:
        return self.data.shape[0]

    @property
    def duration(self) -> float | None:
        """Seconds covered by the samples, None without a sampling frequency."""
        if not self.sampling_frequency:
            return None
        return self.n_samples / self.sampling_frequency

    def times(self) -> np.ndarray | None:
        """The time of every sample in seconds (from 0 without a start time)."""
        if not self.sampling_frequency:
            return None
        return (self.start_time or 0.0) + np.arange(self.n_samples) / self.sampling_frequency

    def to_dict(self) -> dict:
        """JSON-ready summary: everything except the samples and the vendor header itself."""
        return {
            "name": self.name,
            "format": self.provenance.format,
            "reader": self.provenance.reader,
            "paths": [str(p) for p in self.provenance.paths],
            "shape": list(self.data.shape),
            "channels": list(self.channels),
            "sampling_frequency": self.sampling_frequency,
            "start_time": self.start_time,
            "time_reference": self.time_reference,
            "events": {name: len(indices) for name, indices in self.events.items()},
            "meta": dict(self.meta),
            "source": dict(self.meta.source),
            "notes": list(self.provenance.notes),
            "versions": self.provenance.versions,
        }

    def __repr__(self) -> str:
        name = f" {self.name}" if self.name else ""
        rate = f" at {self.sampling_frequency:g} Hz" if self.sampling_frequency else ""
        return (
            f"<PhysioData{name} {self.provenance.format}: {self.n_samples} samples x "
            f"{', '.join(self.channels)}{rate}>"
        )


#**************************************************************************************************#
#                                             Protocol                                             #
#**************************************************************************************************#
#                                                                                                  #
# One measurement protocol as a protocol file (an exported exam tree, a single protocol, a printed #
# protocol) holds it: its ``name``, its ``location`` in the exam tree (directories, program), the  #
# standard keys in ``meta`` and every parameter in the vendor header.                              #
#                                                                                                  #
#**************************************************************************************************#
class Protocol:
    def __init__(
        self, name: str, location: tuple[str, ...], meta: Meta, provenance: Provenance,
    ):
        self.name = name
        self.location = tuple(location)
        self.meta = meta
        self.provenance = provenance

    def to_dict(self) -> dict:
        """JSON-ready summary: everything except the vendor header itself."""
        return {
            "name": self.name,
            "location": list(self.location),
            "format": self.provenance.format,
            "reader": self.provenance.reader,
            "paths": [str(p) for p in self.provenance.paths],
            "meta": dict(self.meta),
            "source": dict(self.meta.source),
            "notes": list(self.provenance.notes),
            "versions": self.provenance.versions,
        }

    def __repr__(self) -> str:
        where = f" in {' / '.join(self.location)}" if self.location else ""
        return f"<Protocol {self.name}{where} {self.provenance.format}>"


#**************************************************************************************************#
#                                             Phantom                                              #
#**************************************************************************************************#
#                                                                                                  #
# A simulation phantom as a set of spins: ``positions`` (spins, 3) in metres, ``properties`` one   #
# array per spin property by name (rho, T1, T2, T2s in seconds, ...) with their ``units``, the     #
# ``motion`` definitions as the file gives them, and ``grid`` when the phantom is defined on a     #
# voxel grid (shape, resolution and offset in metres, and the grid index of every spin).           #
#                                                                                                  #
#**************************************************************************************************#
class Phantom:
    def __init__(
        self,
        positions: np.ndarray,
        properties: dict[str, np.ndarray],
        units: dict[str, str],
        motion: list[dict],
        meta: Meta,
        provenance: Provenance,
        name: str = "",
        grid: dict | None = None,
    ):
        self.positions = positions
        self.properties = properties
        self.units = units
        self.motion = motion
        self.meta = meta
        self.provenance = provenance
        self.name = name
        self.grid = grid

    @property
    def n_spins(self) -> int:
        return self.positions.shape[0]

    def to_dict(self) -> dict:
        """JSON-ready summary: everything except the spin arrays and the vendor header itself."""
        return {
            "name": self.name,
            "format": self.provenance.format,
            "reader": self.provenance.reader,
            "paths": [str(p) for p in self.provenance.paths],
            "n_spins": self.n_spins,
            "properties": list(self.properties),
            "units": self.units,
            "motion": len(self.motion),
            "grid": None if self.grid is None else {
                k: v for k, v in self.grid.items() if k != "indices"},
            "meta": dict(self.meta),
            "source": dict(self.meta.source),
            "notes": list(self.provenance.notes),
            "versions": self.provenance.versions,
        }

    def __repr__(self) -> str:
        name = f" {self.name}" if self.name else ""
        return (f"<Phantom{name} {self.provenance.format}: {self.n_spins} spins, "
                f"{', '.join(self.properties)}>")


#**************************************************************************************************#
#                                            Tractogram                                            #
#**************************************************************************************************#
#                                                                                                  #
# Streamlines as one array of ``points`` (all points, 3) in mm with ``offsets`` (streamlines + 1): #
# streamline i runs over points[offsets[i]:offsets[i + 1]]; ``points`` is None for files of values #
# per point only (MRtrix .tsf, sampled on a .tck). ``space`` names the frame the points            #
# are in (RAS world mm unless the reader says otherwise). ``point_data`` holds arrays with one row #
# per point, ``streamline_data`` one row per streamline; ``reference`` the image geometry the file #
# states (dimensions, voxel sizes, affine), when it does.                                          #
#                                                                                                  #
#**************************************************************************************************#
class Tractogram:
    def __init__(
        self,
        points: np.ndarray | None,
        offsets: np.ndarray,
        space: str,
        point_data: dict[str, np.ndarray],
        streamline_data: dict[str, np.ndarray],
        reference: dict | None,
        meta: Meta,
        provenance: Provenance,
        name: str = "",
    ):
        self.points = points
        self.offsets = offsets
        self.space = space
        self.point_data = point_data
        self.streamline_data = streamline_data
        self.reference = reference
        self.meta = meta
        self.provenance = provenance
        self.name = name

    @property
    def n_streamlines(self) -> int:
        return len(self.offsets) - 1

    @property
    def n_points(self) -> int:
        return int(self.offsets[-1])

    def streamline(self, i: int) -> np.ndarray:
        return self.points[self.offsets[i]:self.offsets[i + 1]]

    def to_dict(self) -> dict:
        """JSON-ready summary: everything except the point arrays and the vendor header."""
        return {
            "name": self.name,
            "format": self.provenance.format,
            "reader": self.provenance.reader,
            "paths": [str(p) for p in self.provenance.paths],
            "n_streamlines": self.n_streamlines,
            "n_points": self.n_points,
            "space": self.space,
            "point_data": list(self.point_data),
            "streamline_data": list(self.streamline_data),
            "reference": self.reference,
            "meta": dict(self.meta),
            "source": dict(self.meta.source),
            "notes": list(self.provenance.notes),
            "versions": self.provenance.versions,
        }

    def __repr__(self) -> str:
        name = f" {self.name}" if self.name else ""
        return (f"<Tractogram{name} {self.provenance.format}: {self.n_streamlines} streamlines, "
                f"{self.n_points} points>")


#**************************************************************************************************#
#                                             Surface                                              #
#**************************************************************************************************#
#                                                                                                  #
# A surface mesh: ``vertices`` (n, 3) in mm and ``faces`` (m, 3) vertex indices, both None for a   #
# file that holds only per-vertex data. ``space`` names the frame of the vertices as the file      #
# states it (e.g. scanner RAS, or FreeSurfer's tkr RAS with the c_ras offset in ``meta``).         #
# ``vertex_data`` holds arrays with one row per vertex; ``labels`` per-vertex label arrays by name #
# with their tables {value: (name, rgba)}.                                                         #
#                                                                                                  #
#**************************************************************************************************#
class Surface:
    def __init__(
        self,
        vertices: np.ndarray | None,
        faces: np.ndarray | None,
        space: str,
        vertex_data: dict[str, np.ndarray],
        labels: dict[str, dict],
        meta: Meta,
        provenance: Provenance,
        name: str = "",
    ):
        self.vertices = vertices
        self.faces = faces
        self.space = space
        self.vertex_data = vertex_data
        self.labels = labels
        self.meta = meta
        self.provenance = provenance
        self.name = name

    @property
    def n_vertices(self) -> int | None:
        if self.vertices is not None:
            return int(self.vertices.shape[0])
        arrays = list(self.vertex_data.values()) + [v["values"] for v in self.labels.values()]
        return int(arrays[0].shape[0]) if arrays else None

    def to_dict(self) -> dict:
        """JSON-ready summary: everything except the arrays and the vendor header."""
        return {
            "name": self.name,
            "format": self.provenance.format,
            "reader": self.provenance.reader,
            "paths": [str(p) for p in self.provenance.paths],
            "n_vertices": self.n_vertices,
            "n_faces": None if self.faces is None else int(self.faces.shape[0]),
            "space": self.space,
            "vertex_data": list(self.vertex_data),
            "labels": list(self.labels),
            "meta": dict(self.meta),
            "source": dict(self.meta.source),
            "notes": list(self.provenance.notes),
            "versions": self.provenance.versions,
        }

    def __repr__(self) -> str:
        name = f" {self.name}" if self.name else ""
        faces = f", {self.faces.shape[0]} faces" if self.faces is not None else ""
        return f"<Surface{name} {self.provenance.format}: {self.n_vertices} vertices{faces}>"


#**************************************************************************************************#
#                                            Transform                                             #
#**************************************************************************************************#
#                                                                                                  #
# A spatial transform as the file states it: ``kind`` "affine" (``matrix`` 4 x 4) or               #
# "displacement" (``field`` (i, j, k, 3) on a grid with ``grid_affine``), in the file's            #
# ``convention`` (e.g. "FSL scaled voxel", "ITK LPS physical", "LTA RAS"); ``ras_matrix`` is the   #
# same affine as a map between RAS world coordinates in mm, when the file states enough to derive  #
# it. ``source`` and ``target`` hold what the file says about the two spaces (file names, image    #
# geometry).                                                                                       #
#                                                                                                  #
#**************************************************************************************************#
class Transform:
    def __init__(
        self,
        kind: str,
        convention: str,
        matrix: np.ndarray | None,
        field: np.ndarray | None,
        grid_affine: np.ndarray | None,
        ras_matrix: np.ndarray | None,
        source: dict,
        target: dict,
        meta: Meta,
        provenance: Provenance,
        name: str = "",
    ):
        self.kind = kind
        self.convention = convention
        self.matrix = matrix
        self.field = field
        self.grid_affine = grid_affine
        self.ras_matrix = ras_matrix
        self.source = source
        self.target = target
        self.meta = meta
        self.provenance = provenance
        self.name = name

    def to_dict(self) -> dict:
        """JSON-ready summary: everything except a displacement field and the vendor header."""
        return {
            "name": self.name,
            "format": self.provenance.format,
            "reader": self.provenance.reader,
            "paths": [str(p) for p in self.provenance.paths],
            "kind": self.kind,
            "convention": self.convention,
            "matrix": None if self.matrix is None else self.matrix.tolist(),
            "field_shape": None if self.field is None else list(self.field.shape),
            "ras_matrix": None if self.ras_matrix is None else self.ras_matrix.tolist(),
            "source_space": self.source,
            "target_space": self.target,
            "meta": dict(self.meta),
            "source": dict(self.meta.source),
            "vendor_fields": len(self.meta.vendor_fields()),
            "notes": list(self.provenance.notes),
            "versions": self.provenance.versions,
        }

    def __repr__(self) -> str:
        name = f" {self.name}" if self.name else ""
        return f"<Transform{name} {self.provenance.format}: {self.kind}, {self.convention}>"
