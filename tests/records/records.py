####################################################################################################
#                                            records.py                                            #
####################################################################################################
#                                                                                                  #
# Authors: J. P. Merkofer (j.p.merkofer@tue.nl)                                                    #
#                                                                                                  #
# Created: 02/10/26                                                                                #
#                                                                                                  #
# Purpose: Records of what the readers return for the public test files: names, shape, dimensions, #
#          dwell time, standard keys and a fingerprint of the data. Files that cannot be read are  #
#          recorded with their error, so a change either way shows up.                             #
#                                                                                                  #
####################################################################################################


#*************#
#   imports   #
#*************#
from __future__ import annotations

import json
import math
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np

# own
from miox import (
    FitResult,
    Format,
    Loader,
    MRImage,
    NoiseCovariance,
    Phantom,
    PhysioData,
    PriorSet,
    Protocol,
    PulseSequence,
    RawData,
    RelaxationData,
    RFPulse,
    Sniffer,
    Surface,
    Tractogram,
    Transform,
)
from tests.conftest import PUBLIC_DATA, RECORDS


#**************************************************************************************************#
#                                           ReadRecords                                            #
#**************************************************************************************************#
#                                                                                                  #
# Builds, stores and compares the read records. Floats compare with a relative tolerance; every    #
# other value must be equal. Data are pinned by their norm and by a probe of where the values lie  #
# (see probe), spectroscopy and images also by their affine; the arrays and tables of the other    #
# kinds (samples, waveforms, meshes, labels, streamlines, matrices, events, shapes, curves, peaks) #
# by a probe too.                                                                                  #
#                                                                                                  #
#**************************************************************************************************#
class ReadRecords:
    PATH = RECORDS / "read.json"
    VOLATILE = {"ConversionTime", "ConversionMethod"}  # change with every run or version
    RTOL = 1e-6
    PROBE_TOLERANCE = 1e-7  # absolute: the probe is a ratio of at most 1
    BRUKER_DATA = {"fid", "fid_proc.64", "2dseq", "rawdata.job0"}  # Bruker files that hold data
    TOPSPIN_DATA = {"fid", "ser", "1r", "2rr", "3rrr"}  # one file per experiment or pdata folder
    FOLDER_FORMATS = {  # formats of a whole folder: the folder is read, not its files
        Format.BASIS_FOLDER, Format.NIFTI_ZARR, Format.FSL_MRS_DYNAMIC, Format.SPINWIZARD_BASIS,
    }

    def __init__(self):
        self.loader = Loader()
        self.sniffer = Sniffer()

    def expected(self) -> dict[str, Any]:
        return json.loads(self.PATH.read_text()) if self.PATH.is_file() else {}

    def record(self, path: Path) -> list[dict] | dict:
        """What the loader returns for ``path``, or the error it raises."""
        try:
            datasets = self.loader.load(path)
        except Exception as e:
            message = str(e).replace(str(PUBLIC_DATA) + "/", "")
            return {"error": f"{type(e).__name__}: {message}"}
        return [self._dataset(d) for d in datasets]

    def targets(self) -> Iterator[Path]:
        """Public files whose format has a reader, and folders of a folder format."""
        for path in sorted(q for top in PUBLIC_DATA.iterdir() for q in top.rglob("*")):
            if ".git" in path.parts or "augmentrum_reference" in path.parts:  # derived arrays
                continue
            if any(part.endswith(".part") for part in path.parts):  # a download in progress
                continue
            if path.is_dir():
                if self.sniffer.sniff(path).format in self.FOLDER_FORMATS:
                    yield path
                continue
            if not path.is_file() or self.is_lfs_pointer(path):
                continue
            fmt = self.sniffer.sniff(path).format
            if fmt not in self.loader.readers:
                continue
            if fmt == Format.BRUKER and path.name not in self.BRUKER_DATA:
                continue
            if fmt in (Format.TOPSPIN, Format.TOPSPIN_PROCESSED) and not self._topspin_data(path):
                continue
            if fmt == Format.DICOM_IMAGE:  # single slices; series are checked against dcm2niix
                continue
            yield path

    def differences(self, expected: Any, got: Any, where: str = "") -> list[str]:
        """Paths at which ``got`` differs from ``expected``."""
        if isinstance(expected, dict) and isinstance(got, dict):
            keys = expected.keys() | got.keys()
            return [d for k in sorted(keys) for d in self._child(expected, got, k, where)]
        if isinstance(expected, list) and isinstance(got, list) and len(expected) == len(got):
            return [
                d
                for i, (e, g) in enumerate(zip(expected, got, strict=True))
                for d in self.differences(e, g, f"{where}[{i}]")
            ]
        if isinstance(expected, float) or isinstance(got, float):
            if self._close(expected, got, self.PROBE_TOLERANCE if "_probe" in where else 1e-12):
                return []
        elif expected == got:
            return []
        return [f"{where or '/'}: expected {expected!r}, got {got!r}"]

    def _topspin_data(self, path: Path) -> bool:
        """A TopSpin data file, or the acqus of an experiment without data."""
        if path.name in self.TOPSPIN_DATA:
            return True
        if path.name != "acqus":
            return False
        processed = (p for n in self.TOPSPIN_DATA for p in path.parent.glob(f"pdata/*/{n}"))
        acquired = any((path.parent / n).is_file() for n in ("fid", "ser"))
        return not acquired and not any(processed)

    @staticmethod
    def is_lfs_pointer(path: Path) -> bool:
        if path.is_dir():
            return False
        with open(path, "rb") as fh:
            return fh.read(30).startswith(b"version https://git-lfs")

    @staticmethod
    def is_error(record: Any) -> bool:
        """A record of a file that cannot be read."""
        return isinstance(record, dict) and "error" in record

    def _child(self, expected: dict, got: dict, key: str, where: str) -> list[str]:
        if key not in expected:
            return [f"{where}/{key}: unexpected"]
        if key not in got:
            return [f"{where}/{key}: missing"]
        return self.differences(expected[key], got[key], f"{where}/{key}")

    @staticmethod
    def norm(data: np.ndarray) -> float:
        """The 2-norm summed in double precision: a float32 sum differs between BLAS libraries
        (macOS Accelerate, Linux OpenBLAS) by more than RTOL."""
        return float(np.linalg.norm(np.asarray(data, dtype=np.result_type(data, np.float64))))

    @staticmethod
    def probe(data: np.ndarray) -> list[float]:
        """Where the values lie, as two numbers: the sum of the values times cos(k), k their
        position in the array, over the sum of their magnitudes (real and imaginary part). Unlike
        a norm or a sum it changes when values swap places (transients, coils, a flipped axis),
        change sign or are conjugated. Values that are not finite count as 0."""
        flat = np.asarray(data).reshape(-1)
        total, scale, step = 0j, 0.0, 1 << 20
        for start in range(0, flat.size, step):
            chunk = np.nan_to_num(flat[start:start + step].astype(np.complex128),
                                  nan=0.0, posinf=0.0, neginf=0.0)
            total += complex(np.sum(chunk * np.cos(np.arange(start, start + chunk.size))))
            scale += float(np.sum(np.abs(chunk)))
        if not scale:
            return [0.0, 0.0]
        return [total.real / scale, total.imag / scale]

    @classmethod
    def numbers(cls, value: Any) -> np.ndarray:
        """The numbers in ``value`` in their order, for a probe of a table: keys and values of a
        dict, items of a list or an array, a structured array column after column. Text and None
        are left out."""
        if isinstance(value, np.ndarray) and value.dtype.names:
            parts = [cls.numbers(value[name]) for name in value.dtype.names]
        elif isinstance(value, np.ndarray) and value.dtype.kind in "biufc":
            return value.reshape(-1).astype(np.complex128)
        elif isinstance(value, (bool, int, float, complex, np.number, np.bool_)):
            return np.array([value], dtype=np.complex128)
        elif isinstance(value, dict):
            parts = [cls.numbers(v) for item in value.items() for v in item]
        elif isinstance(value, (list, tuple, np.ndarray)):
            parts = [cls.numbers(v) for v in value]
        else:
            return np.zeros(0, dtype=np.complex128)
        return np.concatenate(parts) if parts else np.zeros(0, dtype=np.complex128)

    def _close(self, a: Any, b: Any, abs_tol: float = 1e-12) -> bool:
        if not all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in (a, b)):
            return False
        if math.isnan(a) or math.isnan(b):
            return math.isnan(a) and math.isnan(b)
        return math.isclose(a, b, rel_tol=self.RTOL, abs_tol=abs_tol)

    def _dataset(self, d) -> dict:
        if isinstance(d, Protocol):
            record = {
                "name": d.name,
                "location": list(d.location),
                "meta": {k: v for k, v in d.meta.items() if k not in self.VOLATILE},
            }
            return json.loads(json.dumps(record, default=str))
        if isinstance(d, Phantom):
            record = {
                "name": d.name,
                "n_spins": d.n_spins,
                "properties": list(d.properties),
                "units": d.units,
                "motion": len(d.motion),
                "positions_head": d.positions[:2].tolist(),
                "property_sums": {k: float(np.nansum(np.where(np.isinf(v), 0, v)))
                                  for k, v in d.properties.items()},
                "meta": {k: v for k, v in d.meta.items() if k not in self.VOLATILE},
            }
            return json.loads(json.dumps(record, default=str))
        if isinstance(d, Tractogram):
            record = {
                "name": d.name,
                "n_streamlines": d.n_streamlines,
                "n_points": d.n_points,
                "space": d.space,
                "points_head": None if d.points is None else d.points[:2].tolist(),
                "points_sum": None if d.points is None else float(np.sum(d.points)),
                "points_probe": None if d.points is None else self.probe(d.points),
                "offsets_probe": self.probe(d.offsets),
                "point_data": {k: list(v.shape) for k, v in d.point_data.items()},
                "streamline_data": {k: list(v.shape) for k, v in d.streamline_data.items()},
                "reference": d.reference,
                "meta": {k: v for k, v in d.meta.items() if k not in self.VOLATILE},
            }
            return json.loads(json.dumps(record, default=str))
        if isinstance(d, Surface):
            record = {
                "name": d.name,
                "n_vertices": d.n_vertices,
                "n_faces": None if d.faces is None else int(d.faces.shape[0]),
                "space": d.space,
                "vertices_head": None if d.vertices is None else d.vertices[:2].tolist(),
                "vertices_sum": None if d.vertices is None else float(np.sum(d.vertices)),
                "vertices_probe": None if d.vertices is None else self.probe(d.vertices),
                "faces_probe": None if d.faces is None else self.probe(d.faces),
                "vertex_data": {k: [list(v.shape), float(np.nansum(v))]
                                for k, v in d.vertex_data.items()},
                "vertex_data_probe": {k: self.probe(v) for k, v in d.vertex_data.items()},
                "labels": {k: len(v["table"]) for k, v in d.labels.items()},
                "labels_probe": {k: self.probe(self.numbers(v)) for k, v in d.labels.items()},
                "meta": {k: v for k, v in d.meta.items() if k not in self.VOLATILE},
            }
            return json.loads(json.dumps(record, default=str))
        if isinstance(d, Transform):
            record = {
                "name": d.name,
                "kind": d.kind,
                "convention": d.convention,
                "matrix": None if d.matrix is None else d.matrix.tolist(),
                "ras_matrix": None if d.ras_matrix is None else d.ras_matrix.tolist(),
                "field_shape": None if d.field is None else list(d.field.shape),
                "source": d.source,
                "target": d.target,
                "meta": {k: v for k, v in d.meta.items() if k not in self.VOLATILE},
            }
            return json.loads(json.dumps(record, default=str))
        if isinstance(d, PhysioData):
            record = {
                "name": d.name,
                "shape": list(d.data.shape),
                "channels": list(d.channels),
                "sampling_frequency": d.sampling_frequency,
                "start_time": d.start_time,
                "events": {k: len(v) for k, v in d.events.items()},
                "events_probe": {k: self.probe(self.numbers(v)) for k, v in d.events.items()},
                "data_head": d.data[:3].tolist(),
                "data_sum": float(np.nansum(d.data)),
                "data_probe": self.probe(d.data),
                "meta": {k: v for k, v in d.meta.items() if k not in self.VOLATILE},
            }
            return json.loads(json.dumps(record, default=str))
        if isinstance(d, RFPulse):
            record = {
                "name": d.name,
                "n_samples": d.n_samples,
                "amplitude_unit": d.amplitude_unit,
                "duration": d.duration,
                "amplitude_head": d.amplitude[:3].tolist(),
                "amplitude_sum": float(np.sum(d.amplitude)),
                "phase_sum": float(np.sum(d.phase)),
                "amplitude_probe": self.probe(d.amplitude),
                "phase_probe": self.probe(d.phase),
                "meta": {k: v for k, v in d.meta.items() if k not in self.VOLATILE},
            }
            return json.loads(json.dumps(record, default=str))
        if isinstance(d, RelaxationData):
            record = {
                "name": d.name,
                "sequence": d.sequence,
                "shape": list(d.signal.shape),
                "times_head": d.times[:3].tolist(),
                "signal_head": [[c.real, c.imag] for c in d.curves[0, :3]],
                "signal_norm": float(np.linalg.norm(d.signal)),
                "times_probe": self.probe(d.times),
                "signal_probe": self.probe(d.signal),
                "meta": {k: v for k, v in d.meta.items() if k not in self.VOLATILE},
            }
            return json.loads(json.dumps(record, default=str))
        if isinstance(d, NoiseCovariance):
            record = {
                "name": d.name,
                "shape": list(d.matrix.shape),
                "coil_labels": d.coil_labels,
                "bandwidth": d.bandwidth,
                "dwell_time": d.dwell_time,
                "sample_count": d.sample_count,
                "trace": float(np.trace(d.matrix).real),
                "matrix_probe": self.probe(d.matrix),
                "meta": {k: v for k, v in d.meta.items() if k not in self.VOLATILE},
            }
            return json.loads(json.dumps(record, default=str))
        if isinstance(d, PulseSequence):
            record = {
                "name": d.name,
                "version": d.version,
                "n_blocks": d.n_blocks,
                "duration": d.duration,
                "events": {name: len(table) for name, table in d.events.items()},
                "blocks_probe": self.probe(self.numbers(d.blocks)),
                "events_probe": {name: self.probe(self.numbers(table))
                                 for name, table in d.events.items()},
                "shapes": len(d.shapes),
                "shapes_probe": self.probe(self.numbers(d.shapes)),
                "definitions": d.definitions,
                "meta": {k: v for k, v in d.meta.items() if k not in self.VOLATILE},
            }
            return json.loads(json.dumps(record, default=str))
        if isinstance(d, RawData):
            record = {
                "name": d.name,
                "shape": list(d.shape),
                "dtype": str(d.data.dtype),
                "trajectory": None if d.trajectory is None else list(d.trajectory.shape),
                "waveforms": len(d.waveforms),
                "meta": {k: v for k, v in d.meta.items() if k not in self.VOLATILE},
                "data_norm": self.norm(d.data),
                "data_probe": self.probe(d.data),
                "first_readout": [[float(z.real), float(z.imag)] for z in d.data[0, 0, :3]],
                "counters_head": {
                    n: d.counters(n)[:4].tolist()
                    for n in ("kspace_encode_step_1", "kspace_encode_step_2", "slice")
                },
            }
            return json.loads(json.dumps(record, default=str))
        if isinstance(d, MRImage):
            values = np.abs(d.data) if np.iscomplexobj(d.data) else d.data
            record = {
                "name": d.name,
                "shape": list(d.shape),
                "dims": list(d.dims),
                "dtype": str(d.data.dtype),
                "affine": np.round(d.affine, 6).tolist(),
                "meta": {k: v for k, v in d.meta.items() if k not in self.VOLATILE},
                "data_sum": float(np.sum(values, dtype=np.float64)),
                "data_norm": float(np.linalg.norm(np.asarray(values, dtype=np.float64))),
                "data_probe": self.probe(d.data),
            }
            return json.loads(json.dumps(record, default=str))
        if isinstance(d, FitResult):
            record = {
                "name": d.name,
                "voxel": d.voxel,
                "rows": d.rows,
                "diagnostics": d.diagnostics,
                "meta": dict(d.meta),
                "curves": {k: [len(v), float(np.sum(v))] for k, v in d.curves.items()},
                "curves_probe": {k: self.probe(v) for k, v in d.curves.items()},
            }
            return json.loads(json.dumps(record, default=str))
        if isinstance(d, PriorSet):
            record = {
                "name": d.name,
                "metabolites": d.metabolites,
                "n_lines": len(d.lines),
                "meta": dict(d.meta),
                "lines_head": d.lines[:3],
                "lines_probe": self.probe(self.numbers(d.lines)),
            }
            return json.loads(json.dumps(record, default=str))
        first_fid = d.data.reshape(d.shape[:4] + (-1,))[0, 0, 0, :, 0]
        record = {
            "name": d.name,
            "shape": list(d.shape),
            "dims": list(d.dims),
            "dwelltime": d.dwelltime,
            "meta": {k: v for k, v in d.meta.items() if k not in self.VOLATILE},
            "fid_head": [[float(z.real), float(z.imag)] for z in first_fid[:4]],
            "data_norm": self.norm(d.data),
            "data_probe": self.probe(d.data),
            "affine": np.round(d.affine, 6).tolist(),
        }
        text = json.dumps(record, default=str).replace(str(PUBLIC_DATA) + "/", "")  # no local paths
        return json.loads(text)
