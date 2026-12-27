####################################################################################################
#                                         nibabel_image.py                                         #
####################################################################################################
#                                                                                                  #
# Authors: J. P. Merkofer (j.p.merkofer@tue.nl)                                                    #
#                                                                                                  #
# Created: 02/10/26                                                                                #
#                                                                                                  #
# Purpose: Reader for the image formats nibabel reads: NIfTI-1/2 (with a BIDS .json sidecar),      #
#          Analyze, MGH/MGZ, MINC 1/2, Philips PAR/REC and AFNI. The vendor header keeps the       #
#          format's whole header (and the sidecar).                                                #
#                                                                                                  #
####################################################################################################


#*************#
#   imports   #
#*************#
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import h5py
import nibabel as nib
import numpy as np
from nibabel.externals.netcdf import netcdf_file

# own
from miox.data import MRImage
from miox.meta.keys import KeyTable
from miox.meta.meta import Meta
from miox.readers.base import Reader, ReaderError
from miox.sniffing import Format, Sniff


#**************************************************************************************************#
#                                        NibabelImageReader                                        #
#**************************************************************************************************#
#                                                                                                  #
# One MRImage per file: nibabel's data (scaling applied; PAR/REC as display values) and affine.    #
# Standard keys: a BIDS sidecar's fields (renamed where MIOX has the same key: FlipAngle,          #
# MagneticFieldStrength, ImagingFrequency, ...), MGH times (ms) and flip angle (rad), PAR/REC      #
# general and per-image values (ms), the attributes the MINC standard defines for its patient,     #
# study and acquisition variables (times in s, frequency in Hz, enumerations as DICOM codes).      #
# Other MINC attributes and the AFNI attributes stay in the vendor header; MINC data get their     #
# spatial axes first, as nibabel builds the affine from those alone.                               #
#                                                                                                  #
#**************************************************************************************************#
class NibabelImageReader(Reader):
    FORMATS = (
        Format.NIFTI,
        Format.ANALYZE,
        Format.MGH,
        Format.MINC1,
        Format.MINC2,
        Format.PARREC,
        Format.AFNI,
    )
    PACKAGES = Reader.PACKAGES + ("nibabel",)
    HEADER_FILES = (".hdr", ".par", ".head")  # of formats split in header and data files
    BIDS_RENAMED = {  # BIDS sidecar field -> MIOX key, (scale)
        "FlipAngle": ("ExcitationFlipAngle", None),
        "MagneticFieldStrength": ("FieldStrength", None),
        "ImagingFrequency": ("SpectrometerFrequency", "list"),
        "ReceiveCoilName": ("RxCoil", None),
        "TransmitCoilName": ("TxCoil", None),
        "PatientSex": ("PatientSex", None),
    }
    MGH = {"tr": "RepetitionTime", "te": "EchoTime", "ti": "InversionTime"}  # ms
    POSITIONS = {"head": "H", "feet": "F", "first": "F", "supine": "S", "prone": "P",
                 "decubitus": "D", "right": "R", "left": "L"}
    PAR_DATE = re.compile(r"(\d{4})\.(\d\d)\.(\d\d) / (\d\d:\d\d:\d\d(?:\.\d{6})?)")  # exam_date
    MINC = {  # MINC variable/attribute: (MIOX key, type); times in s, weight in kg, height in m
        "patient/full_name": ("PatientName", str),
        "patient/identification": ("PatientID", str),
        "patient/birthdate": ("PatientDoB", str),
        "patient/age": ("PatientAge", float),
        "patient/weight": ("PatientWeight", float),
        "patient/size": ("PatientHeight", float),
        "study/study_id": ("StudyID", str),
        "study/manufacturer": ("Manufacturer", str),
        "study/device_model": ("ManufacturersModelName", str),
        "study/institution": ("InstitutionName", str),
        "study/department": ("InstitutionalDepartmentName", str),
        "study/station_id": ("StationName", str),
        "study/referring_physician": ("ReferringPhysicianName", str),
        "acquisition/protocol": ("ProtocolName", str),
        "acquisition/scanning_sequence": ("ScanningSequence", str),
        "acquisition/repetition_time": ("RepetitionTime", float),
        "acquisition/echo_time": ("EchoTime", float),
        "acquisition/inversion_time": ("InversionTime", float),
        "acquisition/num_averages": ("NumberOfAverages", int),
    }
    MINC_CODES = {  # MINC variable/attribute: (MIOX key, DICOM code of each MINC value)
        "patient/sex": ("PatientSex", {"male__": "M", "female": "F", "other_": "O"}),
        "study/modality": ("Modality", {"MRI__": "MR", "CT___": "CT", "PET__": "PT"}),
    }
    MINC_START = re.compile(r"(\d{4})(\d{2})(\d{2}) (\d{2})(\d{2})(\d{2}(?:\.\d+)?)")

    def read(self, sniff: Sniff) -> list[MRImage]:
        files = (sniff.path,) + sniff.companions
        path = next((f for f in files if f.suffix.lower() in self.HEADER_FILES), sniff.path)
        try:
            img = nib.load(path)
            data = np.asanyarray(img.dataobj)
        except FileNotFoundError as e:
            raise ReaderError(f"{path.name}: data file missing ({Path(e.filename).name})") from e
        except Exception as e:
            if not type(e).__module__.startswith("nibabel"):
                raise
            raise ReaderError(f"{path.name}: {e}") from e
        notes = []
        affine = getattr(img, "affine", None)
        if affine is None:
            affine = np.eye(4)
            notes.append("no spatial affine (e.g. CIFTI); identity used")
        color = data.dtype.names is not None  # RGB(A) samples stored as a structured type
        if color:
            data = np.stack([data[name] for name in data.dtype.names], axis=-1)
        dims = ("time",) if self._timed(img) else ("volume",) * max(data.ndim - 3 - color, 0)
        dims += ("rgb",) if color else ()
        if np.iscomplexobj(data) and data.ndim == 4 and data.shape[:3] == (1, 1, 1):
            notes.append("complex 1x1x1xN data look like spectroscopy, but the file has no "
                         "NIfTI-MRS extension or MRS sidecar")
        if sniff.format in (Format.MINC1, Format.MINC2):
            data, dims = self._minc_axes(img, data)
        values, vendor = self._header(sniff.format, img, files, notes)
        meta = Meta(vendor)
        for key, (value, field, source) in values.items():
            meta.set(key, value, source, field)
        name = path.name.removesuffix(".gz")
        name = name.rsplit(".", 1)[0] if "." in name else name
        return [MRImage(data, affine, meta, self.provenance(sniff, tuple(notes)), name, dims)]

    def _header(self, fmt: Format, img, files: tuple[Path, ...], notes: list[str]) -> tuple:
        """Standard values as {key: (value, vendor field, source)} and the vendor header."""
        if fmt in (Format.NIFTI, Format.ANALYZE):
            header = getattr(img, "nifti_header", img.header)  # CIFTI keeps it apart
            vendor = {"header": {k: self.plain(header[k]) for k in header.keys()}}
            extensions = getattr(header, "extensions", [])
            if extensions:
                vendor["extensions"] = [
                    {"code": int(e.get_code()), "size": int(e.get_sizeondisk())} for e in extensions
                ]
            sidecar = next((f for f in files if f.suffix.lower() == ".json"), None)
            values = {}
            if sidecar:
                try:
                    stated = json.loads(sidecar.read_text())
                except ValueError as e:
                    stated = None
                    notes.append(f"sidecar not read: {e}")
                if isinstance(stated, dict):
                    vendor["sidecar"] = stated
                    values = self.bids_values(stated)
                elif stated is not None:
                    notes.append(f"sidecar not read: {type(stated).__name__}, not an object")
            values.update(self.diffusion_values(img, files, vendor, notes))
            return values, vendor
        if fmt == Format.MGH:
            vendor = {"header": {k: self.plain(img.header[k]) for k in img.header.keys()}}
            return self._mgh(img.header), vendor
        if fmt == Format.PARREC:
            notes.append("PAR/REC values scaled as display values (nibabel's default)")
            return self._parrec(img.header)
        if fmt == Format.AFNI:
            return {}, {"header": self.plain(img.header.info)}
        header = self._minc(files[0], fmt)
        return self._minc_values(header, "" if fmt == Format.MINC1 else "info/"), {"header": header}

    def diffusion_values(self, img, files: tuple[Path, ...], vendor: dict,
                         notes: list[str]) -> dict:
        """B-values and gradient directions from .bval/.bvec files next to the image; the
        directions are turned into RAS world unit vectors. FSL gives them along the voxel axes of
        a left-handed (radiological) grid: with an affine of positive determinant the first
        component counts against the first voxel axis. Tables that do not fit the volumes are
        left out with a note."""
        bval = next((f for f in files if f.suffix.lower() == ".bval"), None)
        bvec = next((f for f in files if f.suffix.lower() == ".bvec"), None)
        if bval is None or bvec is None:
            return {}
        try:
            values = np.atleast_1d(np.loadtxt(bval, dtype=float))
            vectors = np.atleast_2d(np.loadtxt(bvec, dtype=float))
        except ValueError as e:
            notes.append(f"{bval.name} and {bvec.name} not read: {e}")
            return {}
        volumes = img.shape[3] if len(img.shape) > 3 else 1
        if values.size != volumes:
            notes.append(f"diffusion values left out: {values.size} b-values for {volumes} "
                         "volumes")
            return {}
        if vectors.shape != (3, volumes):
            notes.append(f"diffusion values left out: {bvec.name} holds {vectors.shape[0]} rows "
                         f"of {vectors.shape[1]}, not 3 of {volumes}")
            return {}
        vendor["bval"], vendor["bvec"] = values.tolist(), vectors.tolist()
        axes = img.affine[:3, :3] / np.linalg.norm(img.affine[:3, :3], axis=0)
        if np.linalg.det(axes) > 0:
            axes = axes * np.array([-1.0, 1.0, 1.0])
        world = axes @ vectors
        norms = np.linalg.norm(world, axis=0)
        world = np.where(norms > 0, world / np.where(norms > 0, norms, 1), 0.0)
        return {
            "DiffusionBValue": (values.tolist(), "bval", f"{bval.name}"),
            "DiffusionGradientOrientation": (
                world.T.round(6).tolist(),
                "bvec",
                f"{bvec.name}: voxel-axis vectors turned into RAS world vectors",
            ),
        }

    def bids_values(self, sidecar: dict) -> dict:
        """Sidecar fields that are standard keys, as {key: (value, vendor field, source)}."""
        keys = KeyTable()
        values = {}
        for field, value in sidecar.items():
            key, scale = self.BIDS_RENAMED.get(field, (field, None))
            if key not in keys:
                continue
            value = [value] if scale == "list" else value
            values[key] = (value, f"sidecar/{field}", f"BIDS sidecar: {field}")
        return values

    def _mgh(self, header) -> dict:
        values = {}
        for field, key in self.MGH.items():
            if float(header[field]) > 0:
                values[key] = (float(header[field]) * 1e-3, f"header/{field}", f"MGH {field} (ms)")
        if float(header["flip_angle"]) > 0:
            angle = float(np.degrees(header["flip_angle"]))
            values["ExcitationFlipAngle"] = (angle, "header/flip_angle", "MGH flip_angle (rad)")
        return values

    def _parrec(self, header) -> tuple[dict, dict]:
        info, defs = header.general_info, header.image_defs
        columns = {}
        for name in defs.dtype.names:
            unique = np.unique(defs[name], axis=0)
            columns[name] = self.plain(unique) if len(unique) <= 16 else f"<{len(unique)} values>"
        vendor = {"general_info": self.plain(info), "image_defs": columns}
        source = "PAR"
        values = {"Manufacturer": ("Philips", None, "PAR/REC is a Philips format")}

        def single(column: str, scale: float = 1.0) -> Any:
            unique = np.unique(defs[column]) * scale
            return float(unique[0]) if len(unique) == 1 else [float(v) for v in unique]

        tr = np.unique(info["repetition_time"]) * 1e-3
        values["RepetitionTime"] = (
            float(tr[0]) if len(tr) == 1 else [float(v) for v in tr],
            "general_info/repetition_time",
            f"{source}: repetition time (ms)",
        )
        for key, column, scale in (
            ("EchoTime", "echo_time", 1e-3),
            ("ExcitationFlipAngle", "image_flip_angle", 1.0),
            ("SliceThickness", "slice thickness", 1.0),
        ):
            values[key] = (single(column, scale), f"image_defs/{column}", f"{source}: {column}")
        if np.any(defs["Inversion delay"] > 0):
            values["InversionTime"] = (
                single("Inversion delay", 1e-3),
                "image_defs/Inversion delay",
                f"{source}: Inversion delay (ms)",
            )
        spacing = np.unique(defs["slice thickness"] + defs["slice gap"])
        if len(spacing) == 1:
            values["SpacingBetweenSlices"] = (
                float(spacing[0]),
                "image_defs/slice gap",
                f"{source}: slice thickness + slice gap",
            )
        gap = np.unique(defs["slice gap"])
        if len(gap) == 1:
            values["SliceGap"] = (float(gap[0]), "image_defs/slice gap", f"{source}: slice gap")
        averages = np.unique(defs["number of averages"])
        if len(averages) == 1 and averages[0] > 0:  # 0: not stated
            values["NumberOfAverages"] = (
                int(averages[0]),
                "image_defs/number of averages",
                f"{source}: number of averages",
            )
        for key, field in (("ProtocolName", "protocol_name"), ("SequenceName", "tech"),
                           ("PatientName", "patient_name"), ("StudyDescription", "exam_name")):
            if info.get(field):
                values[key] = (str(info[field]), f"general_info/{field}", f"{source}: {field}")
        date = self.PAR_DATE.match(str(info.get("exam_date", "")))
        if date:  # 2014.02.14 / 09:00:57, of the examination
            stamp = "{}-{}-{}T{}".format(*date.groups())
            values["StudyDateTime"] = (stamp, "general_info/exam_date", f"{source}: exam_date")
        for key, field, unit in (("ScanDuration", "scan_duration", "s"),
                                 ("WaterFatShift", "water_fat_shift", "pixels")):
            if info.get(field):  # 0: not stated
                text = f"{source}: {field} ({unit})"
                values[key] = (float(info[field]), f"general_info/{field}", text)
        mode = {"MS": "2D", "3D": "3D"}.get(str(info.get("scan_mode")))
        if mode:
            values["MRAcquisitionType"] = (mode, "general_info/scan_mode", f"{source}: scan_mode")
        position = self._position(str(info.get("patient_position", "")))
        if position:
            values["PatientPosition"] = (
                position,
                "general_info/patient_position",
                f"{source}: patient_position, written out (e.g. Head First Supine = HFS)",
            )
        return values, vendor

    def _position(self, text: str) -> str:
        """DICOM patient position code from the written form, e.g. Head First Supine -> HFS."""
        letters = [self.POSITIONS.get(word.lower()) for word in text.split()]
        return "" if not letters or None in letters else "".join(letters)

    def _minc(self, path: Path, fmt: Format) -> dict:
        """All MINC variable attributes, by variable."""
        if fmt == Format.MINC1:
            with netcdf_file(path, "r", mmap=False) as nc:
                return {
                    name: {k: self.plain(v) for k, v in var._attributes.items()}
                    for name, var in nc.variables.items()
                }
        header = {}
        with h5py.File(path, "r") as h:
            h["minc-2.0"].visititems(
                lambda name, node: header.__setitem__(
                    name, {k: self.plain(v) for k, v in node.attrs.items()}
                )
            )
        return header

    def _minc_values(self, header: dict, prefix: str) -> dict:
        """Standard values of the patient, study and acquisition attributes (MINC 2 keeps these
        variables under info/); empty text and numbers that are not positive state nothing."""
        values = {}

        def stated(path: str) -> tuple[Any, str]:
            variable, attribute = path.split("/")
            value = header.get(prefix + variable, {}).get(attribute)
            return value.strip() if isinstance(value, str) else value, f"header/{prefix}{path}"

        for path, (key, kind) in self.MINC.items():
            value, field = stated(path)
            if isinstance(value, str):
                if value and (kind is str or key == "PatientAge"):  # an age as text: 034Y
                    values[key] = (value, field, f"MINC {path}")
            elif kind is not str and type(value) in (int, float) and 0 < value == kind(value):
                values[key] = (kind(value), field, f"MINC {path}")
        for path, (key, codes) in self.MINC_CODES.items():
            value, field = stated(path)
            if isinstance(value, str) and value in codes:
                values[key] = (codes[value], field, f"MINC {path}: {value}")
        value, field = stated("study/start_time")
        start = self.MINC_START.fullmatch(value) if isinstance(value, str) else None
        if start:
            stamp = "{}-{}-{}T{}:{}:{}".format(*start.groups())
            values["StudyDateTime"] = (stamp, field, "MINC study/start_time")
        value, field = stated("acquisition/imaging_frequency")
        if type(value) in (int, float) and value > 0:
            source = "MINC acquisition/imaging_frequency (Hz)"
            values["SpectrometerFrequency"] = ([value / 1e6], field, source)
        return values

    @staticmethod
    def _minc_axes(img, data: np.ndarray) -> tuple[np.ndarray, tuple[str, ...]]:
        """Spatial axes first, in file order (as nibabel's affine), then the others."""
        names = list(img.dataobj.minc_file._dim_names)
        spatial = [i for i, n in enumerate(names) if n.endswith("space")]
        other = [i for i, n in enumerate(names) if not n.endswith("space")]
        return np.transpose(data, spatial + other), tuple(names[i] for i in other)

    @staticmethod
    def _timed(img) -> bool:
        """A 4D NIfTI whose fourth dimension has time units."""
        header = img.header
        if len(img.shape) != 4 or not hasattr(header, "get_xyzt_units"):
            return False
        return header.get_xyzt_units()[1] not in ("unknown", None)
