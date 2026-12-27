####################################################################################################
#                                          dicom_image.py                                          #
####################################################################################################
#                                                                                                  #
# Authors: J. P. Merkofer (j.p.merkofer@tue.nl)                                                    #
#                                                                                                  #
# Created: 02/10/26                                                                                #
#                                                                                                  #
# Purpose: Reader for DICOM MR images: classic files (one slice each, or a Siemens mosaic) and     #
#          enhanced multi-frame files, from one file or a folder of them. The vendor header is the #
#          first file's header (CSA headers and Siemens protocol included).                        #
#                                                                                                  #
####################################################################################################


#*************#
#   imports   #
#*************#
from __future__ import annotations

import dataclasses
import math
import struct
import warnings
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pydicom

with warnings.catch_warnings():  # nibabel.nicom warns on import that it is experimental
    warnings.simplefilter("ignore", UserWarning)
    from nibabel.nicom import csareader

# own
from miox.data import MRImage
from miox.meta.meta import Meta
from miox.readers.base import Reader, ReaderError
from miox.readers.dicom_derived import DerivedKeys, Tag, find_tag, seconds_of_day
from miox.readers.dicom_mrs import DicomMrsReader
from miox.sniffing import Format, Sniff, open_dicom, read_dicom


#**************************************************************************************************#
#                                              Frame                                               #
#**************************************************************************************************#
#                                                                                                  #
# One 2D image: a classic file, a tile set of a mosaic file, or one frame of an enhanced file,     #
# with what assembly needs. ``order`` sorts the frames of one slice position in time; ``time`` is  #
# the acquisition time of day in seconds, ``after_start`` Siemens XA's time since the volume began.#
#                                                                                                  #
#**************************************************************************************************#
@dataclass
class Frame:
    ds: pydicom.Dataset
    path: Path
    index: int | None  # frame of an enhanced file
    position: np.ndarray  # ImagePositionPatient, mm (LPS)
    orientation: np.ndarray  # ImageOrientationPatient, 6 values
    spacing: tuple[float, float]  # PixelSpacing: row spacing, column spacing
    thickness: float
    echo: float | None  # echo time, ms
    kind: tuple[str, ...]  # image type from its third value on (M, P, FIELD_MAP, ...)
    order: tuple
    group: tuple = field(default=())
    time: float | None = None
    after_start: float | None = None


#**************************************************************************************************#
#                                         DicomImageReader                                         #
#**************************************************************************************************#
#                                                                                                  #
# Frames are grouped into images by series, echo time, image type (from its third value: M, P,     #
# FIELD_MAP, ...), orientation and matrix size, as dcm2niix splits them; frames at one slice depth #
# but another in-plane position (side-by-side stacks) make images of their own. Each image's       #
# slices are sorted along the slice normal and its volumes, per position, by acquisition number,   #
# temporal position, time and instance number; uneven or missing slice positions are noted, and a  #
# last volume that stops part way is dropped with a note. Data are indexed (column, row, slice,    #
# volume); the affine is the DICOM one (row and column cosines times the pixel spacing, the step   #
# between the first and last slice, the first position) with x and y negated for RAS. Values are   #
# rescaled (slope, intercept); Philips values as floating point, (stored * slope + intercept) /    #
# (slope * private MRScaleSlope), as dcm2niix writes them; each file with its own factors (noted   #
# where Philips classic files differ). Siemens mosaics are cut into their                          #
# NumberOfImagesInMosaic tiles; the first tile's position is corrected from the mosaic's corner    #
# and the slice direction is the CSA SliceNormalVector. Enhanced files are read frame by frame     #
# from their functional groups (private sequences, which repeat classic tags, are skipped). UIH    #
# grids (NumberOfImagesInGrid, one private item per slice with its position and time) are cut the  #
# same way, ceil(sqrt(n)) columns and as many rows as needed. GE field-map series hold the field   #
# map in Hz as their first volume (one instance per slice location) and the magnitude as the       #
# second; they become two images. A Philips diffusion series carries its derived isotropic (ADC)   #
# volume among the frames; it becomes an image of its own. Colour images (RGB) keep their samples  #
# as a last dimension.                                                                             #
# Multi-valued text is joined with a backslash, as DICOM writes it; COLUMN (enhanced DICOM) is     #
# written COL. Checked against dcm2niix: data in world space and every key both state, on the      #
# dcm_qa sets. An image that cannot be read (e.g. pixel data no installed decoder reads) is named  #
# in the notes of the others. The derived keys (matrix, acceleration, readout and slice timing,    #
# phase-encoding direction, vendor fields) are DerivedKeys' work.                                  #
#                                                                                                  #
#**************************************************************************************************#
class DicomImageReader(Reader):
    FORMATS = (Format.DICOM_IMAGE,)
    PACKAGES = Reader.PACKAGES + ("pydicom",)
    SOURCE = "DICOM"
    LPS_TO_RAS = np.diag([-1.0, -1.0, 1.0, 1.0])
    PHILIPS_SCALE = DerivedKeys.PHILIPS_SCALE_SLOPE  # MRScaleSlope
    KIND_SUFFIXES = (
        ({"ADC"}, "_ADC"),
        ({"P", "PHASE"}, "_ph"),
        ({"FIELDMAPHZ"}, "_fieldmaphz"),
        ({"FIELD_MAP", "B0 MAP", "B0"}, "_fieldmap"),
        ({"R", "REAL"}, "_real"),
        ({"I", "IMAGINARY"}, "_imaginary"),
    )
    UIH_GRID_COUNT = DerivedKeys.UIH_GRID_COUNT
    UIH_GRID_ITEMS = DerivedKeys.UIH_GRID_ITEMS
    GE_PULSE_SEQUENCE = DerivedKeys.GE_PULSE_SEQUENCE
    GE_INTERNAL_SEQUENCE = DerivedKeys.GE_INTERNAL_SEQUENCE
    GE_LOCATIONS = DerivedKeys.GE_LOCATIONS
    GE_GROUP_DELAY = DerivedKeys.GE_GROUP_DELAY  # epiRT delay between volumes, s
    PHILIPS_B_VALUE = DerivedKeys.PHILIPS_B_VALUE
    PHILIPS_GRADIENT = DerivedKeys.PHILIPS_GRADIENT  # RL, AP, FH
    MS = 1e-3
    KEYS = {  # standard key: (DICOM keyword, scale or None)
        "Modality": ("Modality", None),
        "Manufacturer": ("Manufacturer", None),
        "ManufacturersModelName": ("ManufacturerModelName", None),
        "DeviceSerialNumber": ("DeviceSerialNumber", None),
        "StationName": ("StationName", None),
        "SoftwareVersions": ("SoftwareVersions", None),
        "InstitutionName": ("InstitutionName", None),
        "InstitutionAddress": ("InstitutionAddress", None),
        "InstitutionalDepartmentName": ("InstitutionalDepartmentName", None),
        "StudyDescription": ("StudyDescription", None),
        "ProcedureStepDescription": ("PerformedProcedureStepDescription", None),
        "SeriesDescription": ("SeriesDescription", None),
        "ProtocolName": ("ProtocolName", None),
        "SeriesNumber": ("SeriesNumber", None),
        "AcquisitionNumber": ("AcquisitionNumber", None),
        "ImageType": ("ImageType", None),
        "BodyPart": ("BodyPartExamined", None),
        "PatientPosition": ("PatientPosition", None),
        "SequenceName": ("SequenceName", None),
        "ScanningSequence": ("ScanningSequence", None),
        "SequenceVariant": ("SequenceVariant", None),
        "ScanOptions": ("ScanOptions", None),
        "MRAcquisitionType": ("MRAcquisitionType", None),
        "RepetitionTime": ("RepetitionTime", MS),
        "InversionTime": ("InversionTime", MS),
        "ExcitationFlipAngle": ("FlipAngle", None),
        "FieldStrength": ("MagneticFieldStrength", None),
        "SliceThickness": ("SliceThickness", None),
        "SpacingBetweenSlices": ("SpacingBetweenSlices", None),
        "PixelBandwidth": ("PixelBandwidth", None),
        "EchoTrainLength": ("EchoTrainLength", None),
        "PercentPhaseFOV": ("PercentPhaseFieldOfView", None),
        "PercentSampling": ("PercentSampling", None),
        "InPlanePhaseEncodingDirectionDICOM": ("InPlanePhaseEncodingDirection", None),
        "PatientName": ("PatientName", None),
        "PatientID": ("PatientID", None),
        "PatientSex": ("PatientSex", None),
        "PatientWeight": ("PatientWeight", None),
        "PatientDoB": ("PatientBirthDate", None),
        "SeriesInstanceUID": ("SeriesInstanceUID", None),
        "OperatorsName": ("OperatorsName", None),
        "StudyInstanceUID": ("StudyInstanceUID", None),
        "StudyID": ("StudyID", None),
        "FrameOfReferenceUID": ("FrameOfReferenceUID", None),
        "AccessionNumber": ("AccessionNumber", None),
        "ReferringPhysicianName": ("ReferringPhysicianName", None),
        "PatientAge": ("PatientAge", None),
        "PerformingPhysicianName": ("PerformingPhysicianName", None),
    }

    def read(self, sniff: Sniff) -> list[MRImage]:
        paths = self._files(sniff)
        frames, legacy, seen, duplicates = [], {}, set(), 0
        for path in paths:
            ds = read_dicom(path)
            if "PixelData" not in ds:
                continue
            legacy |= dict.fromkeys(self._legacy(ds))
            uid = str(ds.get("SOPInstanceUID") or "")
            own = self._frames(ds, path)
            new = [f for f in own if not uid or (uid, f.index) not in seen]  # a copied file
            duplicates += len(new) < len(own)
            seen.update((uid, f.index) for f in new)
            frames += new
        skipped = (f"{duplicates} duplicate instances skipped",) if duplicates else ()
        if not frames:
            raise ReaderError(f"{sniff.path.name}: no DICOM image data")
        groups = defaultdict(list)
        for frame in frames:
            groups[frame.group].append(frame)
        stacks = {}
        for key, held in groups.items():
            split = self._stacks(held)
            for n, stack in enumerate(split):
                note = (f"stack {n + 1} of {len(split)} at the same slice positions, split by "
                        "in-plane position",) if len(split) > 1 else ()
                stacks[key + ((n,) if n else ())] = stack, note
        names = self._names(list(stacks))
        images, failed = [], []
        for (group, note), name in zip(stacks.values(), names, strict=True):
            try:
                images.append(self._image(sniff, group, name, note))
            except ReaderError as e:
                failed.append(f"image {name} not read: {e}")
        if not images:
            raise ReaderError("; ".join(failed))
        for image in images:
            image.provenance = dataclasses.replace(
                image.provenance,
                notes=image.provenance.notes + tuple(legacy) + skipped + tuple(failed),
            )
        return images

    @staticmethod
    def _legacy(ds: pydicom.Dataset) -> list[str]:
        """What files before DICOM 3.0 (ACR-NEMA) or with out-of-standard values lack, filled in
        as GDCM reads them (checked against GDCM's checksums of the decoded pixels): the transfer
        syntax from the encoding read, MONOCHROME2 for a missing or plain "MONOCHROME" photometric
        interpretation, one sample per pixel, unsigned pixels, and 12-bit pixels packed two in
        three bytes unpacked to 16 bits. A missing orientation, position or pixel spacing (ACR-NEMA
        has none in DICOM's patient frame) becomes identity, the origin and 1 mm, with a note."""
        notes = []
        meta = getattr(ds, "file_meta", None) or pydicom.dataset.FileMetaDataset()
        if "TransferSyntaxUID" not in meta:
            implicit, little = ds.original_encoding
            meta.TransferSyntaxUID = (
                pydicom.uid.ImplicitVRLittleEndian if implicit and little
                else pydicom.uid.ExplicitVRLittleEndian if little
                else pydicom.uid.ExplicitVRBigEndian)
            ds.file_meta = meta
            notes.append(f"no transfer syntax (no file meta): {meta.TransferSyntaxUID.name}, "
                         "as encoded")
        if str(ds.get("PhotometricInterpretation", "")) in ("", "MONOCHROME"):
            stated = ds.get("PhotometricInterpretation")
            ds.PhotometricInterpretation = "MONOCHROME2"
            notes.append(f"photometric interpretation {stated or 'missing'}: MONOCHROME2")
        if "SamplesPerPixel" not in ds:
            ds.SamplesPerPixel = 1
            notes.append("samples per pixel missing: 1")
        if "PixelRepresentation" not in ds:
            ds.PixelRepresentation = 0
            notes.append("pixel representation missing: unsigned")
        frames = (range(int(ds.NumberOfFrames)) if "PerFrameFunctionalGroupsSequence" in ds
                  else (None,))  # an enhanced file states its geometry frame by frame
        defaults = (("ImageOrientationPatient", [1.0, 0.0, 0.0, 0.0, 1.0, 0.0], "identity"),
                    ("ImagePositionPatient", [0.0, 0.0, 0.0], "the origin"),
                    ("PixelSpacing", [1.0, 1.0], "1 mm"))
        for keyword, value, said in defaults:
            if any(DicomImageReader._value(ds, keyword, index) in (None, "")
                   for index in frames):
                setattr(ds, keyword, value)  # where the frames' groups state none
                notes.append(f"{keyword} missing: {said}; the position in the patient is "
                             "not known")
        if ds.get("BitsAllocated") == 12:
            packed = np.frombuffer(ds.PixelData, np.uint8)
            triples = packed[:len(packed) // 3 * 3].reshape(-1, 3).astype(np.uint16)
            pixels = np.empty(2 * len(triples), np.uint16)
            pixels[0::2] = triples[:, 0] | ((triples[:, 1] & 0x0F) << 8)
            pixels[1::2] = (triples[:, 1] >> 4) | (triples[:, 2] << 4)
            ds.PixelData, ds.BitsAllocated = pixels.astype("<u2").tobytes(), 16
            notes.append("12-bit pixels packed two in three bytes: unpacked to 16 bits")
        return notes

    # --- frames ----------------------------------------------------------------------------------

    def _frames(self, ds: pydicom.Dataset, path: Path) -> list[Frame]:
        if "PerFrameFunctionalGroupsSequence" in ds or int(ds.get("NumberOfFrames") or 1) > 1:
            return [self._frame(ds, path, i) for i in range(int(ds.NumberOfFrames))]
        return [self._frame(ds, path, None)]  # a classic multi-frame file repeats its geometry

    def _frame(self, ds: pydicom.Dataset, path: Path, index: int | None) -> Frame:
        orientation = np.asarray(self._value(ds, "ImageOrientationPatient", index), float)
        position = np.asarray(self._value(ds, "ImagePositionPatient", index), float)
        spacing = tuple(float(v) for v in self._value(ds, "PixelSpacing", index))
        thickness = float(self._value(ds, "SliceThickness", index) or 0)
        echo = self._value(ds, "EffectiveEchoTime", index)
        echo = self._value(ds, "EchoTime", index) if echo is None else echo
        echo = None if echo is None else float(echo)
        image_type = self._value(ds, "FrameType", index) or ds.get("ImageType") or []
        kind = tuple(str(v).upper() for v in list(image_type)[2:])
        if self._ge_fieldmap_hz(ds):
            kind += ("FIELDMAPHZ",)
        if self._philips_derived(ds, index):
            kind += ("ADC",)
        temporal = self._value(ds, "TemporalPositionIndex", index)
        order = (
            int(ds.get("AcquisitionNumber") or 0),
            self._dimension_indices(ds, index),
            int(temporal or 0),
            str(ds.get("AcquisitionTime") or ""),
            int(ds.get("InstanceNumber") or 0),
            index or 0,
        )
        group = (
            str(ds.get("SeriesInstanceUID")),
            int(ds.get("SeriesNumber") or 0),
            None if echo is None else round(echo, 3),
            kind,
            tuple(np.round(orientation, 4)),
            (int(ds.Rows), int(ds.Columns)),
            tuple(np.round(spacing, 4)),
        )
        time = self._value(ds, "FrameAcquisitionDateTime", index) if index is not None else None
        time = (seconds_of_day(time, date_time=True) if time
                else seconds_of_day(ds.get("AcquisitionTime", "")))
        after_start = find_tag(ds, index, DerivedKeys.SIEMENS_TIME_AFTER_START)
        after_start = None if after_start in (None, "") else float(after_start)
        return Frame(ds, path, index, position, orientation, spacing, thickness, echo, kind,
                     order, group, time, after_start)

    def _dimension_indices(self, ds: pydicom.Dataset, index: int | None) -> tuple[int, ...]:
        """An enhanced frame's DimensionIndexValues without the in-stack position, ordering its
        volume among the file's dimensions (gradient, b-value, dynamic, ...). The last dimension
        counts most unless the in-stack position is the last one (Philips lists the slice before
        the volume dimensions, Canon after them)."""
        if index is None:
            return ()
        values = self._value(ds, "DimensionIndexValues", index)
        if values is None:
            return ()
        sequence = ds.get("DimensionIndexSequence", [])
        pointers = [item.get("DimensionIndexPointer") for item in sequence]
        in_stack = pydicom.tag.Tag(0x0020, 0x9057)
        pairs = zip(values, pointers, strict=False)
        indices = [int(v) for v, pointer in pairs if pointer != in_stack]
        if not indices:
            return tuple(int(v) for v in values)
        if in_stack in pointers and pointers.index(in_stack) < len(pointers) - 1:
            indices.reverse()
        return tuple(indices)

    def _ge_fieldmap_hz(self, ds: pydicom.Dataset) -> bool:
        """A GE B0-map file of the first volume: the field map in Hz, the magnitude follows."""
        if "GE" not in str(ds.get("Manufacturer", "")).upper():
            return False
        sequence = str(self._private(ds, self.GE_PULSE_SEQUENCE) or "").lower()
        internal = str(self._private(ds, self.GE_INTERNAL_SEQUENCE) or "")
        if "b0map" not in sequence and internal != "B0map":
            return False
        locations = self._private(ds, self.GE_LOCATIONS)
        return locations is not None and int(ds.get("InstanceNumber") or 0) <= int(locations)

    def _philips_derived(self, ds: pydicom.Dataset, index: int | None) -> bool:
        """A Philips diffusion frame computed from the others (isotropic / ADC): declared so,
        or a b-value without a gradient direction."""
        if "philips" not in str(ds.get("Manufacturer", "")).lower():
            return False
        if str(self._value(ds, "DiffusionDirectionality", index) or "").upper() == "ISOTROPIC":
            return True
        b_value = self._value(ds, "DiffusionBValue", index)
        b_value = self._private(ds, self.PHILIPS_B_VALUE) if b_value is None else b_value
        gradient = [self._private(ds, tag) for tag in self.PHILIPS_GRADIENT]
        if not b_value or any(g is None for g in gradient):
            return False
        return float(b_value) > 0 and not any(float(g) for g in gradient)

    @staticmethod
    def _private(ds: pydicom.Dataset, tag: Tag) -> Any:
        return find_tag(ds, None, tag)

    @staticmethod
    def _value(ds: pydicom.Dataset, keyword: str, index: int | None) -> Any:
        """A value from the frame's functional groups, the shared ones, else the dataset; private
        sequences (e.g. Philips (2005,140F), which repeats classic tags) are not searched."""
        sequences = []
        if index is not None and "PerFrameFunctionalGroupsSequence" in ds:
            sequences.append(ds.PerFrameFunctionalGroupsSequence[index])
        if "SharedFunctionalGroupsSequence" in ds:
            sequences.append(ds.SharedFunctionalGroupsSequence[0])
        for item in sequences:
            for element in item:
                if element.tag.is_private or element.VR != "SQ" or not element.value:
                    continue
                if keyword in element.value[0]:
                    return element.value[0].get(keyword)
        return ds.get(keyword)

    # --- assembly --------------------------------------------------------------------------------

    def _stacks(self, frames: list[Frame]) -> list[list[Frame]]:
        """The frames split by in-plane position (side-by-side stacks) where one slice depth holds
        frames at more than one; otherwise all of them as one stack. In-plane positions closer
        than half a pixel count as one."""
        first = frames[0]
        if self._is_mosaic(first.ds) or self._uih_grid(first.ds):
            return [frames]
        row, column = first.orientation[:3], first.orientation[3:]
        normal = np.cross(row, column)
        tolerance = min(first.spacing) / 2
        planes = list(zip(*(self._clusters([float(f.position @ axis) for f in frames], tolerance)
                            for axis in (row, column)), strict=True))
        depths = defaultdict(set)
        for frame, plane in zip(frames, planes, strict=True):
            depths[round(float(frame.position @ normal), 3)].add(plane)
        if all(len(held) == 1 for held in depths.values()):
            return [frames]
        stacks = defaultdict(list)
        for frame, plane in zip(frames, planes, strict=True):
            stacks[plane].append(frame)
        return [stacks[plane] for plane in sorted(stacks)]

    @staticmethod
    def _clusters(values: list[float], tolerance: float) -> list[int]:
        """Each value's cluster, counted upwards; values within the tolerance of their neighbour
        share one."""
        ordered = sorted(range(len(values)), key=values.__getitem__)
        labels, label = [0] * len(values), 0
        for previous, i in zip(ordered, ordered[1:], strict=False):
            label += values[i] - values[previous] > tolerance
            labels[i] = label
        return labels

    def _image(self, sniff: Sniff, frames: list[Frame], name: str,
               notes: tuple[str, ...] = ()) -> MRImage:
        first = frames[0]
        notes = list(notes)
        slice_times = None
        if self._is_mosaic(first.ds) or self._uih_grid(first.ds):
            data, affine, grid, slice_times = self._mosaic(frames, notes)
        else:
            data, affine, grid = self._volume(frames, notes)
        color = int(first.ds.get("SamplesPerPixel", 1)) == 3
        header = DicomMrsReader().header(first.path)
        meta = Meta(header)
        for key, (keyword, scale) in self.KEYS.items():
            value = self._value(first.ds, keyword, first.index)
            if value in (None, ""):
                continue
            if key == "InversionTime" and not np.any(np.asarray(value, dtype=float)):  # none
                continue
            value = self.plain(DicomMrsReader()._value(value))
            if isinstance(value, list) and key != "ImageType":  # DICOM multi-value
                value = "\\".join(str(v) for v in value)
            if scale is not None:
                value = float(value) * scale
            source = f"{self.SOURCE}: {keyword}"
            if key == "InPlanePhaseEncodingDirectionDICOM" and value == "COLUMN":
                value, source = "COL", f"{source}; COLUMN (enhanced DICOM) written as COL"
            meta.set(key, value, source, f"dicom/{keyword}")
        if first.echo is not None:
            source = f"{self.SOURCE}: echo time (ms)"
            meta.set("EchoTime", first.echo * self.MS, source, "dicom/EchoTime")
        frequency = self._value(first.ds, "ImagingFrequency", first.index)
        if frequency:
            source = f"{self.SOURCE}: ImagingFrequency"
            meta.set("SpectrometerFrequency", [float(frequency)], source, "dicom/ImagingFrequency")
        meta.set("ImageOrientationPatientDICOM", [float(v) for v in first.orientation],
                 f"{self.SOURCE}: ImageOrientationPatient", "dicom/ImageOrientationPatient")
        delay = self._private(first.ds, self.GE_GROUP_DELAY) if "RepetitionTime" in meta else None
        if delay and float(delay) > 0:
            value = meta["RepetitionTime"] + float(delay)
            source = f"{self.SOURCE}: RepetitionTime + (0043,107C) delay between volumes"
            meta.set("RepetitionTime", value, source, "dicom/RepetitionTime")
        if "FIELDMAPHZ" in first.kind:
            meta.set("Units", "Hz", "GE B0 map: first volume is the field map in Hz")
        DerivedKeys(first, grid, header, data.shape, slice_times).apply(meta)
        dims = ("volume",) if data.ndim == 4 + color else ()
        dims += ("rgb",) if color else ()
        provenance = self.provenance(sniff, tuple(notes))
        image = MRImage(data, affine, meta, provenance, name, dims)
        DicomMrsReader._date_time(image, "Study")
        fields = meta.vendor_fields()
        for key in ("SliceDistanceFactor", "ReceiverGainSetting"):  # Siemens protocol
            names, kind = DicomMrsReader.HEADER_KEYS[key]
            for name in names:
                if type(fields.get(name)) in (int, float):
                    meta.set(key, kind(fields[name]), f"{self.SOURCE}: {name}", name)
                    break
        return image

    def _volume(
        self, frames: list[Frame], notes: list[str]
    ) -> tuple[np.ndarray, np.ndarray, list[list[Frame]]]:
        """Data, affine and the frames by slice and volume."""
        first = frames[0]
        row, column = first.orientation[:3], first.orientation[3:]
        normal = np.cross(row, column)
        positions = defaultdict(list)
        for frame in frames:
            positions[round(float(frame.position @ normal), 3)].append(frame)
        keys = sorted(positions)
        volumes = {len(v) for v in positions.values()}
        nvol = max(volumes)
        if len(volumes) != 1:  # volume v: the v-th frame in time at each position
            if not self._drop_partial_volume(positions, nvol, notes):
                counts = [sum(len(held) > v for held in positions.values()) for v in range(nvol)]
                raise ReaderError("; ".join(f"volume {v + 1} has {k} of {len(keys)} slices"
                                            for v, k in enumerate(counts) if k < len(keys)))
            nvol -= 1
        steps = np.diff(keys)
        if len(steps) > 1:
            median = float(np.median(steps))
            tolerance = max(0.01 * abs(median), 0.01)
            if np.any(np.abs(steps - median) > tolerance):
                notes.append(f"uneven slice positions: steps {steps.min():g} to {steps.max():g} "
                             "mm; mean spacing used")
                smallest = float(steps.min())
                multiples = np.round(steps / max(smallest, tolerance))
                if smallest > tolerance and np.all(
                        np.abs(steps - multiples * smallest) <= tolerance):
                    missing = int(np.sum(multiples - 1))
                    notes.append(f"missing slices? {missing} position(s) of the {smallest:g} mm "
                                 "grid hold no slice")
        rows, columns = int(first.ds.Rows), int(first.ds.Columns)
        self._note_scale_factors(frames, notes)
        first_pixels = self._pixels(first)
        shape = (columns, rows, len(keys), nvol) + first_pixels.shape[2:]
        data = np.empty(shape, dtype=first_pixels.dtype)
        grid = []
        for k, key in enumerate(keys):
            column = sorted(positions[key], key=lambda f: f.order)
            grid.append(column)
            for v, frame in enumerate(column):
                data[:, :, k, v] = self._pixels(frame).swapaxes(0, 1)
        if len(keys) > 1:
            last = positions[keys[-1]][0].position
            step = (last - positions[keys[0]][0].position) / (len(keys) - 1)
        else:
            step = normal * (float(first.ds.get("SpacingBetweenSlices") or first.thickness or 1))
        affine = self._affine(first, positions[keys[0]][0].position, step)
        return self._narrow(data[:, :, :, 0] if nvol == 1 else data), affine, grid

    @staticmethod
    def _drop_partial_volume(positions: dict[float, list[Frame]], nvol: int,
                             notes: list[str]) -> bool:
        """A last volume that stops part way (every position holds nvol or nvol - 1 frames, and
        the nvol-th frames come after all others): its frames are dropped from ``positions``,
        with a note. False where the frames do not fit that pattern."""
        ordered = {key: sorted(held, key=lambda f: f.order) for key, held in positions.items()}
        if nvol < 2 or {len(held) for held in ordered.values()} != {nvol - 1, nvol}:
            return False
        kept = [f.order for held in ordered.values() for f in held[:nvol - 1]]
        extra = [held[-1].order for held in ordered.values() if len(held) == nvol]
        if max(kept) >= min(extra):
            return False
        for key, held in ordered.items():
            positions[key] = held[:nvol - 1]
        notes.append(f"last volume incomplete ({len(extra)} of {len(ordered)} slices): its "
                     f"{len(extra)} frame(s) dropped, {nvol - 1} complete volume(s) kept")
        return True

    def _mosaic(
        self, frames: list[Frame], notes: list[str]
    ) -> tuple[np.ndarray, np.ndarray, list[list[Frame]], list[float] | None]:
        """A Siemens mosaic or a UIH grid: tiles cut row by row into slices. Returns data,
        affine, the frames by slice and volume (every slice has the same frames) and, for UIH
        grids, each slice's acquisition time of day."""
        first = frames[0]
        slice_times = None
        if self._uih_grid(first.ds):
            count, ncol, nrow, position, step = self._uih_geometry(first)
            items = self._private(first.ds, self.UIH_GRID_ITEMS)
            times = [seconds_of_day(item.get("AcquisitionTime", "")) for item in items]
            slice_times = None if any(t is None for t in times) else times
            notes.append(f"UIH grid of {count} slices")
        else:
            count, ncol, nrow, position, step = self._siemens_geometry(first)
            notes.append(f"Siemens mosaic of {count} slices")
        rows, columns = int(first.ds.Rows) // nrow, int(first.ds.Columns) // ncol
        volumes = []
        ordered = sorted(frames, key=lambda f: f.order)
        for frame in ordered:
            mosaic = self._pixels(frame)
            slices = [
                mosaic[(k // ncol) * rows : (k // ncol + 1) * rows,
                       (k % ncol) * columns : (k % ncol + 1) * columns].swapaxes(0, 1)
                for k in range(count)
            ]
            volumes.append(np.stack(slices, axis=2))
        data = np.stack(volumes, axis=3)
        affine = self._affine(first, position, step)
        data = self._narrow(data[:, :, :, 0] if data.shape[3] == 1 else data)
        return data, affine, [ordered] * count, slice_times

    def _siemens_geometry(self, first: Frame) -> tuple[int, int, int, np.ndarray, np.ndarray]:
        """Slice count, grid columns and rows, position of the first slice (the mosaic's
        position is that of the large mosaic frame) and the step between slices."""
        try:
            csa = csareader.get_csa_header(first.ds, "image")
        except (csareader.CSAError, struct.error) as e:
            raise ReaderError(f"{first.path.name}: Siemens mosaic whose CSA image header is not "
                              f"read ({e}): the tiles cannot be cut") from e
        if csa is None:
            raise ReaderError(f"{first.path.name}: Siemens mosaic without CSA image header: the "
                              "tiles cannot be cut")
        csa = csa["tags"]
        absent = [name for name in ("NumberOfImagesInMosaic", "SliceNormalVector")
                  if not csa.get(name, {}).get("items")]
        if absent:
            raise ReaderError(f"{first.path.name}: Siemens mosaic whose CSA image header lacks "
                              f"{' and '.join(absent)}: the tiles cannot be cut")
        count = int(csa["NumberOfImagesInMosaic"]["items"][0])
        tiles = math.ceil(math.sqrt(count))
        rows, columns = int(first.ds.Rows) // tiles, int(first.ds.Columns) // tiles
        row, column = first.orientation[:3], first.orientation[3:]
        row_spacing, column_spacing = first.spacing
        corner = (
            first.position
            + row * column_spacing * (int(first.ds.Columns) - columns) / 2
            + column * row_spacing * (int(first.ds.Rows) - rows) / 2
        )
        normal = np.asarray(csa["SliceNormalVector"]["items"], float)
        spacing = float(first.ds.get("SpacingBetweenSlices") or first.thickness)
        return count, tiles, tiles, corner, normal * spacing

    def _uih_geometry(self, first: Frame) -> tuple[int, int, int, np.ndarray, np.ndarray]:
        """As ``_siemens_geometry`` for a UIH grid, whose private items give each slice's
        position."""
        count = int(float(self._private(first.ds, self.UIH_GRID_COUNT)))
        ncol = math.ceil(math.sqrt(count))
        nrow = math.ceil(count / ncol)
        items = self._private(first.ds, self.UIH_GRID_ITEMS)
        positions = [np.asarray(item.ImagePositionPatient, float) for item in items]
        if len(positions) > 1:
            step = (positions[-1] - positions[0]) / (len(positions) - 1)
        else:
            row, column = first.orientation[:3], first.orientation[3:]
            spacing = float(first.ds.get("SpacingBetweenSlices") or first.thickness or 1)
            step = np.cross(row, column) * spacing
        return count, ncol, nrow, positions[0], step

    def _uih_grid(self, ds: pydicom.Dataset) -> bool:
        count = self._private(ds, self.UIH_GRID_COUNT)
        items = self._private(ds, self.UIH_GRID_ITEMS)
        return count is not None and float(count) > 1 and items is not None

    def _affine(self, first: Frame, position: np.ndarray, step: np.ndarray) -> np.ndarray:
        row_spacing, column_spacing = first.spacing
        lps = np.eye(4)
        lps[:3, 0] = first.orientation[:3] * column_spacing
        lps[:3, 1] = first.orientation[3:] * row_spacing
        lps[:3, 2] = step
        lps[:3, 3] = position
        return self.LPS_TO_RAS @ lps

    def _note_scale_factors(self, frames: list[Frame], notes: list[str]) -> None:
        """A note where Philips classic files state different scale factors (rescale slope and
        intercept, MRScaleSlope); each file's own are applied."""
        first = frames[0]
        if ("philips" not in str(first.ds.get("Manufacturer", "")).lower()
                or "PerFrameFunctionalGroupsSequence" in first.ds):
            return
        factors = {(self._value(f.ds, "RescaleSlope", f.index),
                    self._value(f.ds, "RescaleIntercept", f.index), self._philips_scale(f))
                   for f in frames}
        if len(factors) > 1:
            notes.append(f"scale factors (RescaleSlope, RescaleIntercept, MRScaleSlope) differ "
                         f"between files ({len(factors)} sets): each file's own applied")

    def _pixels(self, frame: Frame) -> np.ndarray:
        """The frame's stored values (rows, columns), rescaled; Philips as floating point
        values; colour samples (rows, columns, 3) as stored."""
        try:
            pixels = frame.ds.pixel_array
        except Exception as e:
            syntax = frame.ds.file_meta.TransferSyntaxUID
            raise ReaderError(f"{frame.path.name}: pixel data ({syntax.name}) not decoded: "
                              f"{e}") from e
        if frame.index is not None and int(frame.ds.get("NumberOfFrames", 1)) > 1:
            pixels = pixels[frame.index]  # one frame comes without a frame axis
        if int(frame.ds.get("SamplesPerPixel", 1)) == 3:
            return pixels
        slope = float(self._value(frame.ds, "RescaleSlope", frame.index) or 1)
        intercept = float(self._value(frame.ds, "RescaleIntercept", frame.index) or 0)
        values = pixels * slope + intercept
        private = self._philips_scale(frame)
        if private:
            values = values / (slope * private)
        return values

    def _philips_scale(self, frame: Frame) -> float | None:
        """MRScaleSlope where the derived keys look for it: the frame's functional groups, the
        shared ones, else the dataset."""
        ds = frame.ds
        if "philips" not in str(ds.get("Manufacturer", "")).lower():
            return None
        value = find_tag(ds, frame.index, self.PHILIPS_SCALE)
        if isinstance(value, (list, pydicom.multival.MultiValue)):
            value = value[0] if value else None
        try:
            value = None if value in (None, "") else float(value)
        except (TypeError, ValueError):
            return None
        return value if value else None

    @staticmethod
    def _narrow(data: np.ndarray) -> np.ndarray:
        """Integers stay integers when no scaling made fractions; colour samples stay bytes."""
        if data.dtype == np.uint8:
            return data
        if np.all(np.mod(data, 1) == 0) and data.min() >= -(2**31) and data.max() < 2**31:
            return data.astype(np.int32 if data.min() < 0 or data.max() > 32767 else np.int16)
        return data.astype(np.float32)

    # --- naming and files ------------------------------------------------------------------------

    @staticmethod
    def _is_mosaic(ds: pydicom.Dataset) -> bool:
        return "MOSAIC" in [str(v).upper() for v in ds.get("ImageType", [])]

    def _names(self, groups: list[tuple]) -> list[str]:
        """Series number, _e<n> when one image type has several echoes, a suffix for phase and
        field maps; a counter where names would repeat."""
        echoes = defaultdict(set)
        for uid, _, echo, kind, *_ in groups:
            echoes[(uid, kind)].add(echo)
        names = []
        for uid, number, echo, kind, *_ in groups:
            name = str(number)
            ordered = sorted(e for e in echoes[(uid, kind)] if e is not None)
            if len(ordered) > 1 and echo is not None:
                name += f"_e{ordered.index(echo) + 1}"
            name += next((s for k, s in self.KIND_SUFFIXES if set(kind) & k), "")
            names.append(name)
        seen = defaultdict(int)
        unique = []
        for name in names:
            seen[name] += 1
            unique.append(name if names.count(name) == 1 else f"{name}_{seen[name]}")
        return unique

    @staticmethod
    def _files(sniff: Sniff) -> list[Path]:
        if not sniff.path.is_dir():
            return [sniff.path]
        files = []
        for path in sniff.companions:
            with open_dicom(path) as fh:
                if fh.read(132)[128:] == b"DICM":
                    files.append(path)
        return sorted(files)
