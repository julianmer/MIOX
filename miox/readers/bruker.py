####################################################################################################
#                                            bruker.py                                             #
####################################################################################################
#                                                                                                  #
# Authors: J. P. Merkofer (j.p.merkofer@tue.nl)                                                    #
#                                                                                                  #
# Created: 02/10/26                                                                                #
#                                                                                                  #
# Purpose: Reader for Bruker ParaVision scans (fid, fid_proc.64, 2dseq, rawdata); the vendor       #
#          header holds every parameter of every parameter file of the scan and its processing     #
#          folder.                                                                                 #
#                                                                                                  #
####################################################################################################


#*************#
#   imports   #
#*************#
from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
from mrs_tools.constants import GYRO_MAG_RATIO

# own
from miox.data import MRImage, MRSData
from miox.meta.meta import Meta
from miox.readers.base import Reader, ReaderError
from miox.readers.bruker_2dseq import Bruker2dseq
from miox.readers.bruker_mrs import BrukerMrs
from miox.readers.bruker_parameters import BrukerParameters
from miox.readers.bruker_raw import BrukerRaw
from miox.readers.dicom_image import DicomImageReader
from miox.sniffing import Format, Kind, Sniff, Sniffer


#**************************************************************************************************#
#                                           BrukerReader                                           #
#**************************************************************************************************#
#                                                                                                  #
# A data file is read in its own mode; a scan folder or a parameter file reads the scan's fid,     #
# else the 2dseq or rawdata next to it. The fid and rawdata of a CSI scan hold k-space, which is   #
# not reconstructed here: they say so, and its folder reads the scanner's reconstruction instead   #
# (pdata/<n>/2dseq, complex spectra first). Spectroscopy is laid out by BrukerMrs; the frequency   #
# is acqp BF1 (reconstructions: VisuAcqImagingFrequency) and the method's PVM_FrqWorkPpm is        #
# ReferencePPM. Transients stored one by one (rawdata: averages x repetitions) are DIM_DYN.        #
# Processed images (2dseq with spatial dimensions only) are assembled from visu_pars, one MRImage  #
# per slice pack; magnitude spectra (MAGNITUDE_IMAGE frames over a spectroscopic dimension) hold   #
# no phase and become MRImages with a frequency axis. Image geometry and values equal the vendor's #
# own DICOM export. Spectroscopy reconstructions take the echo and repetition time from the method #
# file where visu_pars states 0 or none (as for STEAM), as the fid of the same scan reads them. A  #
# scan folder without a file named method takes its one file named <name>_method instead, with a   #
# note. A rawdata file other than rawdata.job0 (rawdata.jobN, rawdata.Navigator) is read by its    #
# own entry of ACQ_jobs: by BrukerRaw for an imaging method, by BrukerMrs for spectroscopy. Where  #
# BrukerMrs turns a working offset back, it states ReferencePPM itself (PVM_FrqWorkPpm less that   #
# offset). The keys every kind of data set shares (subject, study, station, coils, scan time,      #
# position, trigger, decoupling, water suppression) are read from the first parameter file that    #
# states each, where the data set's own reading has set none; times are local, without the UTC     #
# offset, the acquisition's from ACQ_abs_time (ACQ_time is zero in some ParaVision 360 scans).     #
#                                                                                                  #
#**************************************************************************************************#
class BrukerReader(Reader):
    FORMATS = (Format.BRUKER,)
    REFERENCE = "method/PVM_FrqWorkPpm"
    MODES = ("fid", "fid_proc.64", "2dseq", "rawdata.job0")
    PROCESSED = ("2dseq", "fid_proc.64")  # stored in <study>/<scan>/pdata/<n>/
    PARAMETER_FILES = ("acqp", "method", "visu_pars", "reco", "subject")
    RENAMED_METHOD = "_method"  # a method file renamed <name>_method
    SOURCE = "Bruker visu_pars"
    SPECTROSCOPY_SOURCE = "Bruker parameters"
    MS = 1e-3
    IMAGE_KEYS = {  # standard key: (visu_pars field, factor or None)
        "Manufacturer": ("VisuManufacturer", None),
        "ManufacturersModelName": ("VisuStation", None),
        "DeviceSerialNumber": ("VisuSystemOrderNumber", None),
        "InstitutionName": ("VisuInstitution", None),
        "Modality": ("VisuInstanceModality", None),
        "SpectrometerFrequency": ("VisuAcqImagingFrequency", None),
        "ResonantNucleus": ("VisuAcqImagedNucleus", None),
        "EchoTime": ("VisuAcqEchoTime", MS),
        "RepetitionTime": ("VisuAcqRepetitionTime", MS),
        "InversionTime": ("VisuAcqInversionTime", MS),
        "ExcitationFlipAngle": ("VisuAcqFlipAngle", None),
        "SequenceName": ("VisuAcqSequenceName", None),
        "ProtocolName": ("VisuAcquisitionProtocol", None),
        "SeriesDescription": ("VisuSeriesComment", None),
        "StudyDescription": ("VisuStudyDescription", None),
        "PatientName": ("VisuSubjectName", None),
        "PatientID": ("VisuSubjectId", None),
        "PatientWeight": ("VisuSubjectWeight", None),
        "PatientDoB": ("VisuSubjectBirthDate", None),
        "StationName": ("VisuStation", None),
        "SliceThickness": ("VisuCoreFrameThickness", None),
        "PixelBandwidth": ("VisuAcqPixelBandwidth", None),
        "EchoTrainLength": ("VisuAcqEchoTrainLength", None),
        "NumberOfAverages": ("VisuAcqNumberOfAverages", None),
        "PhaseEncodingSteps": ("VisuAcqPhaseEncSteps", None),
    }
    LIST_KEYS = ("SpectrometerFrequency", "ResonantNucleus")
    STATED_KEYS = {  # standard key: (file/parameter of which the first stated is read, type)
        "PatientName": (("subject/SUBJECT_name_string", "visu_pars/VisuSubjectName"), str),
        "PatientID": (("subject/SUBJECT_id", "visu_pars/VisuSubjectId"), str),
        "PatientWeight": (("subject/SUBJECT_weight", "subject/SUBJECT_study_weight",
                           "visu_pars/VisuSubjectWeight"), float),
        "InstitutionName": (("acqp/ACQ_institution", "visu_pars/VisuInstitution"), str),
        "ManufacturersModelName": (("acqp/ACQ_station", "visu_pars/VisuStation"), str),
        "StationName": (("acqp/ACQ_station", "visu_pars/VisuStation"), str),
        "DeviceSerialNumber": (("visu_pars/VisuSystemOrderNumber",), str),
        "ProtocolName": (("acqp/ACQ_protocol_name",), str),
        "PulseSequenceName": (("acqp/PULPROG",), str),
        "NumberOfAverages": (("method/PVM_NAverages", "visu_pars/VisuAcqNumberOfAverages"), int),
        "StudyID": (("subject/SUBJECT_study_name", "visu_pars/VisuStudyId"), str),
        "StudyInstanceUID": (("subject/SUBJECT_study_instance_uid", "visu_pars/VisuStudyUid"),
                             str),
        "ReferringPhysicianName": (("subject/SUBJECT_referral",
                                    "visu_pars/VisuStudyReferringPhysician"), str),
        "FrameOfReferenceUID": (("visu_pars/VisuSeriesFrameOfReferenceUid",), str),
        "TxCoil": (("visu_pars/VisuCoilTransmitName",), str),
        "RxCoil": (("visu_pars/VisuCoilReceiveName",), str),
        "ScanDuration": (("method/PVM_ScanTime", "visu_pars/VisuAcqScanTime"), float),
        "MixingTime": (("method/StTM",), float),
        "OperatorsName": (("acqp/ACQ_operator", "subject/SUBJECT_study_operator"), str),
        "ReceiverGain": (("acqp/RG",), float),
        "DataOwner": (("acqp/OWNER", "method/OWNER", "visu_pars/OWNER"), str),
    }
    MS_KEYS = ("ScanDuration", "MixingTime")  # stated in ms
    FIELD = "visu_pars/VisuMagneticFieldStrength"  # replaces the field derived from the frequency
    GAP = "method/PVM_SPackArrSliceGap"  # mm, one value per slice package
    SERIES = "visu_pars/VisuUid"  # the UID of one reconstruction: of its 2dseq, not of the raw data
    STATED_TIMES = {  # date and time key: the parameters that state it, the first stated read
        "AcquisitionDateTime": ("acqp/ACQ_abs_time", "acqp/ACQ_time", "visu_pars/VisuAcqDate"),
        "StudyDateTime": ("subject/SUBJECT_study_date", "subject/SUBJECT_date",
                          "visu_pars/VisuStudyDate"),
    }
    SWITCHES = {  # standard key: (method parameter, value of On, value of Off)
        "SequenceTriggered": ("PVM_TriggerModule", True, False),
        "Decoupling": ("PVM_DecOnOff", "YES", "NO"),
    }
    NO_SUPPRESSION = "NO_SUPPRESSION"  # PVM_WsMode of a scan without water suppression
    SEX = {"MALE": "M", "FEMALE": "F"}  # DICOM PatientSex codes; UNKNOWN, UNDEFINED left out
    POSITIONS = {  # VisuSubjectPosition -> DICOM PatientPosition
        "Head_Supine": "HFS", "Head_Prone": "HFP", "Head_Left": "HFDL", "Head_Right": "HFDR",
        "Foot_Supine": "FFS", "Foot_Prone": "FFP", "Foot_Left": "FFDL", "Foot_Right": "FFDR",
    }
    ENTRIES = {"SUBJ_ENTRY_HeadFirst": "HF", "SUBJ_ENTRY_FeetFirst": "FF"}  # subject file
    LYING = {"SUBJ_POS_Supine": "S", "SUBJ_POS_Prone": "P", "SUBJ_POS_Left": "DL",
             "SUBJ_POS_Right": "DR"}
    SPOILING = {
        "GradientSpoiled": "GRADIENT", "RFSpoiled": "RF", "RFandGradientSpoiled": "COMBINED"
    }
    GROUP_DIMS = {"FG_SLICE": "slice", "FG_ECHO": "echo", "FG_CYCLE": "cycle", "FG_MOVIE": "volume",
                  "FG_DIFFUSION": "diffusion", "FG_COMPLEX": "complex", "FG_ISA": "isa"}

    # --- dispatch --------------------------------------------------------------------------------

    def read(self, sniff: Sniff) -> list:
        path = self._data_file(sniff.path)
        if path.name == "2dseq":
            header = self._header(path)
            if "visu_pars" not in header:
                raise ReaderError(f"{path}: no visu_pars next to the 2dseq file")
            dataset = Bruker2dseq(path, header["visu_pars"])
            if dataset.spectral_axis() is None:
                return self._images(sniff, dataset, header)
            if set(dataset.frame_types) <= {"MAGNITUDE_IMAGE"}:
                return self._spectra(sniff, dataset, header)
        elif self._imaging_raw(path, sniff):
            header = self._header(path)
            processed = path.parent / "pdata" / "1"
            geometry = None
            if (processed / "visu_pars").is_file():
                visu = self._parameters(processed / "visu_pars")
                geometry = Bruker2dseq(processed / "2dseq", visu)
            datasets = BrukerRaw(path, header, self.provenance(sniff), geometry).datasets()
            for d in datasets:
                self._stated_keys(d.meta, header)
            return datasets
        return self._spectroscopy(sniff)

    def _imaging_raw(self, path: Path, sniff: Sniff) -> bool:
        """A fid or rawdata file (rawdata.jobN, rawdata.Navigator) of an imaging method."""
        if path.name != "fid" and not path.name.startswith("rawdata."):
            return False
        header = self._header(path)
        method = header.get("method", {}).get("Method") or sniff.detail.get("method")
        return Sniffer().bruker_scan_kind(method) == Kind.IMAGING

    # --- spectroscopy ---------------------------------------------------------------------------

    def _spectroscopy(self, sniff: Sniff) -> list[MRSData]:
        path = self._data_file(sniff.path)
        header = self._header(path)
        if "method" not in header:
            raise ReaderError(f"{path}: the scan folder has no method file")
        notes: list[str] = []
        scan = BrukerMrs.scan_folder(path)
        method = self.method_file(scan)
        if method is not None and method.name != "method":
            notes.append(f"method file read from {method.name}")
        if self.raw_csi(path, header):
            notes.append(self._kspace_note(path))
        mrs = BrukerMrs(path, header)
        with self.captured(notes):
            spectrum = mrs.spectrum()
        notes += mrs.notes
        tags = self._tag_transients(spectrum.data, spectrum.tags, header)
        data, tags = self.without_zero_indices(spectrum.data, tags, notes)
        d = self.dataset(sniff, data, spectrum.dwelltime, spectrum.values, header, spectrum.name,
                         notes, self.SPECTROSCOPY_SOURCE, spectrum.affine, tags)
        if "ReferencePPM" not in d.meta:  # BrukerMrs states it where it turns an offset back
            self._reference(d)
        self._stated_keys(d.meta, header, processed=path.name == "2dseq")
        return [d]

    @staticmethod
    def _tag_transients(data: np.ndarray, tags: tuple, header: dict) -> tuple:
        """Transients stored one by one (rawdata: averages x repetitions) are DIM_DYN; a dimension
        that long is otherwise DIM_USER_n."""
        averages = header.get("method", {}).get("PVM_NAverages")
        repetitions = header.get("acqp", {}).get("NR")
        if not isinstance(averages, int) or not isinstance(repetitions, int) or "DIM_DYN" in tags:
            return tags
        tags = list(tags)
        for index, tag in enumerate(tags):
            if isinstance(tag, str) and tag.startswith("DIM_USER") and \
                    data.shape[4 + index] == averages * repetitions:
                tags[index] = ("DIM_DYN", "transients: averages (method PVM_NAverages) x "
                               "repetitions (acqp NR), as acquired", None)
        return tuple(tags)

    # --- images ----------------------------------------------------------------------------------

    def _images(self, sniff: Sniff, dataset: Bruker2dseq, header: dict) -> list[MRImage]:
        frames = dataset.frames()
        groups = dataset.groups()
        counts = [c for _, c in groups]
        arr = frames.reshape(tuple(counts[::-1]) + frames.shape[1:])  # last group first
        spatial = len(frames.shape) - 1
        # spatial axes to (cols, rows[, z]), groups after them, first group first
        spatial_axes = list(range(len(counts), len(counts) + spatial))[::-1]
        order = spatial_axes + list(range(len(counts)))[::-1]
        arr = np.transpose(arr, order)
        names = [self.GROUP_DIMS.get(name, name.lower().removeprefix("fg_")) for name, _ in groups]
        slice_axis = names.index("slice") if "slice" in names else None
        images = []
        packs = dataset.slice_packs() if slice_axis is not None else [(0, 1)]
        for number, (start, count) in enumerate(packs):
            if slice_axis is not None:
                pack = np.take(arr, range(start, start + count), axis=spatial + slice_axis)
                pack = np.moveaxis(pack, spatial + slice_axis, 2)  # slices become the third axis
                dims = tuple(n for n in names if n != "slice")
            else:
                pack = arr if spatial == 3 else arr[:, :, np.newaxis]
                dims = tuple(names)
            first = self._first_frame(start, slice_axis, counts)
            geometry: list[str] = []
            affine = self._affine(dataset, first, count if slice_axis is not None else None,
                                  geometry)
            name = f"{self._scan(sniff)}_{dataset.path.parent.name}"
            if len(packs) > 1:
                name += f"_{number + 1}"
            meta = self._image_meta(header, dataset, first)
            if slice_axis is not None and count > 1:
                self._slice_spacing(affine, meta)
            notes = [f"Bruker 2dseq, frame groups {groups}" if groups else "Bruker 2dseq"]
            notes += geometry
            if len(packs) > 1:
                notes.append(f"slice pack {number + 1} of {len(packs)}")
            provenance = self.provenance(sniff, tuple(notes))
            data = DicomImageReader._narrow(np.ascontiguousarray(pack))
            images.append(MRImage(data, affine, meta, provenance, name, dims))
        return images

    @staticmethod
    def _first_frame(start: int, slice_axis: int | None, counts: list[int]) -> int:
        """Number of the frame at slice ``start`` with every other group at its first index."""
        if slice_axis is None:
            return 0
        stride = int(np.prod(counts[:slice_axis])) if slice_axis else 1
        return start * stride

    def _affine(self, dataset: Bruker2dseq, first: int, slices: int | None,
                notes: list[str] | None = None) -> np.ndarray:
        """The slice step from the first and last slice positions; when that step does not run
        along the slice normal of VisuCoreOrientation (a contradiction in the file), the normal
        times the frame thickness, noted."""
        affine = dataset.affine(first)
        if slices is not None and slices > 1:
            normal = dataset.orientation(first)[2]
            last = dataset.position(first + (slices - 1) * self._slice_stride(dataset))
            step = (last - dataset.position(first)) / (slices - 1)
            length = np.linalg.norm(step)
            if length and abs(step @ normal) < self.ALONG_NORMAL * length:
                step = normal * dataset.thickness()
                if notes is not None:
                    notes.append("slice positions do not advance along the slice normal of "
                                 "VisuCoreOrientation: the normal times VisuCoreFrameThickness "
                                 "is used")
            affine[:3, 2] = dataset.LPS_TO_RAS[:3, :3] @ step
        return affine

    ALONG_NORMAL = 0.99  # cosine between slice step and normal below which they contradict

    def _slice_spacing(self, affine: np.ndarray, meta: Meta) -> None:
        meta.set("SpacingBetweenSlices", float(np.linalg.norm(affine[:3, 2])),
                 "derived: distance between slice centres")

    @staticmethod
    def _slice_stride(dataset: Bruker2dseq) -> int:
        groups = dataset.groups()
        names = [n for n, _ in groups]
        index = names.index("FG_SLICE") if "FG_SLICE" in names else 0
        return int(np.prod([c for _, c in groups[:index]])) if index else 1

    def _image_meta(self, header: dict, dataset: Bruker2dseq, first: int) -> Meta:
        meta = Meta(header)
        visu = header["visu_pars"]
        meta.set("Manufacturer", "Bruker BioSpin", "Bruker ParaVision data set")
        for key, (field, factor) in self.IMAGE_KEYS.items():
            value = visu.get(field)
            if value is None or value == "":
                continue
            value = self.plain(value)
            if isinstance(value, str):
                value = value.strip("<>")
            if factor is not None and isinstance(value, (int, float)):
                value = value * factor
            elif factor is not None and isinstance(value, list) and \
                    all(isinstance(v, (int, float)) for v in value):
                value = [v * factor for v in value]
            if key in self.LIST_KEYS and not isinstance(value, list):
                value = [value]
            meta.set(key, value, f"{self.SOURCE}: {field}", f"visu_pars/{field}")
        orientation = dataset.orientation(first)
        meta.set("ImageOrientationPatientDICOM", [float(v) for v in orientation[:2].ravel()],
                 f"{self.SOURCE}: VisuCoreOrientation", "visu_pars/VisuCoreOrientation")
        self._field_strength(meta)
        self._coded_values(meta, visu, dataset, first)
        self._stated_keys(meta, header, processed=True)
        return meta

    def _coded_values(self, meta: Meta, visu: dict, dataset: Bruker2dseq, first: int) -> None:
        """Values with a DICOM vocabulary or form: sex, position, software, time, phase encoding
        (on the stored axes, which a transposed frame swaps), acquisition type, spoiling and
        magnetisation transfer."""
        def text(field: str) -> str:
            return str(visu.get(field, "")).strip("<>")

        def set_text(key: str, value: Any, field: str) -> None:
            meta.set(key, value, f"{self.SOURCE}: {field}", f"visu_pars/{field}")

        if sex := self.SEX.get(text("VisuSubjectSex")):
            set_text("PatientSex", sex, "VisuSubjectSex")
        if position := text("VisuSubjectPosition"):
            code = self.POSITIONS.get(position, position)
            set_text("PatientPosition", code, "VisuSubjectPosition")
        acquisition, creator = text("VisuAcqSoftwareVersion"), text("VisuCreatorVersion")
        if acquisition or creator:
            value = f"ParaVision Acquisition {acquisition}\\ParaVision {creator or acquisition}"
            source = f"{self.SOURCE}: VisuAcqSoftwareVersion, VisuCreatorVersion"
            meta.set("SoftwareVersions", value, source, "visu_pars/VisuAcqSoftwareVersion")
        if stamp := self.stamp(visu.get("VisuAcqDate")):
            set_text("AcquisitionTime", stamp[11:], "VisuAcqDate")
            set_text("AcquisitionDateTime", stamp, "VisuAcqDate")
        spatial = dataset.spatial_dims
        if spatial in (2, 3):
            set_text("MRAcquisitionType", f"{spatial}D", "VisuCoreDimDesc")
        encoding = [str(v) for v in np.atleast_1d(visu.get("VisuAcqGradEncoding", []))]
        if "phase_enc" in encoding[:2]:
            axis = encoding.index("phase_enc")
            stored = 1 - axis if dataset.transposed(first) else axis
            fields = "VisuAcqGradEncoding, VisuCoreTransposition"
            set_text("InPlanePhaseEncodingDirectionDICOM", "ROW" if stored == 0 else "COL", fields)
            set_text("PhaseEncodingAxis", "ij"[stored], fields)
            set_text("ReconMatrixPE", int(dataset.size[stored]), "VisuCoreSize")
            matrix = [int(v) for v in np.atleast_1d(visu.get("VisuAcqSize", []))]
            if len(matrix) > axis:
                set_text("AcquisitionMatrixPE", matrix[axis], "VisuAcqSize")
            factors = (
                ("VisuAcqPartialFourier", "PartialFourier"),
                ("VisuAcqParallelReductionFactor", "ParallelReductionFactorInPlane"),
            )
            for field, key in factors:
                values = [float(v) for v in np.atleast_1d(visu.get(field, []))]
                if len(values) > axis and (key != "PartialFourier" or values[axis] < 1):
                    set_text(key, values[axis], field)
        if spoiling := text("VisuAcqSpoiling"):
            set_text("SpoilingState", spoiling != "NoSpoiling", "VisuAcqSpoiling")
            if spoiling in self.SPOILING:
                set_text("SpoilingType", self.SPOILING[spoiling], "VisuAcqSpoiling")
        if transfer := text("VisuAcqMagnetizationTransfer"):
            set_text("MTState", transfer.lower() == "yes", "VisuAcqMagnetizationTransfer")

    def _stated_keys(self, meta: Meta, header: dict, processed: bool = False) -> None:
        """The keys the parameter files state for every kind of data set, where its own reading
        has set none: STATED_KEYS, the times, the position, the method's switches and the water
        suppression (PVM_WsMode names it; PVM_WsOnOff Off, as on a water reference, plays none)."""
        def stated(field: str) -> Any:
            file, name = field.split("/")
            return header.get(file, {}).get(name)

        def set_key(key: str, value: Any, field: str) -> None:
            meta.set(key, value, f"{self.SPECTROSCOPY_SOURCE}: {field}", field)

        for key, (fields, kind) in self.STATED_KEYS.items():
            for field in fields if key not in meta else ():
                value = stated(field)
                if kind is str and isinstance(value, (str, int)):
                    value = str(value).strip("<>").strip()
                elif kind is not str and type(value) in (int, float):
                    value = float(value) / 1e3 if key in self.MS_KEYS else kind(value)
                else:
                    continue
                if value != "":
                    set_key(key, value, field)
                    break
        field = stated(self.FIELD)
        if type(field) in (int, float) and field > 0:
            set_key("FieldStrength", float(field), self.FIELD)
        if processed and isinstance(stated(self.SERIES), str):
            set_key("SeriesInstanceUID", stated(self.SERIES).strip("<>"), self.SERIES)
        gaps = stated(self.GAP)
        gaps = set(gaps) if isinstance(gaps, list) else {gaps}
        if len(gaps) == 1 and type(gap := gaps.pop()) in (int, float):  # of every slice package
            set_key("SliceGap", float(gap), self.GAP)
        for key, fields in self.STATED_TIMES.items():
            found = ((self.stamp(stated(field)), field) for field in fields)
            stamp, field = next((f for f in found if f[0]), (None, None))
            if stamp and key not in meta:
                set_key(key, stamp, field)
                if key == "AcquisitionDateTime" and "AcquisitionTime" not in meta:
                    set_key("AcquisitionTime", stamp[11:], field)
        if "PatientPosition" not in meta:
            entry = self.ENTRIES.get(stated("subject/SUBJECT_entry"))
            lying = self.LYING.get(stated("subject/SUBJECT_position"))
            field = "subject/SUBJECT_study_instrument_position"
            if entry and lying:
                set_key("PatientPosition", entry + lying, "subject/SUBJECT_position")
            elif stated(field) in self.POSITIONS:
                set_key("PatientPosition", self.POSITIONS[stated(field)], field)
        method = header.get("method", {})
        for key, (name, on, off) in self.SWITCHES.items():
            if method.get(name) in ("On", "Off") and key not in meta:
                set_key(key, on if method[name] == "On" else off, f"method/{name}")
        mode = method.get("PVM_WsMode")
        if isinstance(mode, str) and "WaterSuppressed" not in meta:
            suppressed = mode != self.NO_SUPPRESSION and method.get("PVM_WsOnOff") != "Off"
            set_key("WaterSuppressed", suppressed, "method/PVM_WsMode")
            if suppressed:
                set_key("WaterSuppressionType", mode, "method/PVM_WsMode")

    @staticmethod
    def stamp(value: Any) -> str | None:
        """A ParaVision time as local ISO 8601 with microseconds, from its text
        (2020-12-08T11:32:08,077+0100) or its numbers (seconds since 1970, milliseconds, minutes
        east of UTC); None for another form and for the zero time of a parameter never set."""
        if isinstance(value, list) and len(value) == 3 and all(type(v) is int for v in value):
            seconds, ms, east = value
            if seconds <= 0:
                return None
            local = datetime.fromtimestamp(seconds, UTC) + timedelta(minutes=east, milliseconds=ms)
            return local.strftime("%Y-%m-%dT%H:%M:%S.%f")
        text = str(value or "").strip("<>")
        if len(text) < 19 or text[10] != "T" or text.startswith("1970-01-01T00:00:00"):
            return None
        fraction = text[20:23] if text[19:20] == "," else "000"
        return text[:19] + "." + fraction.ljust(6, "0")

    @staticmethod
    def _field_strength(meta: Meta) -> None:
        frequency, nucleus = meta.get("SpectrometerFrequency"), meta.get("ResonantNucleus")
        if frequency and nucleus and nucleus[0] in GYRO_MAG_RATIO:
            field = float(frequency[0]) / GYRO_MAG_RATIO[nucleus[0]]
            meta.set("FieldStrength", field, "derived: SpectrometerFrequency / gyromagnetic ratio")

    @staticmethod
    def _scan(sniff: Sniff) -> str:
        path = sniff.path if sniff.path.is_dir() else sniff.path.parent
        while path.name in ("pdata",) or path.parent.name == "pdata":
            path = path.parent
        return path.name

    # --- magnitude spectra -----------------------------------------------------------------------

    def _spectra(self, sniff: Sniff, dataset: Bruker2dseq, header: dict) -> list[MRImage]:
        frames = dataset.spectral_frames()  # (frame, [y, x,] points)
        groups = dataset.groups()
        counts = [c for _, c in groups]
        names = [self.GROUP_DIMS.get(name, name.lower().removeprefix("fg_")) for name, _ in groups]
        arr = frames.reshape(tuple(counts[::-1]) + frames.shape[1:])
        spatial = frames.ndim - 2
        if spatial == 0:
            data = arr.reshape((1, 1, 1) + arr.shape)  # (1, 1, 1, groups..., points)
            data = np.moveaxis(data, -1, 3)  # points first after space
            mrs = BrukerMrs(dataset.path, header)
            affine = mrs.voxel()
            affine = self.NO_GEOMETRY if affine is None else affine
            notes = ["magnitude spectrum of a single voxel: no phase, so no FID"] + mrs.notes
        elif spatial in (2, 3):  # (groups..., [z,] y, x, points) -> (x, y, z, points, groups...)
            data = np.moveaxis(arr, -1, 0)  # points first
            data = np.moveaxis(data, -1, 0)  # x
            data = np.moveaxis(data, -1, 1)  # y
            data = np.moveaxis(data, -1, 2) if spatial == 3 else data[:, :, np.newaxis]
            affine = self._affine(dataset, 0, None)
            notes = ["magnitude spectra of a CSI grid: no phase, so no FID"]
        else:
            raise ReaderError(f"{dataset.path}: a spectroscopic 2dseq of {spatial} spatial "
                              "dimensions has no known layout")
        dims = ("frequency",) + tuple(reversed(names))
        meta = self._image_meta(header, dataset, 0)
        self._method_timing(meta, header)
        axis = dataset.spectral_axis()
        points = dataset.size[axis]
        width_ppm = dataset.extent[axis]
        frequency = meta.get("SpectrometerFrequency", [None])[0]
        meta.set("NumberOfPoints", int(points), "data shape")
        width, source, field = 0.0, f"{self.SOURCE}: VisuCoreExtent (ppm) * frequency", None
        if frequency and width_ppm > 0:
            width = width_ppm * float(frequency)
        elif header.get("method", {}).get("PVM_SpecSWH"):
            width = float(np.atleast_1d(header["method"]["PVM_SpecSWH"])[0])
            source, field = "method: PVM_SpecSWH", "method/PVM_SpecSWH"
        if width > 0:
            meta.set("SpectralWidth", width, source, field)
            meta.set("DwellTime", 1 / width, "derived: 1 / SpectralWidth")
        else:
            notes.append("no spectral width stated (VisuCoreExtent 0, no PVM_SpecSWH)")
        reference = header.get("method", {}).get("PVM_FrqWorkPpm")
        if reference is not None:
            value = float(np.atleast_1d(reference)[0])
            meta.set("ReferencePPM", value, "method: PVM_FrqWorkPpm", "method/PVM_FrqWorkPpm")
        notes.append("frequency increases with the index; the centre point lies at ReferencePPM")
        provenance = self.provenance(sniff, tuple(notes))
        name = f"{self._scan(sniff)}_{dataset.path.parent.name}"
        return [MRImage(data.astype(np.float32), affine, meta, provenance, name, dims)]

    # --- files -----------------------------------------------------------------------------------

    def correct(self, d: MRSData) -> None:
        super().correct(d)
        if "visu_pars" in d.meta.vendor:
            self._method_timing(d.meta, d.meta.vendor)

    def _method_timing(self, meta: Meta, header: dict) -> None:
        """Spectroscopy reconstructions: visu_pars states the echo time as 0 and no repetition
        time; the method file states the acquisition's, as the fid of the same scan reads them."""
        method = header.get("method", {})
        for key, field in (("EchoTime", "PVM_EchoTime"), ("RepetitionTime", "PVM_RepetitionTime")):
            value = method.get(field)
            if isinstance(value, (int, float)) and value > 0 and not meta.get(key):
                source = f"method: {field} (ms); visu_pars states none or 0"
                meta.set(key, value * self.MS, source, f"method/{field}")

    def _data_file(self, path: Path) -> Path:
        if path.name in self.MODES or path.name.startswith("rawdata."):
            return path
        folder = path if path.is_dir() else path.parent
        for name in self.MODES:
            if (folder / name).is_file():
                reconstructions = self.reconstructions(folder / name)
                return reconstructions[0] if reconstructions else folder / name
        seqs = sorted(folder.glob("pdata/*/2dseq"), key=lambda p: (len(p.parent.name),
                                                                   p.parent.name))
        if seqs:  # a scan shared without its raw data: the first reconstruction
            return seqs[0]
        raise ReaderError(f"no Bruker data file (fid, 2dseq, rawdata) in {folder}")

    # --- CSI k-space -----------------------------------------------------------------------------

    def raw_csi(self, path: Path, header: dict | None = None) -> bool:
        """A fid or rawdata.job0 of a CSI scan (pulse program CSI.ppg, brukerapi's CSI scheme):
        it holds k-space: its grid dimensions are phase-encoding steps, not voxels."""
        if path.name not in ("fid", "rawdata.job0"):
            return False
        header = self._header(path) if header is None else header
        return str(header.get("acqp", {}).get("PULPROG", "")).strip("<>") == "CSI.ppg"

    def reconstructions(self, path: Path) -> list[Path]:
        """The scanner's reconstructions (pdata/<n>/2dseq) of a raw CSI file, complex spectra
        before magnitude spectra, else in processing order."""
        if not self.raw_csi(path):
            return []
        found = []
        for seq in sorted(path.parent.glob("pdata/*/2dseq"), key=lambda p: (len(p.parent.name),
                                                                              p.parent.name)):
            if (seq.parent / "visu_pars").is_file():
                dataset = Bruker2dseq(seq, self._parameters(seq.parent / "visu_pars"))
                types = {t.upper() for t in dataset.frame_types}
                found.append((not {"REAL_IMAGE", "IMAGINARY_IMAGE"} <= types, seq))
        return [seq for _, seq in sorted(found, key=lambda f: f[0])]

    def _kspace_note(self, path: Path) -> str:
        names = [str(p.relative_to(path.parent)) for p in self.reconstructions(path)]
        where = (f"the scanner's reconstruction is {' or '.join(names)}" if names
                 else "the scan holds no reconstruction (pdata/<n>/2dseq)")
        return (f"k-space, not reconstructed: the spatial dimensions of {path.name} hold "
                f"phase-encoding steps, not voxels; {where}")

    def _header(self, data_file: Path) -> dict:
        """All parameters of the files that describe ``data_file``, by file name."""
        if data_file.parent.parent.name == "pdata":  # <study>/<scan>/pdata/<n>/2dseq
            folders = (data_file.parent, data_file.parents[2], data_file.parents[3])
        else:  # <study>/<scan>/fid
            folders = (data_file.parent, data_file.parents[1])
        header = {}
        for folder in folders:
            for name in self.PARAMETER_FILES:
                file = self.method_file(folder) if name == "method" else folder / name
                if name not in header and file is not None and file.is_file():
                    header[name] = self._parameters(file)
        return header

    @classmethod
    def method_file(cls, scan: Path) -> Path | None:
        """The scan folder's method file: ``method``, or else its one file named <name>_method."""
        if (scan / "method").is_file():
            return scan / "method"
        renamed = [p for p in scan.iterdir() if p.is_file() and not p.name.startswith("._")
                   and p.name.endswith(cls.RENAMED_METHOD)]
        return renamed[0] if len(renamed) == 1 else None

    def _parameters(self, path: Path) -> dict[str, Any]:
        return BrukerParameters().read(path)
