####################################################################################################
#                                       siemens_twix_raw.py                                        #
####################################################################################################
#                                                                                                  #
# Authors: J. P. Merkofer (j.p.merkofer@tue.nl)                                                    #
#                                                                                                  #
# Created: 05/10/26                                                                                #
#                                                                                                  #
# Purpose: Raw k-space of a Siemens twix measurement: every data stream (image, noise, refscan,    #
#          phasecor, ...) as readouts with their complete MDH scan headers, and the PMU waveforms  #
#          (ECG, pulse, respiration, external triggers) stored between the readouts.               #
#                                                                                                  #
####################################################################################################


#*************#
#   imports   #
#*************#
from __future__ import annotations

import struct
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np

# own
from miox.data import Provenance, RawData
from miox.meta import Meta
from miox.readers.siemens_twix_mrs import TwixMrs


#**************************************************************************************************#
#                                          SiemensTwixRaw                                          #
#**************************************************************************************************#
#                                                                                                  #
# Turns the streams of a pymapvbvd measurement into RawData. The readouts come from the parser in  #
# file order with oversampling kept; the scan headers (MDH, 128 bytes in VB, 192 in VD and later)  #
# are read again from the file at the positions the parser recorded, so every field is kept: the   #
# evaluation mask, loop counters, time stamps, cut-offs, k-space centre, ICE and free parameters,  #
# slice position and orientation quaternion, table position. The headers are stored in the ISMRMRD #
# acquisition layout with the same field mapping as siemens_to_ismrmrd (Siemens quaternion (w, x,  #
# y, z) to the read, phase and slice directions; sLC counters to idx; VB: the table position along #
# z), so the flags keep the Siemens evaluation-mask names; the fields the layout does not hold     #
# (KEPT) are arrays of one row per readout in the vendor header's ``acquisitions``. Readouts are   #
# as acquired (REFLECT ones not reversed, ramp-sampled ones not regridded). Protocol times are in  #
# µs, the dwell in ns; the keys come from the Phoenix protocol, or from the measurement's own      #
# (MeasYaps) where Phoenix is another sequence's (an adjustment measurement before the scan). A    #
# noise stream's dwell time is not stated: left unset, with a note. PMU packets (VD and later:     #
# SYNCDATA scans whose packet id starts with PMU) hold, per signal (ECG leads 1-4, PULS, RESP,     #
# EXT1, EXT2), a sampling period and samples of value and trigger flags; they become ISMRMRD-style #
# waveforms as siemens_to_ismrmrd makes them: the ECG leads as one waveform (the leads, then the   #
# OR of their triggers), the others as (value, trigger); ids 0-4 (ECG, PULS, RESP, EXT1, EXT2), +5 #
# for the learning phase; the sample time in µs from the packet duration (0.1 ms units); the time  #
# stamp in 2.5 ms ticks on the MDH clock. VB files carry none in this layout.                      #
#                                                                                                  #
#**************************************************************************************************#
class SiemensTwixRaw:
    SOURCE = "twix header"
    COUNTERS = (  # sLC order in the MDH: ISMRMRD idx field
        ("Line", "kspace_encode_step_1"), ("Acquisition", "average"), ("Slice", "slice"),
        ("Partition", "kspace_encode_step_2"), ("Echo", "contrast"), ("Phase", "phase"),
        ("Repetition", "repetition"), ("Set", "set"), ("Seg", "segment"),
        ("Ida", "user0"), ("Idb", "user1"), ("Idc", "user2"), ("Idd", "user3"), ("Ide", "user4"),
    )  # idx.user[5] and [6] hold the k-space centre line and partition, as siemens_to_ismrmrd
    SEX = {1: "F", 2: "M", 3: "O"}  # Meas PatientSex
    TEXT_KEYS = ("PatientDoB", "DeviceSerialNumber")
    INTEGER_KEYS = (
        "BaseResolution", "PhaseEncodingSteps", "PhaseEncodingStepsOutOfPlane",
        "ParallelReductionFactorInPlane", "ParallelReductionFactorOutOfPlane", "RefLinesPE",
        "EchoTrainLength", "NumberOfAverages", "PatientAge", "ReceiverGainSetting",
    )
    POSITIVE_KEYS = ("PatientAge", "PatientHeight")  # 0: not stated
    EVAL_INFO = {  # bit number (from 1): MDH evaluation mask name
        1: "ACQEND", 2: "RTFEEDBACK", 3: "HPFEEDBACK", 4: "ONLINE", 5: "OFFLINE", 6: "SYNCDATA",
        9: "LASTSCANINCONCAT", 11: "RAWDATACORRECTION", 12: "LASTSCANINMEAS", 13: "SCANSCALEFACTOR",
        14: "2NDHADAMARPULSE", 15: "REFPHASESTABSCAN", 16: "PHASESTABSCAN", 17: "D3FFT",
        18: "SIGNREV", 19: "PHASEFFT", 20: "SWAPPED", 21: "POSTSHAREDLINE", 22: "PHASCOR",
        23: "PATREFSCAN", 24: "PATREFANDIMASCAN", 25: "REFLECT", 26: "NOISEADJSCAN",
        27: "SHARENOW", 28: "LASTMEASUREDLINE", 29: "FIRSTSCANINSLICE", 30: "LASTSCANINSLICE",
        31: "TREFFECTIVEBEGIN", 32: "TREFFECTIVEEND", 33: "MDS_REF_POSITION", 34: "SLC_AVERAGED",
        35: "TAGFLAG1", 36: "CT_NORMALIZE", 37: "SCAN_FIRST", 38: "SCAN_LAST",
        41: "FIRST_SCAN_IN_BLADE", 42: "LAST_SCAN_IN_BLADE", 43: "LAST_BLADE_IN_TR", 45: "PACE",
        46: "RETRO_LASTPHASE", 47: "RETRO_ENDOFMEAS", 48: "RETRO_REPEATTHISHEARTBEAT",
        49: "RETRO_REPEATPREVHEARTBEAT", 50: "RETRO_ABORTSCANNOW", 51: "RETRO_LASTHEARTBEAT",
        52: "RETRO_DUMMYSCAN", 53: "RETRO_ARRDETDISABLED", 54: "B1_CONTROLLOOP",
        55: "SKIP_ONLINE_PHASCOR", 56: "SKIP_REGRIDDING", 57: "MDH_VOP",
        63: "IMASCAN",
    }
    HEADER = RawData.HEADER
    # MDH scan header fields: name, struct format, byte offset in VB and in VD/VE/XA
    MDH = (
        ("flags_and_dma", "<I", 0, 0), ("meas_uid", "<i", 4, 4), ("scan_counter", "<I", 8, 8),
        ("time_stamp", "<I", 12, 12), ("pmu_time_stamp", "<I", 16, 16),
        ("system_type", "<H", None, 20), ("ptab_pos_delay", "<H", None, 22),
        ("ptab_pos", "<3i", None, 24), ("eval_info_mask", "<Q", 20, 40),
        ("samples_in_scan", "<H", 28, 48), ("used_channels", "<H", 30, 50),
        ("loop_counters", "<14H", 32, 52), ("cut_off", "<2H", 60, 80),
        ("kspace_centre_column", "<H", 64, 84), ("coil_select", "<H", 66, 86),
        ("readout_offcentre", "<f", 68, 88), ("time_since_last_rf", "<I", 72, 92),
        ("kspace_centre_line", "<H", 76, 96), ("kspace_centre_partition", "<H", 78, 98),
        ("ice_program_para", "<4H", 80, None), ("free_para", "<4H", 88, None),
        ("slice_pos", "<3f", 96, 100), ("quaternion", "<4f", 108, 112),
        ("ice_program_para", "<24H", None, 128), ("reserved_para", "<4H", None, 176),
        ("application_counter", "<H", None, 184), ("application_mask", "<H", None, 186),
        ("channel_id", "<H", 124, None), ("ptab_pos_neg", "<H", 126, None),
    )
    MDH_BYTES = {"vb": 128, "vd": 192}
    NUMPY_CODES = {"I": "<u4", "i": "<i4", "H": "<u2", "Q": "<u8", "f": "<f4"}  # of struct's
    KEPT = {  # MDH fields the ISMRMRD layout does not hold, per readout in the vendor header
        "vb": ("free_para", "coil_select", "channel_id"),
        "vd": ("ice_program_para", "reserved_para", "application_counter", "application_mask",
               "coil_select", "system_type", "ptab_pos_delay"),
    }  # VD and later: all 24 ICE parameters, the first 8 also in user_int
    RAID_ENTRY = struct.Struct("<IIQQ64s64s")  # measurement id, file id, offset, length, names
    PMU_MAGIC = {0x01010000: "ECG1", 0x01020000: "ECG2", 0x01030000: "ECG3", 0x01040000: "ECG4",
                 0x01050000: "PULS", 0x01060000: "RESP", 0x01070000: "EXT1", 0x01080000: "EXT2"}
    PMU_END = 0x01FF0000
    WAVEFORM_ID = {"ECG": 0, "PULS": 1, "RESP": 2, "EXT1": 3, "EXT2": 4}
    KEYS = {  # standard key: (buffer, field in Siemens notation, divisor to the key's unit)
        "EchoTime": ("Phoenix", "alTE[0]", 1e6),
        "RepetitionTime": ("Phoenix", "alTR[0]", 1e6),
        "InversionTime": ("Phoenix", "alTI[0]", 1e6),
        "ExcitationFlipAngle": ("Phoenix", "adFlipAngleDegree[0]", None),
        "DwellTime": ("Phoenix", "sRXSPEC.alDwellTime[0]", 1e9),
        "SpectrometerFrequency": ("Phoenix", "sTXSPEC.asNucleusInfo[0].lFrequency", 1e6),
        "ResonantNucleus": ("Phoenix", "sTXSPEC.asNucleusInfo[0].tNucleus", None),
        "ProtocolName": ("Dicom", "tProtocolName", None),
        "PulseSequenceName": ("Phoenix", "tSequenceFileName", None),
        "SequenceName": ("Meas", "tSequenceString", None),
        "Manufacturer": ("Dicom", "Manufacturer", None),
        "ManufacturersModelName": ("Dicom", "ManufacturersModelName", None),
        "DeviceSerialNumber": ("Dicom", "DeviceSerialNumber", None),
        "SoftwareVersions": ("Dicom", "SoftwareVersions", None),
        "InstitutionName": ("Dicom", "InstitutionName", None),
        "InstitutionAddress": ("Dicom", "InstitutionAddress", None),
        "FieldStrength": ("Dicom", "flMagneticFieldStrength", None),
        "PatientPosition": ("Meas", "PatientPosition", None),
        "PatientName": ("Meas", "PatientName", None),
        "PatientWeight": ("Meas", "flUsedPatientWeight", None),
        "PatientDoB": ("Meas", "PatientBirthDay", None),
        "PatientSex": ("Meas", "PatientSex", None),
        "BaseResolution": ("Phoenix", "sKSpace.lBaseResolution", None),
        "PhaseEncodingSteps": ("Phoenix", "sKSpace.lPhaseEncodingLines", None),
        "PhaseEncodingStepsOutOfPlane": ("Phoenix", "sKSpace.lPartitions", None),
        "ParallelReductionFactorInPlane": ("Phoenix", "sPat.lAccelFactPE", None),
        "ParallelReductionFactorOutOfPlane": ("Phoenix", "sPat.lAccelFact3D", None),
        "RefLinesPE": ("Phoenix", "sPat.lRefLinesPE", None),
        "EchoTrainLength": ("Phoenix", "sFastImaging.lEchoTrainLength", None),
        "PhaseOversampling": ("Phoenix", "sKSpace.dPhaseOversamplingForDialog", None),
        "SliceThickness": ("Phoenix", "sSliceArray.asSlice[0].dThickness", None),
        "NumberOfAverages": ("Meas", "lAverages", None),
        "PatientID": ("Config", "PatientID", None),
        "PatientAge": ("Dicom", "flPatientAge", None),
        "PatientHeight": ("Meas", "flPatientHeight", 1e3),
        "TxCoil": ("Dicom", "TransmittingCoil", None),
        "ReceiveCoilActiveElements": ("Dicom", "atCoilSelectInfoText", None),
        "BodyPart": ("Dicom", "tBodyPartExamined", None),
        "StudyDescription": ("Dicom", "tStudyDescription", None),
        "StudyInstanceUID": ("Meas", "StudyInstanceUID", None),
        "FrameOfReferenceUID": ("Config", "FrameOfReference", None),
        "InstitutionalDepartmentName": ("Dicom", "Department", None),
        "SliceDistanceFactor": ("Phoenix", "sGroupArray.asGroup[0].dDistFact", None),
        "PerformingPhysicianName": ("Meas", "tPerfPhysiciansName", None),
        "ReceiverGainSetting": ("Phoenix", "sRXSPEC.lGain", None),
        "PatientLOID": ("Meas", "PatientLOID", None),
        "StudyLOID": ("Meas", "StudyLOID", None),
        "SeriesLOID": ("Meas", "SeriesLOID", None),
    }
    QUOTED = ("tNucleus", "tProtocolName", "tSequenceFileName")
    INVERSION = "sPrepPulses.ucInversion"  # 1 slice-selective, 2 volume, 4 off, 16 double
    INVERSION_OFF = 4  # alTI[0] keeps a value with the inversion off
    NOISE_DWELL = "noise: the dwell time of the noise scan is not stated, left unset"
    protocol = "Phoenix"  # the buffer of the protocol keys

    def __init__(self, path: Path, twix, vendor: dict, provenance: Provenance):
        self.path = path
        self.twix = twix
        self.vendor = vendor
        self.provenance = provenance
        streams = [key for key in twix.keys() if key != "hdr"]
        self.main = "image" if "image" in streams else streams[0]
        self.version = "vb" if twix[self.main].softwareVersion == "vb" else "vd"
        own = vendor.get("MeasYaps", {}).get("tSequenceFileName")
        if own is not None and own != vendor.get("Phoenix", {}).get("tSequenceFileName"):
            self.protocol = "MeasYaps"  # Phoenix is another sequence's (an adjustment measurement)

    def datasets(self, streams: list[str]) -> list[RawData]:
        with open(self.path, "rb") as fh:
            waveforms = self._waveforms(fh) if self.version != "vb" else []
            return [self._stream(fh, stream, waveforms if i == 0 else [])
                    for i, stream in enumerate(streams)]

    def _stream(self, fh, stream: str, waveforms: list[dict]) -> RawData:
        obj = self.twix[stream]
        obj.flagRemoveOS = False
        obj.flagDisableReflect = True  # readouts as acquired, the REFLECT flag kept
        obj.flagDoRawDataCorrect = False
        obj.flagRampSampRegrid = False  # ramp-sampled readouts as acquired, not regridded
        data = np.ascontiguousarray(np.transpose(obj.unsorted(), (2, 1, 0)))  # (N, Cha, Col)
        headers, kept = self._headers(fh, np.asarray(obj.memPos).astype(np.int64), data.shape)
        meta = self._meta(headers, data.shape, stream == "noise")
        meta.vendor = {**self.vendor, "acquisitions": {"count": len(headers), **kept}}
        matrix = [int(data.shape[-1]), int(obj.NLin), int(obj.NPar)]
        meta.set("EncodedMatrixSize", matrix, "readout length and the Lin and Par extents")
        name = self.path.stem if stream == "image" else f"{self.path.stem}_{stream}"
        encoding = self._encoding()
        provenance = self.provenance
        if stream == "noise":
            provenance = replace(provenance, notes=provenance.notes + (self.NOISE_DWELL,))
        return RawData(
            data, headers, meta, provenance, name, None, None, encoding, waveforms,
            self.EVAL_INFO,
        )

    # --- PMU waveforms ---------------------------------------------------------------------------

    def _waveforms(self, fh) -> list[dict]:
        """The PMU packets of the measurement holding the main stream, walked scan by scan."""
        span = self._measurement_span(fh)
        if span is None:
            return []
        start, length = span
        fh.seek(start)
        position, end = start + struct.unpack("<I", fh.read(4))[0], start + length
        size = self.MDH_BYTES["vd"]
        waveforms: list[dict] = []
        counter = 0
        while position + size <= end:
            fh.seek(position)
            mdh = fh.read(size)
            dma = struct.unpack_from("<I", mdh, 0)[0] & 0x1FFFFFF
            mask = struct.unpack_from("<Q", mdh, 40)[0]
            if mask & 1 or dma < size:  # ACQEND
                break
            if mask >> 5 & 1:  # SYNCDATA
                waveforms += self._pmu(fh.read(dma - size), mdh, counter)
            else:
                counter = struct.unpack_from("<I", mdh, 8)[0]
            position += dma
        return waveforms

    def _measurement_span(self, fh) -> tuple[int, int] | None:
        """Offset and length of the multi-RAID entry holding the main stream's first scan."""
        fh.seek(0)
        ident, count = struct.unpack("<II", fh.read(8))
        if ident != 0 or not 1 <= count <= 64:
            return None
        first = int(self.twix[self.main].memPos[0])
        for _ in range(count):
            _, _, offset, length, _, _ = self.RAID_ENTRY.unpack(fh.read(self.RAID_ENTRY.size))
            if offset <= first < offset + length:
                return offset, length
        return None

    def _pmu(self, packet: bytes, mdh: bytes, counter: int) -> list[dict]:
        ident = packet[4:56].split(b"\0")[0].decode("ascii", "replace")
        if not ident.startswith("PMU") or len(packet) < 76:
            return []
        learning = ident.startswith("PMULearnPhase")
        _, _, time_stamp, packet_number, duration = struct.unpack_from("<5I", packet, 56)
        signals: dict[str, np.ndarray] = {}
        i = 76
        while i + 8 <= len(packet):
            magic, period = struct.unpack_from("<II", packet, i)
            name = self.PMU_MAGIC.get(magic)
            if magic == self.PMU_END or name is None or period == 0:
                break
            n = duration // period
            i += 8
            if i + 4 * n > len(packet):
                break
            signals[name] = np.frombuffer(packet, "<u2", 2 * n, i).reshape(n, 2)
            i += 4 * n
        base = {"version": 1, "flags": 0,
                "measurement_uid": struct.unpack_from("<i", mdh, 4)[0] & 0xFFFFFFFF,
                "scan_counter": counter, "time_stamp": time_stamp, "packet_number": packet_number,
                "phase": "Learning" if learning else "Acquisition"}
        leads = [signals.pop(k) for k in ("ECG1", "ECG2", "ECG3", "ECG4") if k in signals]
        waveforms = []
        if leads:
            trigger = np.bitwise_or.reduce([lead[:, 1] for lead in leads])
            data = np.vstack([lead[:, 0] for lead in leads] + [trigger]).astype(np.uint32)
            waveforms.append(self._waveform(base, "ECG", data, duration, learning))
        for name, block in signals.items():
            data = np.ascontiguousarray(block.T).astype(np.uint32)
            waveforms.append(self._waveform(base, name, data, duration, learning))
        return waveforms

    def _waveform(self, base: dict, name: str, data: np.ndarray, duration: int,
                  learning: bool) -> dict:
        channels, n = data.shape
        return {**base, "waveform_id": self.WAVEFORM_ID[name] + 5 * learning, "name": name,
                "channels": channels, "number_of_samples": n,
                "sample_time_us": duration * 100 / n, "trigger_channel": channels - 1,
                "data": data}

    # --- scan headers ----------------------------------------------------------------------------

    def _headers(self, fh, positions: np.ndarray,
                 shape: tuple[int, ...]) -> tuple[np.ndarray, dict[str, np.ndarray]]:
        """The ISMRMRD headers and the KEPT fields, one row per readout."""
        n, channels, samples = shape
        size = self.MDH_BYTES[self.version]
        raw = []
        for position in positions:
            fh.seek(int(position))
            raw.append(fh.read(size))
        mdh = np.frombuffer(b"".join(raw), dtype=self._mdh_dtype(), count=len(positions))
        headers = np.zeros(n, dtype=self.HEADER)
        headers["flags"] = mdh["eval_info_mask"]
        headers["measurement_uid"] = mdh["meas_uid"].astype(np.uint32)
        headers["scan_counter"] = mdh["scan_counter"]
        headers["acquisition_time_stamp"] = mdh["time_stamp"]
        headers["physiology_time_stamp"][:, 0] = mdh["pmu_time_stamp"]
        headers["number_of_samples"] = mdh["samples_in_scan"]
        headers["available_channels"] = channels
        headers["active_channels"] = mdh["used_channels"]
        headers["discard_pre"], headers["discard_post"] = mdh["cut_off"].T
        headers["center_sample"] = mdh["kspace_centre_column"]
        headers["position"] = mdh["slice_pos"]
        w, x, y, z = mdh["quaternion"].astype(np.float64).T
        headers["phase_dir"], headers["read_dir"], headers["slice_dir"] = (
            np.stack(direction, axis=-1) for direction in self.directions(x, y, z, w))
        if "ptab_pos" in mdh.dtype.names:
            headers["patient_table_position"] = mdh["ptab_pos"]
        else:  # VB: the table position along z only
            headers["patient_table_position"][:, 2] = mdh["ptab_pos_neg"]
        for (_, field), values in zip(self.COUNTERS, mdh["loop_counters"].T, strict=True):
            if field.startswith("user"):
                headers["idx"]["user"][:, int(field[4:])] = values
            else:
                headers["idx"][field] = values
        headers["idx"]["user"][:, 5] = mdh["kspace_centre_line"]
        headers["idx"]["user"][:, 6] = mdh["kspace_centre_partition"]
        ice = mdh["ice_program_para"][:, :8]
        headers["user_int"][:, : ice.shape[1]] = ice
        headers["user_float"][:, 0] = mdh["readout_offcentre"]
        headers["user_float"][:, 1] = mdh["time_since_last_rf"]
        return headers, {name: np.array(mdh[name], dtype=np.uint16)
                         for name in self.KEPT[self.version]}

    def _mdh_dtype(self) -> np.dtype:
        """The MDH fields of this version as one structured dtype."""
        column = 0 if self.version == "vb" else 1
        names, formats, offsets = [], [], []
        for name, fmt, *at in self.MDH:
            if at[column] is None:
                continue
            count, code = int(fmt[1:-1] or 1), self.NUMPY_CODES[fmt[-1]]
            names.append(name)
            formats.append((code, (count,)) if count > 1 else code)
            offsets.append(at[column])
        return np.dtype({"names": names, "formats": formats, "offsets": offsets,
                         "itemsize": self.MDH_BYTES[self.version]})

    @staticmethod
    def directions(a: Any, b: Any, c: Any, d: Any) -> tuple[tuple, tuple, tuple]:
        """The three direction cosines of a unit quaternion (a, b, c, d), as ISMRMRD derives
        them; called with the Siemens quaternion reordered to (x, y, z, w), the first result is
        the phase direction and the second the read direction (numbers or arrays alike)."""
        first = (1 - 2 * (b * b + c * c), 2 * (a * b + c * d), 2 * (a * c - b * d))
        second = (2 * (a * b - c * d), 1 - 2 * (a * a + c * c), 2 * (b * c + a * d))
        third = (2 * (a * c + b * d), 2 * (b * c - a * d), 1 - 2 * (a * a + b * b))
        return first, second, third

    # --- metadata --------------------------------------------------------------------------------

    def _meta(self, headers: np.ndarray, shape: tuple[int, ...], noise: bool = False) -> Meta:
        meta = Meta(self.vendor)
        protocol = self.vendor.get(self.protocol, {})
        for key, (buffer, field, divisor) in self.KEYS.items():
            if noise and key == "DwellTime":
                continue
            buffer = self.protocol if buffer == "Phoenix" else buffer
            value = self.vendor.get(buffer, {}).get(field)
            if value is None or value == "":
                continue
            inversion = protocol.get(self.INVERSION)
            if key == "InversionTime" and inversion == self.INVERSION_OFF:
                continue
            if key in self.POSITIVE_KEYS and not (isinstance(value, (int, float)) and value > 0):
                continue
            if isinstance(value, str) and field.split(".")[-1] in self.QUOTED:
                value = value.strip('"')
            if divisor is not None:
                if not isinstance(value, (int, float)):
                    continue
                value = value / divisor
            if key in self.INTEGER_KEYS and isinstance(value, float) and value.is_integer():
                value = int(value)
            if key in self.TEXT_KEYS:
                value = str(int(value)) if isinstance(value, float) else str(value)
            if key == "PatientSex":
                value = self.SEX.get(value) if isinstance(value, (int, float)) else None
                if value is None:  # 0: unknown or anonymised
                    continue
            meta.set(key, value, f"{self.SOURCE}: {buffer}/{field}", f"{buffer}/{field}")
        slab, images = protocol.get("sSliceArray.asSlice[0].dThickness"), protocol.get(
            "sKSpace.lImagesPerSlab")
        if protocol.get("sKSpace.ucDimension") == 4 and isinstance(slab, (int, float)) and images:
            meta.set("SliceThickness", slab / images, f"{self.SOURCE}: {self.protocol}/sSliceArray."
                     "asSlice[0].dThickness / sKSpace.lImagesPerSlab (3D: the slab per image)",
                     f"{self.protocol}/sKSpace.lImagesPerSlab")
        n, channels, samples = shape
        meta.set("NumberOfPoints", int(samples), "readout length, oversampling included")
        meta.set("NumberOfReceiveChannels", int(channels), "channels per readout")
        if "DwellTime" in meta:
            headers["sample_time_us"] = meta["DwellTime"] * 1e6
        if len(headers):
            meta.set("AcquisitionTime", TwixMrs.clock(headers["acquisition_time_stamp"]),
                     "twix scan headers: time stamp of the first readout")
        return meta

    def _encoding(self) -> dict:
        obj = self.twix[self.main]
        return {
            "dims": list(obj.dataDims),
            "size": [int(v) for v in obj.fullSize],
            "software_version": obj.softwareVersion,
        }
