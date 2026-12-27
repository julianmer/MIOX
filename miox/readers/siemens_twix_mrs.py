####################################################################################################
#                                       siemens_twix_mrs.py                                        #
####################################################################################################
#                                                                                                  #
# Authors: J. P. Merkofer (j.p.merkofer@tue.nl)                                                    #
#                                                                                                  #
# Created: 17/11/26                                                                                #
#                                                                                                  #
# Purpose: Siemens twix spectroscopy: the data streams pyMapVBVD reads, laid out per sequence,     #
#          with the voxel or grid geometry and the keys of the measurement header.                 #
#                                                                                                  #
####################################################################################################


#*************#
#   imports   #
#*************#
from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import numpy as np

# own
from miox.readers.base import Reader, ReaderError
from miox.readers.philips_dicom_mrs import Spectrum
from miox.readers.siemens_rda import SiemensRdaReader


#**************************************************************************************************#
#                                            SiemensGsl                                            #
#**************************************************************************************************#
#                                                                                                  #
# The slice classification and read/phase directions of Siemens' GSL library (fGSLClassOri,        #
# fGSLCalcPRS): a normal is sagittal, coronal or transverse by its largest component, ties going   #
# to transverse before coronal before sagittal; the phase direction is perpendicular to the normal #
# and to one patient axis (x for transverse slices, z for coronal and sagittal ones), turned about #
# the normal by the in-plane rotation, and read = normal x phase. Adapted from spec2nii (William   #
# Clarke, BSD; licence reproduced in THIRD_PARTY_LICENSES).                                        #
#                                                                                                  #
#**************************************************************************************************#
class SiemensGsl:
    SAGITTAL, CORONAL, TRANSVERSE = 0, 1, 2

    @classmethod
    def orientation(cls, normal) -> int:
        s, c, t = (abs(float(v)) for v in normal)
        sc, st, ct = np.isclose(s, c), np.isclose(s, t), np.isclose(c, t)
        if ((sc and st) or (sc and s < t) or (st and s > c) or (ct and c > s)
                or (s > c and s < t) or (s < c and c < t) or (s < t and t > c)
                or (c < t and t > s)):
            return cls.TRANSVERSE
        if ((sc and s > t) or (st and s < c) or (s < c and c > t) or (s > t and s < c)
                or (s < t and t < c)):
            return cls.CORONAL
        if ((ct and c < s) or (s > c and s > t) or (c > t and c < s) or (c < t and t < s)):
            return cls.SAGITTAL
        raise ReaderError(f"invalid slice orientation: normal {list(normal)}")

    @classmethod
    def directions(cls, normal, rotation: float) -> tuple[np.ndarray, np.ndarray]:
        """(phase, read) direction vectors of a slice normal and in-plane rotation (radians)."""
        gs = np.asarray(normal, dtype=float)
        orientation = cls.orientation(gs)
        gp = np.zeros(3)
        if orientation == cls.TRANSVERSE:
            norm = np.sqrt(1.0 / (gs[1] * gs[1] + gs[2] * gs[2]))
            gp[1], gp[2] = gs[2] * norm, -gs[1] * norm
        elif orientation == cls.CORONAL:
            norm = np.sqrt(1.0 / (gs[0] * gs[0] + gs[1] * gs[1]))
            gp[0], gp[1] = gs[1] * norm, -gs[0] * norm
        else:
            norm = np.sqrt(1.0 / (gs[0] * gs[0] + gs[1] * gs[1]))
            gp[0], gp[1] = -gs[1] * norm, gs[0] * norm
        gr = cls._cross(gs, gp)
        gp = np.cos(rotation) * gp - np.sin(rotation) * gr
        return gp, cls._cross(gs, gp)

    @staticmethod
    def _cross(a: np.ndarray, b: np.ndarray) -> np.ndarray:
        return np.array([a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2],
                         a[0] * b[1] - a[1] * b[0]])


#**************************************************************************************************#
#                                             TwixMrs                                              #
#**************************************************************************************************#
#                                                                                                  #
# Spectroscopy of one twix measurement. The measurement is a grid (MRSI) when the final matrix     #
# holds more than one voxel, unlocalised when the sequence is ``fid``, else a single voxel. A      #
# stream (pyMapVBVD, squeezed, oversampling kept) is conjugated (NIfTI-MRS stores the conjugate of #
# the scanner's FIDs) and tagged by its loop counters: Cha DIM_COIL, Ave, Set and Rep DIM_DYN, Eco #
# DIM_EDIT (VB: Set and Rep DIM_DYN), any other DIM_USER_n. The scan is the first dataset, what is #
# stored with it follows in stored order. A grid's stream is k-space: returned as stored (_kspace; #
# phase encodes x, y, z, kSpace true), with a note. Any other stream than the scan (image: phase   #
# correction, noise, ...) is (points, coils, frames) for every sequence, a noise stream without    #
# dwell time (not stated for the noise scan; noted); the rules below lay out the scan. XA product  #
# sequences (svs_se, svs_st, svs_slaser) and Columbia's sLASER (svs_slaser_cu*, as FID-A reads it) #
# keep reference scans in the first Phs index: split off as _ref, unsuppressed water (their all-   #
# zero transients left out). Sequences laid out by their own rules: MEGA, HERMES and HERCULES      #
# (mgs_svs_ed; smm_svs_herc on XA) split the transients into 2 or 4 edit conditions by the         #
# sequence mode (WIP alFree[7]) with the edit pulses of WIP adFree[8-11]; WIP 859 (svs_edit_859*), #
# WIP 529 (svs_edit_529) and CMRR's eja_svs_mslaser and eja_svs_mpress keep their two MEGA         #
# conditions on a counter of their own, named DIM_EDIT: WIP 859 on Ide and WIP 529 on Eco, ON      #
# first, CMRR on Eco, each condition named by its own pulse (Spec_MEGA_Freq1 = WIP adFree[2], and  #
# adFree[3]): ON below water (4.7 ppm), OFF above, unnamed unless one lies on each side; their     #
# edit pulses as Gannet and Osprey read them (WIP 859: ON adFree[7], OFF mirrored about adFree[9]; #
# WIP 529, as Gannet reads it: ON adFree[0], OFF mirrored about adFree[2]; CMRR: adFree[2] and     #
# adFree[3]; the block spelt sWiPMemBlock on VB); HYPER / ISTHMUS into its two water references,   #
# short-TE PRESS and HERCULES blocks, of what is stored (XA50/60 smm_svs_isthmus_gls with its      #
# receiver phase corrected); svs_slaser(voi)_dkd(2) into the scan and its RF-off reference blocks  #
# by lAutoRefScanMode, kept whole (noted) where the stream does not hold the lAverages transients  #
# and the references. Geometry: the VoI (grids: the slice) normal, in-plane rotation, field of     #
# view and position plus the table offset, turned into DICOM directions by the GSL rules; grids as #
# the scanner's DICOM orders them (readout mirrored for sagittal and transverse slices, read and   #
# phase swapped for transverse ones; the position at the grid corner, half a voxel in). Keys from  #
# the Meas buffer (VB to VE) or MeasYaps and Dicom (XA), times in s; AcquisitionTime is the time   #
# stamp of the first readout stored (scan headers: 2.5 ms steps from midnight; the scanner's DICOM #
# states the same time on VE).                                                                     #
#                                                                                                  #
#**************************************************************************************************#
class TwixMrs:
    TAGS = {
        "vb": {"Cha": "DIM_COIL", "Set": "DIM_DYN", "Rep": "DIM_DYN"},
        "vd": {"Cha": "DIM_COIL", "Ave": "DIM_DYN", "Set": "DIM_DYN", "Rep": "DIM_DYN",
               "Eco": "DIM_EDIT"},
    }
    SEX = {1.0: "F", 2.0: "M", 3.0: "O"}  # Meas PatientSex
    XA_PRODUCT = ("svs_se", "svs_st", "svs_slaser")
    ENCODES = ("Lin", "Phs", "Par", "Seg")  # the phase-encoding counters of a grid
    KSPACE = ("k-space, not reconstructed: the spatial dimensions hold the phase-encoding steps "
              "as stored ({counters}), not voxels, the readout oversampled; the affine is the "
              "final grid's")
    NO_FOV = 10000.0  # mm: a voxel without stated size
    NOISE_DWELL = "noise: the dwell time of the noise scan is not stated, left unset"
    HYPER = (  # block, name suffix
        ("35ms Water Reference", "_ref_short_te"), ("80ms Water Reference", "_ref_edited"),
        ("35ms PRESS", "_short_te"), ("80ms HERCULES", "_edited"))
    HYPER_EDITED_TE = 0.080
    WATER = 4.7  # ppm
    MM_PER_M = 1000.0
    TICK = 2.5e-3  # s: the scan headers count time stamps in these, from midnight
    HYPER_TX_OFFSET = -1.7  # ppm, the metabolite blocks
    HYPER_TRANSIENTS = 264  # four cycles of 66
    ISTHMUS_PHASE = [0, 0, 0, 0, 180, 180, 180, 180, 0, 0, 0, 0, 180, 180, 180, 180,
                     180, 180, 180, 180, 0, 0, 0, 0, 180, 180, 180, 180, 0, 0, 0, 0]  # degrees

    def __init__(self, twix, path: Path):
        self.twix, self.path = twix, path
        self.hdr = twix["hdr"]
        self.yaps = self.hdr["MeasYaps"]
        self.notes: list[str] = []

    # --- measurement -----------------------------------------------------------------------------

    @property
    def software(self) -> str:
        """'xa' or 'vx' (VA to VE)."""
        version = str(self.hdr["Dicom"]["SoftwareVersions"])
        if re.search(r"syngo MR XA\d{2}", version):
            return "xa"
        if re.search(r"syngo MR [A-Z]\d{2}", version):
            return "vx"
        raise ReaderError(f"unknown Siemens software version: {version}")

    @property
    def sequence(self) -> str:
        return str(self.hdr["Meas"].get("tSequenceString", ""))

    @property
    def sequence_file(self) -> str:
        return str(self.hdr["Meas"].get("tSequenceFileName", ""))

    def matrix(self, key: str) -> int:
        """lFinalMatrixSize<key>, 0 where unset."""
        value = self.hdr["Meas"].get(f"lFinalMatrixSize{key}")
        return int(value) if value else 0

    @property
    def kind(self) -> str:
        """'mrsi', 'fid' (unlocalised) or 'svs'."""
        if self.sequence == "fid":
            return "fid"
        phase, read, slices = (self.matrix(k) for k in ("Phase", "Read", "Slice"))
        voxels = (slices or 1) * phase * read if phase and read else (slices or 1)
        return "mrsi" if voxels > 1 else "svs"

    @property
    def grid(self) -> list[int]:
        """Final matrix (phase, read, slice), 1 where unset."""
        return [self.matrix(k) or 1 for k in ("Phase", "Read", "Slice")]

    def dwelltime(self, oversampled: bool = False) -> float:
        """Of a single voxel's points as stored; of a grid's without the oversampling, unless
        ``oversampled``."""
        dwelltime = self.yaps[("sRXSPEC", "alDwellTime", "0")] / 1e9
        return dwelltime * 2 if self.kind == "mrsi" and not oversampled else dwelltime

    # --- streams ---------------------------------------------------------------------------------

    def spectra(self, stream: str) -> list[Spectrum]:
        """The datasets of one stream, named after the file (and ``_<stream>`` but for image)."""
        affine = self.affine()
        values = self.values(stream)
        if self.kind == "mrsi":
            spectra = [self._kspace(stream, affine, values)]
        elif stream != "image":
            spectra = [self._plain(stream, affine, values)]
        else:
            spectra = self._single(stream, affine, values)
        suffix = "" if stream == "image" else f"_{stream}"
        for s in spectra:
            s.name = self.path.stem + s.name + suffix
            if stream == "noise":
                s.dwelltime = None
                s.notes.append(self.NOISE_DWELL)
            if len(s.tags) < s.data.ndim - 4:
                raise ReaderError(f"{s.name}: {s.data.ndim - 4} dimensions after the points, "
                                  f"{len(s.tags)} with a counter")
        return spectra

    def _stream(self, stream: str) -> tuple[np.ndarray, list[str], dict]:
        """A stream as stored (points, counters...), its counters and their tags."""
        source = self.twix[stream]
        source.flagRemoveOS, source.squeeze = False, True
        data = source[""]
        dims = list(source.sqzDims)
        if dims[0] != "Col":
            raise ReaderError(f"stream '{stream}': Col is not the first dimension ({dims})")
        return data, dims[1:], self.TAGS[source.softwareVersion]

    def _kspace(self, stream: str, affine: np.ndarray, values: dict) -> Spectrum:
        """A grid's stream as stored, not reconstructed: the phase-encoding counters in stored
        order as x, y and z, then the points and the other counters."""
        data, order, defaults = self._stream(stream)
        encodes = [c for c in order if c in self.ENCODES]
        others = [c for c in order if c not in self.ENCODES]
        if len(encodes) > 3 or len(others) > 3:
            raise ReaderError(f"stream '{stream}': k-space of {len(encodes)} phase-encoding and "
                              f"{len(others)} other counters ({order})")
        data = np.transpose(data.conj(), [order.index(c) + 1 for c in encodes] + [0]
                            + [order.index(c) + 1 for c in others])
        data = data.reshape(data.shape[:len(encodes)] + (1,) * (3 - len(encodes))
                            + data.shape[len(encodes):])
        stated = [i < len(encodes) for i in range(3)]
        note = self.KSPACE.format(counters=", ".join(encodes) or "none")
        return Spectrum("_kspace", data, self.dwelltime(oversampled=True), affine,
                        values | {"kSpace": (stated, None)}, self._tags(others, defaults),
                        [note])

    def _plain(self, stream: str, affine: np.ndarray, values: dict) -> Spectrum:
        """A stream as (points, coils, frames): every counter but Cha one frame axis in stored
        order, left out for a single frame."""
        data, order, _ = self._stream(stream)
        data = data.conj()
        data = np.moveaxis(data, order.index("Cha") + 1, 1) if "Cha" in order else data[:, None]
        data = data.reshape(data.shape[:2] + (-1,))
        if data.shape[2] == 1:
            data = data[:, :, 0]
        return Spectrum("", data.reshape((1, 1, 1) + data.shape), self.dwelltime(), affine,
                        values, ("DIM_COIL", "DIM_DYN")[: data.ndim - 1])

    @staticmethod
    def _tags(order: list[str], defaults: dict) -> tuple:
        """The tag of each counter, DIM_USER_n for one without."""
        tags, user = [], 0
        for counter in order:
            if counter in defaults:
                tags.append(defaults[counter])
            else:
                tags.append(f"DIM_USER_{user}")
                user += 1
        return tuple(tags)

    def _single(self, stream: str, affine: np.ndarray, values: dict) -> list[Spectrum]:
        """A single voxel or unlocalised stream: (points, counters...) laid out per sequence, the
        scan before the references stored with it."""
        data, order, defaults = self._stream(stream)
        if self.kind == "svs" and self._isthmus_phase_error():
            data = self._isthmus_phase(data)
        data = data.conj()
        dwelltime = self.dwelltime()
        reference = None
        if "Phs" in order and (self.software == "xa" and self.sequence in self.XA_PRODUCT
                               or "svs_slaser_cu" in self.sequence_file.lower()):
            data, reference, order = self._xa_reference(data, order)
        tags, values = self._named_conditions(data, order, list(self._tags(order, defaults)),
                                              values)

        def one(name, array, keys, dim_tags) -> Spectrum:
            return Spectrum(name, array.reshape((1, 1, 1) + array.shape), dwelltime, affine,
                            keys, tuple(dim_tags[: array.ndim - 1]))

        ref = []
        if reference is not None:
            ref_tags = ["DIM_COIL", "DIM_DYN"] if "Cha" in order else ["DIM_DYN"]
            ref = [one("_ref", reference, values | {"WaterSuppressed": (False, None)}, ref_tags)]
        if self.kind == "fid":
            return self._split(data, order, tags, one, values) + ref
        file = self.sequence_file
        if self.sequence == "mgs_svs_ed" or (self.software == "xa" and "smm_svs_herc" in file
                                             and not self._hyper()):
            data, values, tags = self._edited(data, values, tags)
            order = order[:-1] + ["Edit"] + order[-1:]  # the conditions before the transients
        elif self._hyper():
            spectra = []
            for suffix, block, block_values, block_tags in self._hyper_blocks(data, values, tags):
                if block.ndim <= 4:
                    spectra.append(one(suffix, block, block_values, block_tags))
                else:
                    self.notes.append(f"HYPER / ISTHMUS block {suffix} left out: "
                                      f"{block.ndim - 1} dimensions after the points")
            return spectra + ref
        elif re.search(r"svs_slaser(voi)?_dkd", file, re.IGNORECASE):
            return [Spectrum(suffix, block, dwelltime, affine, values,
                             tuple(tags[: block.ndim - 4]))
                    for suffix, block in self._slaser_dkd(data)] + ref
        return self._split(data, order, tags, one, values) + ref

    @staticmethod
    def _split(data, order, tags, one, values) -> list[Spectrum]:
        """One dataset, or one per index of the counters beyond the three NIfTI-MRS holds."""
        if data.ndim <= 4:
            return [one("", data, values, tags)]
        spectra = []
        for index in np.ndindex(data.shape[4:]):
            name = "".join(f"_{order[3 + i]}{n:03d}" for i, n in enumerate(index))
            spectra.append(one(name, data[(slice(None),) * 4 + index], values, tags))
        return spectra

    def _xa_reference(self, data: np.ndarray, order: list[str]) -> tuple:
        """XA product sequences and Columbia's sLASER: the first Phs index holds the reference
        scans, returned as (points[, coils], transients) without the all-zero transients."""
        axis = order.index("Phs") + 1
        reference = np.take(data, 0, axis=axis)
        counters = [c for c in order if c != "Phs"]
        if data.shape[axis] == 2:
            data, order = np.take(data, 1, axis=axis), counters
        else:
            data = np.take(data, range(1, data.shape[axis]), axis=axis)
        lead = 1
        if "Cha" in counters:
            reference = np.moveaxis(reference, counters.index("Cha") + 1, 1)
            lead = 2
        reference = reference.reshape(reference.shape[:lead] + (-1,))
        stored = reference.any(axis=tuple(range(lead)))
        return data, reference[..., stored], order

    # --- sequences -------------------------------------------------------------------------------

    @property
    def _wip_block(self) -> str:
        """The WIP memory block as the header spells it: sWiPMemBlock on VB, sWipMemBlock after."""
        vb = any(key[:1] == ("sWiPMemBlock",) for key in self.hdr["Phoenix"])
        return "sWiPMemBlock" if vb else "sWipMemBlock"

    def _wip(self, kind: str, index: int, fallback: Any = KeyError) -> Any:
        key = (self._wip_block, kind, str(index))
        if fallback is KeyError:
            return self.hdr["Phoenix"][key]
        return self.hdr["Phoenix"].get(key, fallback)

    def _edited(self, data: np.ndarray, values: dict, tags: list) -> tuple:
        """MEGA (mode 0), HERMES (1, 2, 4) and HERCULES (3): the transients split into the edit
        conditions, the condition the faster index."""
        mode = self._wip("alFree", 7, 0.0)
        if mode not in (0.0, 1.0, 2.0, 3.0, 4.0):
            raise ReaderError(f"unknown edit sequence mode {mode}")
        duration = self._wip("alFree", 12, None)
        duration = duration / 1e6 if duration else duration
        off = self._wip("adFree", 11, [])
        p1 = self._wip("adFree", 8)
        p2, p3 = (None, None) if mode == 0.0 else (self._wip("adFree", i) for i in (9, 10))
        abcd = ["A", "B", "C", "D"]
        modes = {
            0.0: ("MEGA-EDITED j-difference editing, two conditions", ["ON", "OFF"],
                  [p1, off], duration),
            1.0: ("HERMES j-difference editing, GABA GSH, four conditions", abcd,
                  [p1, off, p2, [p1, p2]], 0.02),
            2.0: ("HERMES j-difference editing, GABA GSH EtOH, four conditions", abcd,
                  [[p1, p3], off, [p2, p3], [p1, p2]], 0.02),
            3.0: ("HERCULES j-difference editing, four conditions", abcd,
                  [[p1, p2], [off, p2], p1, off], 0.02),
            4.0: ("HERMES j-difference editing, GABA LAC, four conditions", abcd,
                  [p1, off, p2, [p1, p2]], 0.02),
        }
        info, conditions, pulses, length = modes[mode]
        pulse = {c: {"PulseOffset": p, "PulseDuration": length}
                 for c, p in zip(conditions, pulses, strict=True)}
        data = self._conditions(data, len(conditions))
        tags = list(tags)
        tags.insert(data.ndim - 3, ("DIM_EDIT", info, {"EditCondition": conditions}))
        return data, values | {"EditPulse": (pulse, "Phoenix/sWipMemBlock.adFree[8]")}, tags

    def _named_conditions(self, data: np.ndarray, order: list[str], tags: list,
                          values: dict) -> tuple[list, dict]:
        """MEGA scans storing their two conditions on a counter of their own: WIP 859
        (svs_edit_859*) ON then OFF on Ide, the ON pulse at WIP adFree[7], the OFF one mirrored
        about adFree[9]; WIP 529 (svs_edit_529) likewise on Eco, about adFree[2] from adFree[0]
        (as Gannet reads it); CMRR's eja_svs_mslaser and eja_svs_mpress on Eco, their pulses at
        Spec_MEGA_Freq1 (adFree[2]) and adFree[3], each named by its own: ON below water, OFF
        above; unnamed unless one lies on each side (pulses as Gannet and Osprey read them, in
        ppm). The universal sequence (mgs_svs_ed, also named svs_edit_859*_univ) is laid out by
        _edited."""
        name = re.split(r"[\\/]", self.sequence_file)[-1].lower()
        block = f"Phoenix/{self._wip_block}"
        wip = re.search(r"edit_(859|529)", name)
        if wip and self.sequence != "mgs_svs_ed":
            counter, at, about = {"859": ("Ide", 7, 9), "529": ("Eco", 0, 2)}[wip[1]]
            conditions, source = ["ON", "OFF"], f"{block}.adFree[{at}]"
            on, centre = self._wip("adFree", at, None), self._wip("adFree", about, None)
            pulses = [on, 2 * centre - on] if None not in (on, centre) else None
        elif re.search(r"eja_svs_m(slaser|press)", name):
            counter, source = "Eco", f"{block}.adFree[2]"
            pulses = [self._wip("adFree", 2, None), self._wip("adFree", 3, None)]
            conditions = ["ON" if pulse < self.WATER else "OFF" for pulse in pulses
                          if pulse is not None]
        else:
            return tags, values
        if counter not in order or data.shape[order.index(counter) + 1] != 2 or \
                sorted(conditions) != ["OFF", "ON"]:
            return tags, values
        tags[order.index(counter)] = ("DIM_EDIT", "MEGA-EDITED j-difference editing, two "
                                      "conditions", {"EditCondition": conditions})
        if pulses is not None:
            pulse = {c: {"PulseOffset": p} for c, p in zip(conditions, pulses, strict=True)}
            values = values | {"EditPulse": (pulse, source)}
        return tags, values

    @staticmethod
    def _conditions(data: np.ndarray, n: int) -> np.ndarray:
        """The last axis (transients) as (conditions, rest), the condition changing fastest."""
        shape = data.shape[:-1] + (n, -1)
        return data.T.reshape(shape[::-1]).T

    def _hyper(self) -> bool:
        return any(x in self.sequence_file for x in ("smm_svs_herc_hyper", "svs_isthmus"))

    def _hyper_blocks(self, data: np.ndarray, values: dict, tags: list) -> list[tuple]:
        """HYPER / ISTHMUS (transients last): water references every 66th transient from 33 (short
        TE) and from 0 (80 ms), PRESS transients 1 to 32, HERCULES the rest but every 33rd, its
        conditions A to D in turn. The two scans, then the references as stored."""
        short_te = self._wip("alFree", 6) / 1e6
        duration = self._wip("alFree", 12) / 1e6
        p1, p2, p4 = (self._wip("adFree", i) for i in (8, 9, 11))
        if data.shape[-1] < self.HYPER_TRANSIENTS:
            self.notes.append(f"HYPER / ISTHMUS: {data.shape[-1]} of {self.HYPER_TRANSIENTS} "
                              "transients stored, the blocks hold what is stored")
        mask = np.ones(data.shape[-1], dtype=bool)
        mask[::33], mask[:33] = False, False
        edited = data[..., mask]
        complete = edited.shape[-1] // 4 * 4
        if complete < edited.shape[-1]:
            self.notes.append(f"HERCULES block: {edited.shape[-1] - complete} transients of an "
                              "incomplete set of four conditions left out")
        edited = edited[..., :complete]
        pulse = {"A": {"PulseOffset": [p1, p2], "PulseDuration": duration},
                 "B": {"PulseOffset": [p4, p2], "PulseDuration": duration},
                 "C": {"PulseOffset": p1, "PulseDuration": duration},
                 "D": {"PulseOffset": p4, "PulseDuration": duration}}
        edited = self._conditions(edited, 4)
        edited_tags = list(tags)
        edited_tags.insert(edited.ndim - 3, ("DIM_EDIT", f"Hyper - {self.HYPER[3][0]}",
                                             {"EditCondition": ["A", "B", "C", "D"]}))
        water = {"WaterSuppressed": (False, None), "TxOffset": (0.0, None)}
        metabolites = {"WaterSuppressed": (True, None), "TxOffset": (self.HYPER_TX_OFFSET, None)}
        te = "Phoenix/sWipMemBlock.alFree[6]"
        return [
            (self.HYPER[2][1], data[..., 1:33],
             values | metabolites | {"EchoTime": (short_te, te)}, tags),
            (self.HYPER[3][1], edited,
             values | metabolites | {"EchoTime": (self.HYPER_EDITED_TE, None),
                                     "EditPulse": (pulse, "Phoenix/sWipMemBlock.adFree[8]")},
             edited_tags),
            (self.HYPER[1][1], data[..., 0::66],
             values | water | {"EchoTime": (self.HYPER_EDITED_TE, None)}, tags),
            (self.HYPER[0][1], data[..., 33::66], values | water | {"EchoTime": (short_te, te)},
             tags),
        ]

    def _isthmus_phase_error(self) -> bool:
        """XA50/60 smm_svs_isthmus_gls acquires its HERCULES transients with a wrong receiver
        phase (fixed in smm_svs_isthmus_gls2)."""
        version = str(self.hdr["Dicom"]["SoftwareVersions"])
        name = re.split(r"[\\/]", self.sequence_file)[-1]
        return any(v in version for v in ("XA50", "XA60")) and name == "smm_svs_isthmus_gls"

    def _isthmus_phase(self, data: np.ndarray) -> np.ndarray:
        """(points[, coils], transients): the HERCULES transients (34 to 263 but every 33rd, as far
        as stored) turned back by the receiver phase pattern."""
        phase = np.tile(self.ISTHMUS_PHASE, 224 // len(self.ISTHMUS_PHASE)) * (np.pi / 180)
        index = np.arange(34, self.HYPER_TRANSIENTS)
        index = index[index % 33 != 0]
        stored = index < data.shape[-1]
        data = data.copy()
        data[..., index[stored]] *= np.exp(-1j * phase[stored])
        return data

    def _slaser_dkd(self, data: np.ndarray) -> list[tuple[str, np.ndarray]]:
        """svs_slaser(voi)_dkd(2): scan mode 8 places lAutoRefScanNo RF-off and then RF-, gradient-
        and OVS-off references before and after the lAverages transients, mode 2 (dkd2) RF-off
        references with VAPOR and OVS off; mode 1 and others, and a stream that does not hold
        that many transients, keep the stream whole."""
        mode = self.yaps.get(("sSpecPara", "lAutoRefScanMode"))  # the protocol leaves out a 0
        name = self.sequence_file.lower()
        whole = [("", data.reshape((1, 1, 1) + data.shape))]
        if mode == 1.0:
            return whole
        dkd = re.search(r"svs_slaser(voi)?_dkd2?$", name)
        if not (dkd and mode == 8.0) and not (re.search(r"svs_slaser(voi)?_dkd2", name)
                                             and mode == 2.0):
            return whole
        refs = int(self.yaps[("sSpecPara", "lAutoRefScanNo")])
        transients = int(self.yaps[("lAverages",)])
        blocks = 4 if mode == 8.0 else 2
        expected = transients + blocks * refs
        if data.shape[-1] != expected:
            self.notes.append(f"{self.sequence_file}: {data.shape[-1]} transients stored, "
                              f"{expected} expected ({transients} and {blocks} blocks of {refs} "
                              "references): the stream kept whole, the references not split off")
            return whole
        shape = (1, 1, 1) + data.shape[:2] + (-1,)
        if mode == 8.0:
            start = 2 * refs
            off = np.concatenate((np.arange(refs), np.arange(-2 * refs, -refs)))
            all_off = np.concatenate((np.arange(refs, 2 * refs), np.arange(-refs, 0)))
            return [("", data[..., start:start + transients].reshape(shape)),
                    ("_rf_off", data[..., off].reshape(shape)),
                    ("_rf_grads_ovs_off", data[..., all_off].reshape(shape))]
        off = np.concatenate((np.arange(refs), np.arange(-refs, 0)))
        return [("", data[..., refs:refs + transients].reshape(shape)),
                ("_vapor_ovs_rfoff", data[..., off].reshape(shape))]

    # --- geometry --------------------------------------------------------------------------------

    def _pick(self, grid: bool, slice_key: tuple, voi_key: tuple, default: Any) -> Any:
        """The slice's value (grids), else the VoI's, else ``default``."""
        slice_key = ("sSliceArray", "asSlice", "0") + slice_key
        if grid and slice_key in self.yaps:
            return self.yaps[slice_key]
        return self.yaps.get(("sSpecPara", "sVoI") + voi_key, default)

    def normal(self, grid: bool) -> np.ndarray:
        """The slice normal of a grid, the VoI's of a voxel; sagittal where none is stated."""
        normal = np.array([self._pick(grid, ("sNormal", d), ("sNormal", d), 0.0)
                           for d in ("dSag", "dCor", "dTra")], dtype=float)
        if not normal.any():  # unlocalised
            normal[0] = 1.0
        return normal

    def affine(self) -> np.ndarray:
        groups = self.yaps.get(("sGroupArray", "asGroup", "0", "nSize"))
        if groups is not None and groups != 1.0:
            raise ReaderError("slice-selective spectroscopy with more than one slice")
        grid = self.kind == "mrsi"
        normal = self.normal(grid)
        rotation = self._pick(grid, ("dInPlaneRot",), ("dInPlaneRot",), 0.0)
        slice_fov = ("sSliceArray", "asSlice", "0", "dReadoutFOV")
        if grid and slice_fov in self.yaps:
            read_fov = self.yaps[slice_fov]
            phase_fov = self.yaps[("sSliceArray", "asSlice", "0", "dPhaseFOV")]
        elif ("sSpecPara", "sVoI", "dReadoutFOV") in self.yaps:
            read_fov = self.yaps[("sSpecPara", "sVoI", "dReadoutFOV")]
            phase_fov = self.yaps[("sSpecPara", "sVoI", "dPhaseFOV")]
        else:
            read_fov = phase_fov = self.NO_FOV
        thickness = self._pick(grid, ("dThickness",), ("dThickness",), self.NO_FOV)
        position = np.array([self._pick(grid, ("sPosition", d), ("sPosition", d), 0.0)
                             for d in ("dSag", "dCor", "dTra")], dtype=float)
        position += [self.yaps.get((f"lScanRegionPos{d}",), 0.0) for d in ("Sag", "Cor", "Tra")]
        phase, read = SiemensGsl.directions(normal, rotation)
        if not grid:
            return SiemensRdaReader.grid_affine(np.concatenate([read, phase]), position,
                                                [phase_fov, read_fov, thickness], 1, False)
        n_phase, n_read, n_slice = self.grid
        if n_slice > 1:  # 3D: the first slice's centre, the slice spacing
            position = position - normal * (thickness / 2 - thickness / n_slice / 2)
            thickness = thickness / n_slice
        orientation = SiemensGsl.orientation(normal)
        if orientation == SiemensGsl.TRANSVERSE:
            read = -read
            row, column = read, phase
            spacing = [phase_fov / n_phase, read_fov / n_read]
            corner = position - row * read_fov / 2 - column * phase_fov / 2
        else:
            if orientation == SiemensGsl.SAGITTAL:
                read = -read
            row, column = phase, read
            spacing = [read_fov / n_read, phase_fov / n_phase]
            corner = position - row * phase_fov / 2 - column * read_fov / 2
        return SiemensRdaReader.grid_affine(np.concatenate([row, column]), corner,
                                            spacing + [thickness], n_slice, True)

    # --- keys ------------------------------------------------------------------------------------

    @classmethod
    def clock(cls, ticks: np.ndarray) -> str:
        """The time of day of the first readout stored, from the scan headers' time stamps."""
        hours, rest = divmod(float(np.min(ticks)) * cls.TICK, 3600)
        minutes, seconds = divmod(rest, 60)
        return f"{int(hours):02d}:{int(minutes):02d}:{seconds:09.6f}"

    def values(self, stream: str) -> dict:
        """Standard keys: (value, header field)."""
        if self.software == "xa":
            values = self._values_xa()
        else:
            try:
                values = self._values_vx()
            except KeyError:  # some VX headers are written the XA way
                values = self._values_xa()
        meas, config = self.hdr["Meas"], self.hdr["Config"]
        dicom = self.hdr["Dicom"]
        te = self.hdr["Phoenix"].get(("alTE", "0"))
        serial = dicom.get("DeviceSerialNumber")
        sequence_file = config.get("SequenceFileName")
        stated = {
            "EchoTime": (None if te is None else te * 1e-6, "Phoenix/alTE[0]"),
            "Manufacturer": (dicom.get("Manufacturer"), "Dicom/Manufacturer"),
            "ManufacturersModelName": (dicom.get("ManufacturersModelName"),
                                       "Dicom/ManufacturersModelName"),
            "DeviceSerialNumber": (None if serial is None else self._text(serial),
                                   "Dicom/DeviceSerialNumber"),
            "SoftwareVersions": (dicom.get("SoftwareVersions"), "Dicom/SoftwareVersions"),
            "InstitutionName": (dicom.get("InstitutionName"), "Dicom/InstitutionName"),
            "SequenceName": (meas.get("tSequenceString"), "Meas/tSequenceString"),
            "ProtocolName": (dicom.get("tProtocolName"), "Dicom/tProtocolName"),
            **Reader.conversion(),
            "OriginalFile": ([Path(self.twix[stream].filename).name], None),
            "kSpace": ([False, False, False], None),
            "PulseSequenceFile": (None if sequence_file is None else
                                  {"Value": sequence_file, "Description": "Sequence binary path."},
                                  "Config/SequenceFileName"),
        }
        values |= {key: entry for key, entry in stated.items() if entry[0] is not None}
        if "InstitutionAddress" in dicom:
            values["InstitutionAddress"] = (dicom["InstitutionAddress"],
                                            "Dicom/InstitutionAddress")
        if "PatientBirthDay" in meas:
            values["PatientDoB"] = (self._text(meas["PatientBirthDay"]), "Meas/PatientBirthDay")
        if "tICEProgramName" in meas:
            values["IceProgramFile"] = ({"Value": meas["tICEProgramName"],
                                         "Description": "Reconstruction binary path."},
                                        "Meas/tICEProgramName")
        try:
            values["PatientWeight"] = (float(meas["flUsedPatientWeight"]),
                                       "Meas/flUsedPatientWeight")
        except (KeyError, ValueError):
            pass
        age, height = dicom.get("flPatientAge"), meas.get("flPatientHeight")
        if isinstance(age, (int, float)) and age > 0:  # 0: not stated
            values["PatientAge"] = (int(age) if float(age).is_integer() else float(age),
                                    "Dicom/flPatientAge")
        if isinstance(height, (int, float)) and height > 0:
            values["PatientHeight"] = (height / self.MM_PER_M, "Meas/flPatientHeight")
        if "TxCoil" not in values and dicom.get("TransmittingCoil"):
            values["TxCoil"] = (str(dicom["TransmittingCoil"]), "Dicom/TransmittingCoil")
        ticks = np.asarray(self.twix[stream].timestamp).reshape(-1)
        if ticks.size:
            values["AcquisitionTime"] = (self.clock(ticks), None)
        rx = (("sCoilSelectMeas", "aRxCoilSelectData", "0", "asList", "0", "sCoilElementID",
               "tCoilID"), ("asCoilSelectMeas", "0", "asList", "0", "sCoilElementID", "tCoilID"))
        key = next((k for k in rx if k in self.yaps), None)
        if key is not None:
            values["RxCoil"] = (str(self.yaps[key]).strip('"'),
                                f"MeasYaps/{self.protocol_key(key)}")
        inversion = self.yaps.get(("alTI", "0"))
        if isinstance(inversion, (int, float)) and inversion > 0:  # 0: no inversion
            values["InversionTime"] = (inversion * 1e-6, "MeasYaps/alTI[0]")
        return values

    def _values_vx(self) -> dict:
        """Frequency and nucleus from the Meas buffer (a KeyError where it holds neither), the
        other keys where it states them."""
        meas = self.hdr["Meas"]
        offset = meas.get("dDeltaFrequency", 0.0)
        values = {
            "SpectrometerFrequency": ([meas["Frequency"] / 1e6], "Meas/Frequency"),
            "ResonantNucleus": ([meas["ResonantNucleus"]], "Meas/ResonantNucleus"),
            "TxOffset": (0.0 if offset == "" else offset, "Meas/dDeltaFrequency"),
        }
        tr = next((k for k in ("TR_Time", "TR") if k in meas), None)
        if tr is not None:
            values["RepetitionTime"] = (float(meas[tr] / 1e6), f"Meas/{tr}")
        if "FlipAngle" in meas:
            values["ExcitationFlipAngle"] = (float(meas["FlipAngle"]), "Meas/FlipAngle")
        for key in ("PatientPosition", "PatientName"):
            if key in meas:
                values[key] = (meas[key], f"Meas/{key}")
        sex = self.SEX.get(meas.get("PatientSex"))
        if sex is not None:
            values["PatientSex"] = (sex, "Meas/PatientSex")
        return values

    def _values_xa(self) -> dict:
        meas = self.hdr["Meas"]
        nucleus = str(self.yaps[("sTXSPEC", "asNucleusInfo", "0", "tNucleus")]).strip('"')
        offset = self.yaps.get(("sSpecPara", "dDeltaFrequency"), 0.0)
        tr, flip = self.yaps.get(("alTR", "0")), self.yaps.get(("adFlipAngleDegree", "0"))
        stated = {
            "SpectrometerFrequency": ([self.hdr["Dicom"]["lFrequency"] / 1e6], "Dicom/lFrequency"),
            "ResonantNucleus": ([nucleus], "MeasYaps/sTXSPEC.asNucleusInfo[0].tNucleus"),
            "RepetitionTime": (None if tr is None else float(tr / 1e6), "MeasYaps/alTR[0]"),
            "ExcitationFlipAngle": (None if flip is None else float(flip),
                                    "MeasYaps/adFlipAngleDegree[0]"),
            "TxOffset": (0.0 if offset == "" else offset, "MeasYaps/sSpecPara.dDeltaFrequency"),
            "PatientPosition": (meas.get("tPatientPosition"), "Meas/tPatientPosition"),
            "PatientName": (meas.get("tPatientName"), "Meas/tPatientName"),
        }
        values = {key: entry for key, entry in stated.items() if entry[0] is not None}
        sex = self.SEX.get(meas.get("PatientSex"))
        if sex is not None:
            values["PatientSex"] = (sex, "Meas/PatientSex")
        tx = ("sCoilSelectMeas", "aTxCoilSelectData", "0", "asList", "0", "sCoilElementID",
              "tCoilID")
        if tx in self.yaps:
            values["TxCoil"] = (str(self.yaps[tx]).strip('"'), f"MeasYaps/{self.protocol_key(tx)}")
        return values

    @staticmethod
    def _text(value: Any) -> str:
        """A header number as text: integers without the '.0' of a float."""
        if isinstance(value, float) and value.is_integer():
            return str(int(value))
        return str(value)

    @staticmethod
    def protocol_key(key) -> str:
        """Tuple keys in Siemens notation: ``('alTE', '0')`` becomes ``alTE[0]``."""
        if not isinstance(key, tuple):
            return str(key)
        return "".join(f"[{p}]" if p.isdigit() else f".{p}" for p in key).lstrip(".")
