####################################################################################################
#                                         ge_pfile_mrs.py                                          #
####################################################################################################
#                                                                                                  #
# Authors: J. P. Merkofer (j.p.merkofer@tue.nl)                                                    #
#                                                                                                  #
# Created: 16/11/26                                                                                #
#                                                                                                  #
# Purpose: GE P-file spectroscopy: the data block laid out per sequence, voxel geometry and keys,  #
#          from the rdb header fields (GeRdbHeader).                                               #
#                                                                                                  #
####################################################################################################

# The voxel geometry and the data layouts are adapted from spec2nii (William Clarke, BSD), which
# has them from the VESPA project (Duke University, BSD); both licences are reproduced in
# THIRD_PARTY_LICENSES.


#*************#
#   imports   #
#*************#
from __future__ import annotations

import math
import struct
from pathlib import Path
from typing import Any

import numpy as np

# own
from miox.readers import ge_rdb_fields
from miox.readers.base import Reader, ReaderError
from miox.readers.ge_rdb import GeRdbHeader
from miox.readers.philips_dicom_mrs import Spectrum


#**************************************************************************************************#
#                                          GePfileLayout                                           #
#**************************************************************************************************#
#                                                                                                  #
# Counts and geometry of the data block, as SIVIC's svkGEPFileMapper defines them (the layout      #
# spec2nii follows): coils from the receiver ranges of rh_dab, voxels from xcsi/ycsi/zcsi (one for #
# single voxel files; x and y swapped when the frequency direction is not 1), time points and      #
# dummy scans from the raw pass size. The voxel box: size from user8-10 (revision > 9; assigned to #
# the axis each direction cosine points along most) or roilen, centre user11-13, orientation from  #
# the corner points of the image header (third axis the negated cross product).                    #
#                                                                                                  #
#**************************************************************************************************#
class GePfileLayout:
    def __init__(self, hdr: Any, version: float):
        self.hdr, self.version = hdr, version

    @property
    def swap(self) -> bool:
        return self.hdr.rhi_freq_dir != 1

    @property
    def coils(self) -> int:
        return GeRdbHeader.receive_channels(vars(self.hdr))

    @property
    def voxels(self) -> np.ndarray:
        if self.hdr.rhr_rh_file_contents == 0:
            n = np.array([1, 1, 1])
        else:
            n = np.array([int(self.hdr.rhr_xcsi), int(self.hdr.rhr_ycsi), int(self.hdr.rhr_zcsi)])
        if self.swap:
            n[0], n[1] = n[1], n[0]
        return n

    @property
    def kspace_points(self) -> int:
        return int(np.prod(self.voxels))

    @property
    def time_points(self) -> int:
        hdr = self.hdr
        per_frame = float(self.coils) * 2 * float(hdr.rhr_rh_point_size) * float(
            hdr.rhr_rh_frame_size)
        points = int(float(hdr.rhr_rh_raw_pass_size) / per_frame - 1) / float(self.kspace_points)
        return int(points) if points > 0 else 1

    @property
    def dummy_scans(self) -> int:
        hdr = self.hdr
        word = 2 * hdr.rhr_rh_point_size * hdr.rhr_rh_frame_size
        rest = hdr.rhr_rh_raw_pass_size - self.coils * self.time_points * self.kspace_points * word
        return int(rest / word)

    @property
    def chop(self) -> bool:
        return math.ceil(self.hdr.rhi_nex) * self.hdr.rhi_numecho <= 1

    @property
    def is_2d(self) -> bool:
        dims = self.hdr.rhr_csi_dims
        if dims == 0:
            dims = sum(int(v >= 0) for v in (self.hdr.rhr_xcsi, self.hdr.rhr_ycsi,
                                             self.hdr.rhr_zcsi))
        return dims == 2

    @property
    def fov(self) -> np.ndarray:
        hdr, n = self.hdr, self.voxels
        if self.version > 9:
            third = hdr.rhi_user10 if self.is_2d else hdr.rhi_scanspacing * hdr.rhr_zcsi
            fov = np.array([hdr.rhi_dfov, hdr.rhi_dfov, third], float)
        else:
            fov = np.array([hdr.rhr_rh_user7, hdr.rhr_rh_user8, hdr.rhr_rh_user9], float)
        if self.version > 9 and n[0] != n[1]:  # anisotropic: the next powers of two
            xdim = int(pow(2, math.ceil(math.log(n[0], 2))))
            ydim = int(pow(2, math.ceil(math.log(n[1], 2))))
            resolution = hdr.rhi_dfov / max(xdim, ydim)
            fov[0], fov[1] = resolution * xdim, resolution * ydim
        elif self.swap:
            fov[0], fov[1] = fov[1], fov[0]
        return fov

    def voxel_spacing(self, from_fov: bool = False) -> np.ndarray:
        """user19 (revision > 9) for every axis where it is set, else FOV over voxels; the probe-sl
        CSI layout always takes the FOV."""
        user19 = self.hdr.rhi_user19
        if not from_fov and user19 > 0 and self.version > 9:
            return np.array([user19] * 3, float)
        return self.fov / self.voxels

    @property
    def dcos(self) -> np.ndarray:
        hdr = self.hdr
        dcos = np.zeros((3, 3))
        dcos[0] = [hdr.rhi_trhc_R - hdr.rhi_tlhc_R, hdr.rhi_trhc_A - hdr.rhi_tlhc_A,
                   hdr.rhi_trhc_S - hdr.rhi_tlhc_S]
        dcos[0] /= np.sqrt(np.sum(dcos[0] ** 2))
        dcos[1] = [hdr.rhi_brhc_R - hdr.rhi_trhc_R, hdr.rhi_brhc_A - hdr.rhi_trhc_A,
                   hdr.rhi_brhc_S - hdr.rhi_trhc_S]
        dcos[1] /= np.sqrt(np.sum(dcos[1] ** 2))
        dcos[2][0] = - dcos[0][1] * dcos[1][2] + dcos[0][2] * dcos[1][1]
        dcos[2][1] = - dcos[0][2] * dcos[1][0] + dcos[0][0] * dcos[1][2]
        dcos[2][2] = - dcos[0][0] * dcos[1][1] + dcos[0][1] * dcos[1][0]
        return dcos

    @property
    def box_centre(self) -> np.ndarray:
        return np.array([self.hdr.rhi_user11, self.hdr.rhi_user12, self.hdr.rhi_user13])

    @property
    def box_size(self) -> np.ndarray:
        size = np.zeros(3)
        if self.version > 9:
            dcos = self.dcos
            index = [int(np.argmax([abs(dcos[i][axis]) for i in range(3)])) for axis in range(3)]
            for axis, value in enumerate((self.hdr.rhi_user8, self.hdr.rhi_user9,
                                          self.hdr.rhi_user10)):
                size[index[axis]] = value
        else:
            size[:] = self.hdr.rhr_roilenx, self.hdr.rhr_roileny, self.hdr.rhr_roilenz
            if self.swap:
                size[0], size[1] = size[1], size[0]
        return size

    def affine(self) -> np.ndarray:
        """The single voxel's affine: box size along the direction cosines at the box centre."""
        affine = np.eye(4)
        dcos = self.dcos.T
        dcos[dcos == 0.0] = 0.0  # no -0.0
        affine[:3, :3] = dcos @ np.diag(self.box_size)
        affine[:3, 3] = self.box_centre
        return affine

    def affine_grid(self, spacing: np.ndarray) -> np.ndarray:
        """The spectroscopic imaging grid's affine: first voxel from the box centre."""
        dcos, n = self.dcos, self.voxels
        origin = self.box_centre.astype(float)
        for i in range(3):
            for j in range(3):
                origin[i] -= dcos[j][i] * spacing[j] * (n[j] / 2.0 - 0.5)
        affine = np.eye(4)
        rotation = dcos.T
        rotation[rotation == 0.0] = 0.0
        affine[:3, :3] = rotation @ np.diag(spacing)
        affine[:3, 3] = origin
        return affine


#**************************************************************************************************#
#                                          GePfileReading                                          #
#**************************************************************************************************#
#                                                                                                  #
# The data block, by layout. Standard (SIVIC; PROBE-P, PRESS CSI, sLASER): per coil the time       #
# points of every k-space position, integers of rh_point_size bytes as complex, a dummy FID        #
# skipped where the dummy scans (as many as coils, or coils x time points) fall, every other       #
# spectrum negated when chopped (nex x echoes <= 1), x and y swapped (y reversed) when the         #
# frequency direction is swapped; water references are the first 16 / nex (sLASER: user19) frames, #
# metabolites the following ones. Edited (MEGA, HERMES, HERCULES, J-PRESS; as Gannet and Osprey    #
# read it): coils x (rows x echoes) frames x points after the data offset, frame 0 a noise         #
# readout, then user19 reference and user4 / nex metabolite frames per echo; scaled and sign-      #
# alternated as GELoad scales them; several echoes (or the edit waveform set) become the edit      #
# dimension. Revisions whose header table lacks the echo, average and frame counts: those at the   #
# offsets of ge_rdb_fields.COUNTS, checked against the table's own fields.                         #
#                                                                                                  #
#**************************************************************************************************#
class GePfileReading:
    WORDS = {4: "i4", 2: "i2"}  # sample size in bytes: integer type

    def __init__(self, path: Path, hdr: Any, version: float, endian: str):
        self.path, self.hdr, self.endian, self.version = path, hdr, endian, version
        self.layout = GePfileLayout(hdr, version)
        self.header_end = max(offset + struct.calcsize(fmt)
                              for _, offset, fmt in ge_rdb_fields.layout(version))
        self.notes: list[str] = []

    @property
    def data_offset(self) -> int:
        """Where the data start: stated from revision 11 on; before, the data fill the end of the
        file."""
        if hasattr(self.hdr, "rhr_rdb_hdr_off_data"):
            return self.hdr.rhr_rdb_hdr_off_data
        layout, hdr = self.layout, self.hdr
        spectrum = hdr.rhr_rh_frame_size * 2 * hdr.rhr_rh_point_size
        per_coil = layout.kspace_points * spectrum * layout.time_points
        per_coil += int(layout.dummy_scans * spectrum / layout.coils)
        return self.path.stat().st_size - per_coil * layout.coils

    def _check(self, expected: int) -> None:
        """A ReaderError for samples of a size not read here, or for a file that holds fewer than
        the ``expected`` bytes of the layout after its header and data offset."""
        size = self.hdr.rhr_rh_point_size
        if size not in self.WORDS:
            raise ReaderError(f"{self.path.name}: samples of {size} bytes (rhr_rh_point_size); "
                              "2 or 4 are read")
        present = self.path.stat().st_size - max(self.data_offset, self.header_end)
        if present < expected:
            raise ReaderError(f"{self.path.name}: truncated: the layout states {expected} data "
                              f"bytes, the file holds {max(present, 0)}")

    def _words(self, count: int, handle) -> np.ndarray:
        words = np.fromfile(handle, dtype=self.WORDS[self.hdr.rhr_rh_point_size], count=count)
        if self.endian != "little":
            words.byteswap(True)
        return words

    def standard(self, unsuppressed: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(raw, unsuppressed, suppressed), each (x, y, z, time points, coils, points)."""
        layout, hdr = self.layout, self.hdr
        if min(layout.voxels) < 1:
            raise ReaderError(f"{self.path.name}: the spectroscopic imaging grid "
                              f"{layout.voxels.tolist()} (rhr_xcsi, ycsi, zcsi) holds no voxel")
        if not hdr.rhr_rh_frame_size > 0:
            raise ReaderError(f"{self.path.name}: frame size (rhr_rh_frame_size) "
                              f"{hdr.rhr_rh_frame_size}: no points per frame")
        coils, times, points = layout.coils, layout.time_points, hdr.rhr_rh_frame_size
        fid = points * 2
        per_coil = layout.kspace_points * fid * hdr.rhr_rh_point_size * times
        per_coil += int(layout.dummy_scans * fid * hdr.rhr_rh_point_size / coils)
        self._check(per_coil * coils)
        n = layout.voxels
        data = np.zeros((n[0], n[1], n[2], times, coils, points), np.complex64)
        chop = -1 if layout.chop else 1
        position = 0
        with open(self.path, "rb") as handle:
            handle.seek(self.data_offset)
            for coil in range(coils):
                words = self._words(int(per_coil / hdr.rhr_rh_point_size), handle)
                values = words.astype(np.float32)
                offset = 0
                for time in range(times):
                    if self._dummy(position, coil, time):
                        offset += fid
                        position += fid
                    for index in range(layout.kspace_points):
                        x, y, z = self._xyz(index)
                        if layout.chop:
                            chop *= -1
                        data[x, y, z, time, coil, :] = chop * values[offset:offset + fid].view(
                            np.complex64)
                        offset += fid
                        position += fid
        return data, data[:, :, :, :unsuppressed], data[:, :, :, unsuppressed:]

    def _dummy(self, offset: int, coil: int, time: int) -> bool:
        layout = self.layout
        dummies, coils, times = layout.dummy_scans, layout.coils, layout.time_points
        fid = self.hdr.rhr_rh_frame_size * 2
        if dummies == coils:
            between = layout.kspace_points * fid * times
            offset -= coil * fid
            if time > 1:
                offset -= fid
        elif dummies == coils * times:
            between = layout.kspace_points * fid
            offset -= coil * fid + (coil + time) * fid
        elif dummies == 0:
            return False
        else:
            raise ReaderError(f"{self.path.name}: {dummies} dummy scans for {coils} coils and "
                              f"{times} time points: where they lie in the data is not known")
        return offset % between == 0

    def _xyz(self, index: int) -> tuple[int, int, int]:
        n = self.layout.voxels
        z = int(index / (n[0] * n[1]))
        if self.layout.swap:
            return int((index - z * n[0] * n[1]) / n[1]), n[1] - int(index % n[1]) - 1, z
        return int(index % n[0]), int((index - z * n[0] * n[1]) / n[0]), z

    def _counts(self) -> list:
        """Echoes, averages, frames and the acquired x and y resolution (ge_rdb_fields.COUNTS).
        Where the revision's table lacks them they are read at the offsets of later revisions and
        must agree with the table's own fields: echoes with numecho, averages with nex, the x
        resolution with the frame size, the y resolution with the frames and one baseline, and the
        frames of all coils with the raw pass size; else a ReaderError names what did not hold."""
        hdr = self.hdr
        if all(hasattr(hdr, name) for name, _, _ in ge_rdb_fields.COUNTS):
            return [getattr(hdr, name) for name, _, _ in ge_rdb_fields.COUNTS]
        prefix = ">" if self.endian == "big" else "<"
        with open(self.path, "rb") as handle:
            head = handle.read(max(offset + struct.calcsize(fmt)
                                   for _, offset, fmt in ge_rdb_fields.COUNTS))
        counts = [struct.unpack_from(prefix + fmt, head, offset)[0]
                  for _, offset, fmt in ge_rdb_fields.COUNTS]
        echoes, nex, frames, points, rows = counts
        coils, word = self.layout.coils, 2 * hdr.rhr_rh_point_size
        failed = [text for holds, text in (
            (echoes == hdr.rhi_numecho, f"rh_nechoes {echoes} is not numecho {hdr.rhi_numecho}"),
            (nex == hdr.rhi_nex, f"rh_navs {nex} is not nex {hdr.rhi_nex:g}"),
            (points == hdr.rhr_rh_frame_size,
             f"rh_da_xres {points} is not the frame size {hdr.rhr_rh_frame_size}"),
            (rows == frames + 1, f"rh_da_yres {rows} is not rh_nframes {frames} + 1"),
            (points * rows * echoes * coils * word == hdr.rhr_rh_raw_pass_size,
             f"{points} x {rows} x {echoes} echoes x {coils} coils x {word} bytes is not the raw "
             f"pass size {hdr.rhr_rh_raw_pass_size}"),
        ) if not holds]
        if failed:
            raise ReaderError(
                f"{self.path.name}: the header table of revision {self.version:g} holds no echo, "
                "average or frame counts, and those at the offsets of later revisions "
                f"(pfile-tools) do not hold: {'; '.join(failed)}")
        self.notes.append(
            f"rh_nechoes, rh_navs, rh_nframes, rh_da_xres, rh_da_yres not in the header table of "
            f"revision {self.version:g}: read at the offsets of later revisions (pfile-tools), "
            "checked against numecho, nex, the frame size and the raw pass size")
        return counts

    def edited(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(raw, unsuppressed, suppressed): raw (1, 1, 1, points, frames, coils); the others
        (1, 1, 1, points, coils, frames[, conditions])."""
        hdr = self.hdr
        echoes, nex, frames, points, rows = self._counts()
        for name, value in (("echoes (rhr_rh_nechoes)", echoes), ("averages (rhr_rh_navs)", nex)):
            if not value > 0:
                raise ReaderError(f"{self.path.name}: number of {name} {value}: the frames "
                                  "cannot be counted")
        data_frames, ref_frames = hdr.rhr_rh_user4 / nex, int(hdr.rhr_rh_user19)
        coils, cv24 = self.layout.coils, hdr.rhi_user24
        total = rows * echoes
        self._check(int(points * 2 * total * coils) * hdr.rhr_rh_point_size)
        with open(self.path, "rb") as handle:
            handle.seek(self.data_offset)
            words = self._words(int(points * 2 * total * coils), handle)
        values = words.astype(np.float32).view(np.complex64)
        raw = np.swapaxes(values.reshape((1, 1, 1, coils, total, points)), -1, -3)
        if echoes == 1:
            if int(data_frames + ref_frames) != frames:
                scale = 1
                data_frames *= nex
                ref_frames = int(frames - data_frames)
            else:
                scale = 1 / nex
            unsuppressed = raw[:, :, :, :, 1:ref_frames + 1, :] * scale
            suppressed = raw[:, :, :, :, ref_frames + 1:, :] * scale / 2
        else:
            if int(data_frames + ref_frames) != frames:
                scale, scale_water, alternate = nex / 2, nex, 1
                data_frames *= nex
                ref_frames = frames - data_frames
            else:
                scale, scale_water, alternate = 1 / nex, 1, 0
            if total != (data_frames + ref_frames + 1) * echoes:
                raise ReaderError("frames of the edited P-file do not add up: total != (data + "
                                  "reference + 1) x echoes")
            unsuppressed = self._frames(raw, ref_frames, 0, echoes, total, cv24, alternate,
                                        points, coils) * scale_water
            suppressed = self._frames(raw, data_frames, ref_frames, echoes, total, cv24,
                                      alternate, points, coils) * scale
        if echoes == 1 and hdr.rhi_user19 == 0:
            suppressed[:, :, :, :, 0::2, :] *= np.exp(1j * np.pi)
            unsuppressed[:, :, :, :, 0::2, :] *= np.exp(1j * np.pi)
            return (raw, np.moveaxis(unsuppressed, (4, 5), (5, 4)),
                    np.moveaxis(suppressed, (4, 5), (5, 4)))
        echoes = max(echoes, 2)
        split = []
        for block in (unsuppressed, suppressed):
            stacked = np.stack([block[:, :, :, :, e::echoes, :] for e in range(echoes)], axis=-1)
            split.append(np.moveaxis(stacked, (4, 5), (5, 4)))
        return raw, split[0], split[1]

    @staticmethod
    def _frames(raw, count, first, echoes, total, cv24, alternate, points, coils) -> np.ndarray:
        """``count`` frames per echo from frame 1 + ``first`` of each echo block, sign
        alternated unless cv24 >= 16384."""
        x1, x2 = np.meshgrid(np.arange(count), np.arange(echoes))
        x1, x2 = x1.T.ravel(), x2.T.ravel()
        sign = np.ones_like(x1) if cv24 >= 16384 else (-1) ** (alternate * x1)
        sign = np.moveaxis(np.broadcast_to(sign, (1, 1, 1, points, coils, sign.size)), -1, -2)
        index = (1 + first + (total / echoes) * x2 + x1).astype(int)
        return raw[:, :, :, :, index, :] * sign


#**************************************************************************************************#
#                                           GePfileMrs                                             #
#**************************************************************************************************#
#                                                                                                  #
# The datasets of a spectroscopy P-file by its sequence (psd name, lower case, of a path its last  #
# part; a name ending in gaba is gaba; HBCD with a PRESS protocol is HBCD PRESS). PROBE-P and its  #
# kin: metabolites and water references (_ref), DIM_COIL x DIM_DYN; HBCD PRESS stores user19 water #
# frames, then user4 metabolite frames (checked by their amplitudes). sLASER: TxOffset -2 ppm      #
# (metabolites, eddy-current references) or 0 (8 references: the unsuppressed OVS-free ones,       #
# _ref_no_ovs). oSLASER one echo: water frames 0, 1, 4, 5 _quant, 2, 3, 6, 7 _ecc. Edited          #
# sequences: DIM_COIL x DIM_DYN x DIM_EDIT, two conditions with the edit pulses of user20-22       #
# (offsets in Hz, duration in µs; the lower offset is ON, stored first or second) unless the       #
# waveform user19 is 19 (HERMES, HERCULES). HBCD2 (ISTHMUS): after the noise readout, blocks of    #
# one reference and 32 transients: the first block's reference at 80 ms, then 35 ms and 80 ms      #
# alternating; the first block's transients short TE, the rest HERCULES (A to D in turn, whole     #
# sets of four). Spectroscopic imaging (PROBE-P, PROBE-sL, sLASER CNI, PRESS CSI): k-space Fourier #
# transformed (shifted) along x, y, z. Keys from the header in s, Hz, degrees; the nucleus from    #
# the frequency over the field strength (GeRdbHeader.nucleus; 1H when the field strength is 0,     #
# left out when no nucleus matches). oSLASER with other than 8 water frames: one _ref.             #
# Spectroscopic imaging of several time points: DIM_COIL x DIM_DYN. no_layout names why a sequence #
# has no layout here (the P-file reader then gives its frames as acquired).                        #
#                                                                                                  #
#**************************************************************************************************#
class GePfileMrs:
    STANDARD = ("probe-p", "probe-s", "probe-p_ach", "presscsi", "fidcsi", "presscsi_nfl",
                "epsi_3d_24", "fidall", "mrs-press")
    SLASER = ("oslaser", "slaser_cni", "slaser", "probe-sl")
    EDITED = ("jpress", "jpress_ac", "gaba", "hbcd", "hbcd1", "hbcd2", "probe-p-mega_rml",
              "repress7")
    CSI = ("probe-p", "probe-sl", "slaser_cni", "presscsi")
    SINGLE_VOXEL = ("mrs-press", "probe-p", "probe-s", "probe-p_ach", "slaser", "probe-sl",
                    "hbcd2", "hbcd", "jpress", "jpress_ac", "gaba", "probe-p-mega_rml",
                    "repress7", "oslaser")  # and slaser_cni with one echo
    HERCULES_PULSES = {"A": {"PulseOffset": [4.58, 1.90], "PulseDuration": 0.02},
                       "B": {"PulseOffset": [4.18, 1.90], "PulseDuration": 0.02},
                       "C": {"PulseOffset": 4.58, "PulseDuration": 0.02},
                       "D": {"PulseOffset": 4.18, "PulseDuration": 0.02}}
    SEX = {1: "M", 2: "F"}

    def __init__(self, path: Path, hdr: Any, version: float, endian: str):
        self.path, self.hdr = path, hdr
        self.reading = GePfileReading(path, hdr, version, endian)
        self.layout = self.reading.layout
        self.encoding = self.header_encoding(hdr)
        self.psdname = self.text(hdr.rhi_psdname)
        self.psd, self.hbcd_press = self.sequence(hdr)

    @classmethod
    def recognises(cls, hdr: Any) -> bool:
        """Whether the sequence has a layout here: PROBE-P and its kin, the edited sequences,
        oSLASER and PROBE-sL with any echo count, the other sLASER sequences with one echo, and
        every HBCD variant."""
        psd, _ = cls.sequence(hdr)
        if psd in cls.STANDARD + cls.EDITED or psd in ("oslaser", "probe-sl"):
            return True
        return psd in cls.SLASER and hdr.rhi_numecho == 1 or psd.startswith("hbcd")

    @classmethod
    def sequence(cls, hdr: Any) -> tuple[str, bool]:
        """(sequence, HBCD PRESS): the psd name in lower case (of a path its last part), a name
        ending in gaba as gaba, HBCD with a PRESS protocol as mrs-press."""
        encoding = cls.header_encoding(hdr)
        psd = hdr.rhi_psdname.decode(encoding, errors="replace").lower().rsplit("/", 1)[-1]
        protocol = hdr.rhs_se_desc.decode(encoding, errors="replace").lower()
        hbcd_press = psd == "hbcd" and "press" in protocol
        return "gaba" if psd.endswith("gaba") else "mrs-press" if hbcd_press else psd, hbcd_press

    @staticmethod
    def header_encoding(hdr: Any) -> str:
        """UTF-8 where it decodes the psd name, protocol and patient name, else ISO-8859-1, which
        decodes any bytes."""
        try:
            for value in (hdr.rhi_psdname, hdr.rhs_se_desc, hdr.rhe_patname):
                value.decode("utf-8")
        except UnicodeDecodeError:
            return "ISO-8859-1"
        return "utf-8"

    def text(self, value: bytes) -> str:
        return value.decode(self.encoding, errors="replace")

    @property
    def dwelltime(self) -> float:
        width = self.hdr.rhr_spectral_width
        if not width > 0:
            raise ReaderError(f"{self.path.name}: spectral width {width} Hz "
                              "(rhr_spectral_width): no dwell time")
        return 1 / width

    # --- datasets --------------------------------------------------------------------------------

    @property
    def single_voxel(self) -> bool:
        return np.prod(self.layout.voxels) == 1

    @property
    def affine(self) -> np.ndarray:
        """The voxel of a single-voxel file, the grid of a spectroscopic imaging one."""
        if self.single_voxel:
            return self.layout.affine()
        from_fov = self.psd == "probe-sl" and self.hdr.rhi_numecho > 1
        return self.layout.affine_grid(self.layout.voxel_spacing(from_fov=from_fov))

    def _reading(self) -> str | None:
        """How the data block is read: standard, slaser (standard with user19 water frames) or
        edited; None for a sequence with no reading here."""
        psd, numecho = self.psd, self.hdr.rhi_numecho
        if psd in self.STANDARD or (psd == "probe-sl" and numecho > 1):
            return "standard"
        if psd in self.SLASER and numecho == 1:
            return "slaser"
        if psd in self.EDITED or psd == "oslaser":
            return "edited"
        return None

    def no_layout(self) -> str | None:
        """Why the datasets of the sequence cannot be laid out here (no reading of its data
        block, no spectroscopic imaging or single-voxel layout), or None."""
        psd, numecho = self.psd, self.hdr.rhi_numecho
        if self._reading() is None:
            return f"no layout for {self.psdname} with {numecho} echoes"
        if not self.single_voxel:
            return None if psd in self.CSI else ("no spectroscopic imaging layout for "
                                                 f"{self.psdname}")
        if psd in self.SINGLE_VOXEL or (psd == "slaser_cni" and numecho == 1):
            return None
        return f"no single-voxel processing for {self.psdname}"

    def spectra(self) -> list[Spectrum]:
        """The datasets, each with its dwell time and affine."""
        psd, numecho, hdr = self.psd, self.hdr.rhi_numecho, self.hdr
        reason = self.no_layout()
        if reason:
            raise ReaderError(f"{self.path.name}: {reason}")
        reading = self._reading()
        if reading == "standard":
            if not hdr.rhi_nex:
                raise ReaderError(f"{self.path.name}: number of excitations (rhi_nex) 0: the "
                                  "water reference frames (16 / nex) cannot be counted")
            raw, water, metab = self.reading.standard(int(16 / hdr.rhi_nex))
        elif reading == "slaser":
            raw, water, metab = self.reading.standard(int(hdr.rhr_rh_user19))
        else:
            raw, water, metab = self.reading.edited()
        if not self.single_voxel:
            return self._noted(self._csi(raw))
        order = [0, 1, 2, 5, 4, 3]  # to (x, y, z, points, coils, frames)
        if psd in ("mrs-press", "probe-p", "probe-s", "probe-p_ach"):
            spectra = self._probe_p(raw, np.transpose(metab, order), np.transpose(water, order))
        elif psd in ("oslaser", "slaser_cni") and numecho == 1:
            spectra = self._oslaser(np.transpose(metab, order), np.transpose(water, order))
        elif psd in ("slaser", "probe-sl"):
            spectra = self._slaser(np.transpose(metab, order), np.transpose(water, order))
        elif psd == "hbcd2":
            spectra = self._isthmus(raw)
        else:  # hbcd, jpress, jpress_ac, gaba, probe-p-mega_rml, repress7, oslaser
            spectra = self._edited(metab, water)
        empty = [self.path.stem + s.name for s in spectra if not s.data.size]
        spectra = [s for s in spectra if s.data.size]
        for spectrum in spectra if empty else ():
            spectrum.notes.append(f"{', '.join(empty)} left out: the header states no frames "
                                  "for it")
        return self._noted(spectra)

    def _noted(self, spectra: list[Spectrum]) -> list[Spectrum]:
        note = self.nucleus()[1]
        notes = self.reading.notes + ([note] if note else [])
        for spectrum in spectra:
            spectrum.notes.extend(notes)
        return spectra

    def _spectrum(self, suffix: str, data: np.ndarray, values: dict, tags: tuple = (),
                  notes: list | None = None) -> Spectrum:
        """One dataset, named by its suffix to the file name, with the file's dwell time and
        affine."""
        return Spectrum(suffix, data, self.dwelltime, self.affine, values, tags,
                        [] if notes is None else notes)

    def _probe_p(self, raw, metab, water) -> list[Spectrum]:
        notes = []
        if self.hbcd_press:
            water_frames, metab_frames = int(self.hdr.rhr_rh_user19), int(self.hdr.rhr_rh_user4)
            order = [0, 1, 2, 5, 4, 3]
            if water_frames + metab_frames == raw.shape[3]:
                water = np.transpose(raw[:, :, :, :water_frames], order)
                metab = np.transpose(raw[:, :, :, water_frames:], order)
            else:
                notes.append(f"HBCD PRESS: {water_frames} water + {metab_frames} metabolite "
                             f"frames do not make the {raw.shape[3]} frames; split at 16 / nex")
        tags = ("DIM_COIL", "DIM_DYN")
        return [self._spectrum("", metab, self.values(True), tags, notes),
                self._spectrum("_ref", water, self.values(False), tags, list(notes))]

    def _oslaser(self, metab, water) -> list[Spectrum]:
        if not np.isclose(self.hdr.rhr_rh_user19, 8.0):
            return [self._spectrum("_ref", water, self.values(False), self._default_tags(water)),
                    self._spectrum("", metab, self.values(True), self._default_tags(metab))]
        quant, ecc = water[..., [0, 1, 4, 5]], water[..., [2, 3, 6, 7]]
        return [self._spectrum("_quant", quant, self.values(False), self._default_tags(quant)),
                self._spectrum("_ecc", ecc, self.values(False), self._default_tags(ecc)),
                self._spectrum("", metab, self.values(True), self._default_tags(metab))]

    def _slaser(self, metab, water) -> list[Spectrum]:
        values = dict(self.values(True), TxOffset=(-2.0, None))
        ecc = dict(self.values(False), TxOffset=(-2.0, None))
        spectra = [self._spectrum("", metab, values, self._default_tags(metab))]
        if not np.isclose(self.hdr.rhr_rh_user19, 8.0):
            return spectra + [self._spectrum("_ref_ecc", water, ecc, self._default_tags(water))]
        quant = dict(self.values(False), TxOffset=(0.0, None))
        return spectra + [
            self._spectrum("_ref_ecc", water[..., [0, 1, 4, 5]], ecc, self._default_tags(water)),
            self._spectrum("_ref_no_ovs", water[..., [2, 3, 6, 7]], quant,
                           self._default_tags(water))]

    @staticmethod
    def _default_tags(data: np.ndarray) -> tuple:
        return ("DIM_COIL", "DIM_DYN", "DIM_INDIRECT_0")[:max(data.ndim - 4, 0)]

    def _edited(self, metab, water) -> list[Spectrum]:
        spectra = []
        for suffix, data, suppressed in (("", metab, True), ("_ref", water, False)):
            values, tags = self.values(suppressed), ("DIM_COIL", "DIM_DYN")
            if data.ndim == 7:
                edit, pulses = self._editing(data)
                tags += (edit,)
                if pulses is not None:
                    values["EditPulse"] = (pulses, None)
            spectra.append(self._spectrum(suffix, data, values, tags))
        return spectra

    def _editing(self, data: np.ndarray) -> tuple:
        """The edit dimension's tag and, for two conditions, the edit pulses: the first condition
        stored has user20's offset, the second user21's (duration user22); the one at the lower
        frequency is ON (the edited resonance's partner lies below water, the OFF pulse mirrors
        it above)."""
        hdr = self.hdr
        if data.shape[-1] != 2 or hdr.rhi_user19 == 19.0:
            return "DIM_EDIT", None
        mhz = float(hdr.rhr_rh_ps_mps_freq * 1e-7)
        duration = hdr.rhi_user22 if hdr.rhi_user22 > 0 else 16000
        first, second = ({"PulseOffset": offset / mhz, "PulseDuration": duration / 1e6}
                         for offset in (hdr.rhi_user20, hdr.rhi_user21))
        conditions = ["ON", "OFF"] if hdr.rhi_user20 <= hdr.rhi_user21 else ["OFF", "ON"]
        pulses = dict(zip(conditions, (first, second), strict=True))
        edit = ("DIM_EDIT", "MEGA-EDITED j-difference editing, two conditions",
                {"EditCondition": conditions})
        return edit, pulses

    def _isthmus(self, raw: np.ndarray) -> list[Spectrum]:
        """HBCD2: 80 ms HERCULES, 35 ms PRESS and the water references of each."""
        raw = raw[:, :, :, :, 1:, :]  # the first readout is noise
        mask = np.ones(raw.shape[4], dtype=bool)
        mask[::33] = False
        mask[:33] = False
        edited = raw[:, :, :, :, mask, :]
        notes = []
        if edited.shape[4] % 4 != 0:  # a scan that was stopped: whole sets of four only
            complete = edited.shape[4] // 4 * 4
            notes.append(f"80 ms HERCULES: {edited.shape[4]} averages cut to {complete}")
            edited = edited[:, :, :, :, :complete, :]
        shape = list(edited.shape)
        shape[4] //= 4
        conditions = np.zeros(shape + [4], dtype=np.complex128)
        for c in range(4):
            conditions[..., c] = edited[:, :, :, :, c::4, :]
        hercules = ("DIM_EDIT", None, {"EditCondition": ["A", "B", "C", "D"]})
        long_te, short_te = (0.080, None), (0.035, None)
        return [
            self._spectrum("_edited", conditions, dict(
                self.values(True), EchoTime=long_te, EditPulse=(self.HERCULES_PULSES, None)),
                ("DIM_DYN", "DIM_COIL", hercules), notes),
            self._spectrum("_short_te", raw[:, :, :, :, 1:33, :],
                           dict(self.values(True), EchoTime=short_te), ("DIM_DYN", "DIM_COIL")),
            self._spectrum("_ref_edited", raw[:, :, :, :, 0::66, :],
                           dict(self.values(False), EchoTime=long_te), ("DIM_DYN", "DIM_COIL")),
            self._spectrum("_ref_short_te", raw[:, :, :, :, 33::66, :],
                           dict(self.values(False), EchoTime=short_te), ("DIM_DYN", "DIM_COIL")),
        ]

    def _csi(self, raw: np.ndarray) -> list[Spectrum]:
        data = np.transpose(raw, [0, 1, 2, 5, 4, 3])
        if data.shape[5] == 1:
            data = data.squeeze(axis=5)
        for axis in range(3):
            data = np.fft.fftshift(np.fft.fft(data, axis=axis), axes=axis)
        notes = ["k-space Fourier transformed along x, y, z (fftshift); the grid's orientation is "
                 "not checked against another export of the scan"]
        tags = ("DIM_COIL", "DIM_DYN") if data.ndim == 6 else ("DIM_COIL",)
        return [self._spectrum("", data, self.values(True), tags, notes)]

    # --- keys ------------------------------------------------------------------------------------

    def nucleus(self) -> tuple[str | None, str | None]:
        """The nucleus of the frequency over the field strength (GeRdbHeader.nucleus), and a note
        where it is taken as 1H for want of a field strength or left out for want of a match."""
        hdr = self.hdr
        if not hdr.rhe_magstrength:
            return "1H", "field strength 0 in the header: nucleus taken as 1H"
        nucleus = GeRdbHeader.nucleus(hdr.rhr_rh_ps_mps_freq, hdr.rhe_magstrength)
        if nucleus is None:
            ratio = hdr.rhr_rh_ps_mps_freq * 1e-7 / (hdr.rhe_magstrength / 10000.0)
            return None, f"{ratio:.2f} MHz/T matches no known nucleus: the nucleus is left out"
        return nucleus, None

    def values(self, water_suppressed: bool) -> dict:
        """Standard keys: (value, header field)."""
        hdr = self.hdr
        frequency = float(hdr.rhr_rh_ps_mps_freq) / 1e7
        nucleus = self.nucleus()[0]
        values = {
            "SpectrometerFrequency": ([frequency], "rhr_rh_ps_mps_freq"),
            **({"ResonantNucleus": ([nucleus], "rhe_magstrength")} if nucleus else {}),
            "EchoTime": (float(hdr.rhi_te) / 1e6, "rhi_te"),
            "RepetitionTime": (float(hdr.rhi_tr) / 1e6, "rhi_tr"),
            "ExcitationFlipAngle": (float(hdr.rhi_mr_flip), "rhi_mr_flip"),
            "WaterSuppressed": (water_suppressed, None),
            "Manufacturer": ("GE", None),
            "DwellTime": (self.dwelltime, "rhr_spectral_width"),
            **Reader.conversion(),
            "OriginalFile": ([self.path.name], None),
            "kSpace": ([False, False, False], None),
        }
        for key, name in (("ManufacturersModelName", "rhe_ex_sysid"),
                          ("DeviceSerialNumber", "rhe_uniq_sys_id"),
                          ("SoftwareVersions", "rhe_ex_verscre"),
                          ("InstitutionName", "rhe_hospname"), ("RxCoil", "rhi_cname"),
                          ("SequenceName", "rhi_psdname"), ("ProtocolName", "rhs_se_desc"),
                          ("PatientName", "rhe_patname"), ("PatientDoB", "rhe_dateofbirth")):
            values[key] = (self.text(getattr(hdr, name)), name)
        if hdr.rhi_ti:  # 0: no inversion
            values["InversionTime"] = (float(hdr.rhi_ti) / 1e6, "rhi_ti")
        if hdr.rhe_patsex in self.SEX:  # 0: not entered
            values["PatientSex"] = (self.SEX[hdr.rhe_patsex], "rhe_patsex")
        return values
