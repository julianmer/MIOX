####################################################################################################
#                                       uih_ismrmrd_mrs.py                                         #
####################################################################################################
#                                                                                                  #
# Authors: J. P. Merkofer (j.p.merkofer@tue.nl)                                                    #
#                                                                                                  #
# Created: 30/11/26                                                                                #
#                                                                                                  #
# Purpose: UIH spectroscopy stored as ISMRMRD raw data: the single voxel scan with its water       #
#          references and noise, and CSI grids.                                                    #
#                                                                                                  #
####################################################################################################


#*************#
#   imports   #
#*************#
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


#**************************************************************************************************#
#                                           UihSpectrum                                            #
#**************************************************************************************************#
#                                                                                                  #
# One dataset of a UIH file: name suffix, data in NIfTI-MRS order, dimension tags, affine (LPS to  #
# RAS done), extra standard keys as (value, field) and notes.                                      #
#                                                                                                  #
#**************************************************************************************************#
@dataclass
class UihSpectrum:
    suffix: str
    data: np.ndarray
    tags: tuple
    affine: np.ndarray
    values: dict = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)


#**************************************************************************************************#
#                                          UihIsmrmrdMrs                                           #
#**************************************************************************************************#
#                                                                                                  #
# UIH writes its spectroscopy raw data as ISMRMRD; only the user parameter ``squencename`` (the    #
# protocol file, svs_* or csi_*) says it is spectroscopy. Readouts without samples are left out.   #
# The FIDs are in NIfTI-MRS convention as stored (they match the scanner's DICOM unconjugated).    #
# Single voxel: noise, water reference, the averages (first and last flagged FIRST_ and            #
# LAST_IN_ENCODE_STEP2), water reference; the two references become one dataset (_wref). Its       #
# header states a sample time that does not fit the spectrum (15 µs; the scanner's DICOM of the    #
# same scan has 500 µs, at which its water reference matches point for point): 500 µs is used.     #
# No file states a ppm reference: 4.7 ppm, the ChemicalShiftReference of UIH's DICOM.              #
# CSI: the readout with user[1] 0 is noise, the others k-space, placed by user[0],                 #
# kspace_encode_step_1 and _2 (steps not acquired stay zero). A 2-D transverse grid is             #
# reconstructed as the scanner does (checked against its DICOM of the same scan): Hamming filter,  #
# inverse spatial FFT, the user[0] axis mirrored, coils kept; other grids are returned as the      #
# k-space stored (_kspace). Geometry: the acquisition position (LPS) is the grid centre, the axes  #
# read_dir, -phase_dir and -slice_dir with the encoded field of view over the matrix. A layout     #
# other than these is not converted (None): the reader keeps the file as raw data.                 #
#                                                                                                  #
#**************************************************************************************************#
class UihIsmrmrdMrs:
    SEQUENCE = "squencename"  # sic, as UIH writes it
    SVS_DWELL = 500e-6  # s
    REFERENCE_PPM = 4.7  # not in the file; UIH's DICOM of the same scans states it
    FIRST, LAST = np.uint64(1 << 2), np.uint64(1 << 3)  # FIRST_ / LAST_IN_ENCODE_STEP2
    LPS_TO_RAS = np.diag([-1.0, -1.0, 1.0, 1.0])
    RECONSTRUCTED = "MRSI reconstructed by MIOX: Hamming filter, spatial FFT, coils kept"
    KSPACE = ("k-space, not reconstructed: the spatial dimensions hold the phase-encoding steps "
              "as stored (user[0], kspace_encode_step_1, kspace_encode_step_2), not voxels; the "
              "affine is the encoded grid's")
    UNCHECKED = ("MRSI not reconstructed: MIOX reconstructs UIH CSI only where it has checked it "
                 "against the scanner (2-D transverse)")

    def __init__(self, header: dict, heads: np.ndarray, rows: list[np.ndarray]):
        """``heads`` and ``rows`` (coils, samples) of the readouts that hold samples."""
        self.header, self.heads, self.rows = header, heads, rows
        self.parameters = self.user_parameters(header)

    @classmethod
    def kind(cls, header: dict) -> str | None:
        """'svs' or 'csi' for UIH spectroscopy, else None."""
        vendor = (header.get("acquisitionSystemInformation") or {}).get("systemVendor")
        sequence = str(cls.user_parameters(header).get(cls.SEQUENCE, ""))
        name = sequence.replace("\\", "/").rsplit("/", 1)[-1]
        if vendor != "UIH":
            return None
        return next((k for k in ("svs", "csi") if name.startswith(k)), None)

    @staticmethod
    def user_parameters(header: dict) -> dict:
        found = {}
        for group in (header.get("userParameters") or {}).values():
            for item in group if isinstance(group, list) else [group]:
                if isinstance(item, dict) and "name" in item:
                    found[item["name"]] = item.get("value")
        return found

    def spectra(self) -> list[UihSpectrum] | None:
        return self._svs() if self.kind(self.header) == "svs" else self._csi()

    # --- geometry --------------------------------------------------------------------------------

    def _encoded(self) -> tuple[np.ndarray, np.ndarray]:
        encoding = self.header["encoding"]
        encoding = encoding[0] if isinstance(encoding, list) else encoding
        space = encoding["encodedSpace"]
        matrix = np.array([space["matrixSize"][a] for a in "xyz"], dtype=float)
        fov = np.array([space["fieldOfView_mm"][a] for a in "xyz"], dtype=float)
        return np.maximum(matrix, 1), fov

    def affine(self) -> np.ndarray:
        head = self.heads[0]
        matrix, fov = self._encoded()
        directions = np.stack([head["read_dir"], -head["phase_dir"], -head["slice_dir"]],
                              axis=1).astype(float)
        affine = np.eye(4)
        affine[:3, :3] = directions * (fov / matrix)
        affine[:3, 3] = head["position"].astype(float) - affine[:3, :3] @ ((matrix - 1) / 2)
        return self.LPS_TO_RAS @ affine

    # --- single voxel ----------------------------------------------------------------------------

    def _svs(self) -> list[UihSpectrum] | None:
        flags = self.heads["flags"]
        first = np.flatnonzero(flags & self.FIRST)
        last = np.flatnonzero(flags & self.LAST)
        if len(first) != 1 or len(last) != 1 or first[0] != 2 or last[0] != len(self.rows) - 2:
            return None
        scan = np.stack(self.rows[first[0]:last[0] + 1])            # averages, coils, points
        water = np.stack([self.rows[1], self.rows[-1]])
        affine = self.affine()
        stated = float(self.heads[0]["sample_time_us"])
        note = (f"dwell time {self.SVS_DWELL * 1e6:g} µs: the header's sample time "
                f"({stated:g} µs) does not fit the spectrum")
        return [
            UihSpectrum("", self._fids(scan), ("DIM_COIL", "DIM_DYN"), affine, notes=[note]),
            UihSpectrum("_wref", self._fids(water),
                        ("DIM_COIL", ("DIM_DYN", "before and after the scan", None)), affine,
                        {"WaterSuppressed": (False, None)}, [note]),
            UihSpectrum("_noise", self._fids(self.rows[0][None])[..., 0], ("DIM_COIL",), affine,
                        notes=[note]),
        ]

    @staticmethod
    def _fids(rows: np.ndarray) -> np.ndarray:
        """(n, coils, points) as (1, 1, 1, points, coils, n)."""
        return np.transpose(rows, (2, 1, 0))[None, None, None]

    # --- CSI -------------------------------------------------------------------------------------

    def _csi(self) -> list[UihSpectrum] | None:
        user = self.heads["idx"]["user"]
        noise = np.flatnonzero(user[:, 1] == 0)
        if noise.tolist() != [0]:
            return None
        matrix = self._encoded()[0].astype(int)
        coils, points = self.rows[1].shape
        kspace = np.zeros((*matrix, points, coils), dtype=np.complex128)
        filled = np.zeros(matrix, dtype=bool)
        for head, row in zip(self.heads[1:], self.rows[1:], strict=True):
            index = (int(head["idx"]["user"][0]), int(head["idx"]["kspace_encode_step_1"]),
                     int(head["idx"]["kspace_encode_step_2"]))
            if any(i >= m for i, m in zip(index, matrix, strict=True)) or filled[index]:
                return None
            kspace[index], filled[index] = row.T, True
        affine = self.affine()
        noise_fid = UihSpectrum("_noise", self._fids(self.rows[0][None])[..., 0], ("DIM_COIL",),
                                affine)
        transverse = np.allclose(np.abs(self.heads[0]["slice_dir"]), [0, 0, 1])
        if matrix[2] == 1 and transverse:
            image = UihSpectrum("", self.reconstruct(kspace), ("DIM_COIL",), affine,
                                notes=[self.RECONSTRUCTED])
        else:
            image = UihSpectrum("_kspace", kspace, ("DIM_COIL",), affine,
                                {"kSpace": ([bool(m > 1) for m in matrix], None)},
                                [self.UNCHECKED, self.KSPACE])
        return [image, noise_fid]

    @staticmethod
    def hamming(n: int) -> np.ndarray:
        return 0.54 + 0.46 * np.cos(2 * np.pi * (np.arange(n) - n // 2) / n)

    def reconstruct(self, kspace: np.ndarray) -> np.ndarray:
        """(x, y, z, points, coils) from the k-space laid out the same way."""
        axes = (0, 1, 2)
        for axis in axes:
            shape = [1] * kspace.ndim
            shape[axis] = kspace.shape[axis]
            kspace = kspace * self.hamming(kspace.shape[axis]).reshape(shape)
        image = np.fft.fftshift(np.fft.ifftn(np.fft.ifftshift(kspace, axes=axes), axes=axes),
                                axes=axes)
        return np.flip(image, 0)
