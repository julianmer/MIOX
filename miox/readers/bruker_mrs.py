####################################################################################################
#                                          bruker_mrs.py                                           #
####################################################################################################
#                                                                                                  #
# Authors: J. P. Merkofer (j.p.merkofer@tue.nl)                                                    #
#                                                                                                  #
# Created: 17/11/26                                                                                #
#                                                                                                  #
# Purpose: Bruker ParaVision spectroscopy: fid, fid_proc.64 and rawdata files laid out per scheme, #
#          complex 2dseq reconstructions turned back into FIDs, voxel geometry and keys.           #
#                                                                                                  #
####################################################################################################


#*************#
#   imports   #
#*************#
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

# own
from miox.readers.base import Reader, ReaderError
from miox.readers.bruker_2dseq import Bruker2dseq
from miox.readers.philips_dicom_mrs import Spectrum


#**************************************************************************************************#
#                                            BrukerMrs                                             #
#**************************************************************************************************#
#                                                                                                  #
# A fid holds blocks of interleaved real and imaginary samples (acqp GO_raw_data_format and        #
# BYTORDA up to ParaVision 7; on PV-360 32-bit integers, fid_proc.64 64-bit floats), each block    #
# padded to 1 KiB where GO_block_size is Standard_KBlock_Format; a block holds one transient       #
# (single voxel, NR blocks) or one phase-encoding step (CSI.ppg, the steps in k-space order). A    #
# rawdata file (rawdata.jobN, rawdata.Navigator) holds the samples of its entry of ACQ_jobs (the   #
# one labelled with its name on PV-360, else the N-th) per receiver and transient. The points      #
# before the echo (PVM_DigShift; PV-360: acqp ACQ_RxFilterInfo; a further job, such as a           #
# navigator: its own entry of ACQ_RxFilterInfo, else none) are left out, a working offset          #
# (PVM_FrqWorkOffsetPpm) is turned back by a linear phase, and the FIDs are conjugated to NIfTI-   #
# MRS's convention. A complex 2dseq spectrum is the reconstruction's: conjugated, inverse FFT,     #
# without the digital filter's points, which the reconstruction moves to the end (checked on       #
# ParaVision 6; PV-360 unverified, noted); its real and imaginary frames are paired along the      #
# FG_COMPLEX frame group wherever it sits in VisuFGOrderDesc, and the other frame groups stay      #
# dimensions in their order: FG_CYCLE (the repetitions) DIM_DYN, any other DIM_USER_n with the     #
# group's name as its description. Single voxels sit in the method's voxel (PVM_VoxArr*: the box   #
# axes taken as 1, 2, 0, its centre as stated, the method file's axes being right, anterior, head  #
# for a subject lying Head_Supine); CSI reconstructions on the grid visu_pars states, as the       #
# images of the scan (orientation, extent over the matrix, frame thickness, first voxel's          #
# position; left, posterior, head). Keys and layouts as ParaVision states them, with the dwell     #
# time from SW_h (else, and for a further job, the job's sample rate) or, for a 2dseq,             #
# VisuAcqPixelBandwidth. Where the working offset is turned back, ReferencePPM is PVM_FrqWorkPpm   #
# less that offset. CSI reconstructions of two or three spatial dimensions are laid out (x, y, z,  #
# points); others are refused. An EPSI scan (ACQ_dim_desc spatial, spectroscopic, spatial) is read #
# from ParaVision's fid_proc.64, a FID per voxel stored (read, echo, phase, repetition), laid out  #
# on the grid of visu_pars (its spatial dimensions in their order), the echo spacing               #
# (PVM_EpiEchoSpacing) as dwell time and visu_pars' echo time (PVM_EchoTime states the echo        #
# spacing); the working offset stays, as for CSI. ParaVision 360's fid_proc.64 of a CSI scan holds #
# a FID per voxel too, stored (point, first matrix dimension, second, repetition): laid out the    #
# same way, without the digital filter's points.                                                   #
#                                                                                                  #
#**************************************************************************************************#
class BrukerMrs:
    CLASSIC = ("<PV 5.1>", "<PV 6.0>", "<PV 6.0.1>", "<PV-7.0.0>")
    FORMATS = {"GO_32BIT_SGN_INT": "i4", "GO_16BIT_SGN_INT": "i2", "GO_32BIT_FLOAT": "f4"}
    MEGA = "mt_MEGA_sLASER_V35.ppg"
    TAGS = {"repetition": "DIM_DYN", "channel": "DIM_COIL"}
    COMPLEX = "FG_COMPLEX"  # the frame group of the real and the imaginary part
    GROUP_TAGS = {"FG_CYCLE": "DIM_DYN"}  # frame groups with a NIfTI-MRS tag
    EPSI = ["Spatial", "Spectroscopic", "Spatial"]  # ACQ_dim_desc of echo-planar spectroscopy

    def __init__(self, path: Path, header: dict):
        self.path = path
        self.header = header
        self.acqp = header.get("acqp", {})
        self.method = header.get("method", {})
        self.visu = header.get("visu_pars", {})
        self.version = str(self.acqp.get("ACQ_sw_version", ""))
        self.pv360 = self.version.startswith("<PV-360.")
        self.pulprog = str(self.acqp.get("PULPROG", "")).strip("<>")
        self.notes: list[str] = []

    @property
    def kind(self) -> str:
        if self.path.name == "fid_proc.64":
            return "fid_proc"
        return "rawdata" if self.path.name.startswith("rawdata.") else self.path.name

    def spectrum(self) -> Spectrum:
        if self.kind == "2dseq":
            return self._reconstruction()
        description = self.acqp.get("ACQ_dim_desc")
        if description == self.EPSI:
            return self._voxel_fids(epsi=True)
        svs = description == "Spectroscopic" or description == ["Spectroscopic"]
        csi = description == ["Spectroscopic", "Spatial", "Spatial"]
        if csi and self.kind == "fid_proc" and self.pv360:
            return self._voxel_fids(epsi=False)
        if not (svs or csi):
            raise ReaderError(f"{self.path}: acquisition dimensions {description} (acqp "
                              "ACQ_dim_desc) have no known layout")
        data, dims = self._rawdata() if self.kind == "rawdata" else self._fid()
        data = data[self.points_before_echo():, ...]
        if svs:
            offset = self._first(self.method.get("PVM_FrqWorkOffsetPpm"))
            if offset:
                hertz = offset * self._first(self.method.get("PVM_FrqRef"))
                time = np.arange(data.shape[0]) * self._dwelltime()[0]
                phase = np.exp(1j * time * hertz * 2 * np.pi)
                data = data * phase.reshape((-1,) + (1,) * (data.ndim - 1))
            data = data.conj().reshape((1, 1, 1) + data.shape)
        else:
            data = np.expand_dims(np.moveaxis(data.conj(), 0, -1), axis=2)
        tags = self._tags(data, dims)
        while data.ndim > 4 and data.shape[-1] == 1:  # trailing length-1 dimensions, as NIfTI
            data, tags = data[..., 0], tags[: data.ndim - 5]
        values = self._values(self.acqp.get("BF1"), self.acqp.get("NUCLEUS"),
                              self.acqp.get("ACQ_sw_version"), self.method.get("Method"),
                              ("acqp/BF1", "acqp/NUCLEUS", "acqp/ACQ_sw_version", "method/Method"))
        reference = self._first(self.method.get("PVM_FrqWorkPpm"))
        if svs and offset and reference is not None:  # the centre moved with the offset turned back
            values["ReferencePPM"] = (float(reference - offset),
                                      "method/PVM_FrqWorkPpm - method/PVM_FrqWorkOffsetPpm")
        if self.method.get("PVM_EchoTime") is not None:  # none stated by pulse-acquire methods
            values["EchoTime"] = (float(self.method["PVM_EchoTime"] * 1e-3),
                                  "method/PVM_EchoTime")
        if self.method.get("PVM_RepetitionTime") is not None:
            values["RepetitionTime"] = (float(self.method["PVM_RepetitionTime"] / 1e3),
                                        "method/PVM_RepetitionTime")
        dwelltime, field = self._dwelltime()
        values["DwellTime"] = (dwelltime, field)
        return Spectrum(self.name(), data, dwelltime, self.voxel(), values, tags)

    # --- fid -------------------------------------------------------------------------------------

    def _fid(self) -> tuple[np.ndarray, list[str]]:
        """(points, transients) or, for CSI.ppg, (points, steps 1, steps 2), as encoded."""
        dtype = self._dtype()
        size = self._first(self.acqp["ACQ_size"])
        receivers = 1 if self._dim_desc_first() == "Spectroscopic" else \
            self.method.get("PVM_EncNReceivers", 1)
        if not self.pv360:
            block = int(size) * receivers
            if str(self.acqp.get("GO_block_size")) == "Standard_KBlock_Format":
                block = int(np.ceil(block * dtype.itemsize / 1024.0) * 1024.0 / dtype.itemsize)
                length = int(size) * receivers
            else:
                length = int(2 * self.method["PVM_DigNp"] * receivers)
        elif self.pulprog == self.MEGA:
            block = length = int(2 * self._first(self.method["PVM_SpecMatrix"]))
        else:
            block = length = int(self._job()[0])
        csi = self.pulprog == "CSI.ppg"
        repetitions = self.acqp.get("NR", 1)
        if csi and not self.pv360:
            sizes = self.acqp["ACQ_size"]
            count = sizes[1] * sizes[2]
            encoding = [sizes[0] // 2, sizes[1], sizes[2]]
        elif csi and self.version == "<PV-360.1.1>":
            count = self.acqp["ACQ_spatial_size_0"] * self.acqp["ACQ_spatial_size_1"]
            encoding = [int(self._job()[0]) // 2, self.acqp["ACQ_spatial_size_0"],
                        self.acqp["ACQ_spatial_size_1"]]
        elif csi:
            raise ReaderError(f"{self.path}: CSI fid of {self.version} has no known layout")
        else:
            if receivers != 1 and not self.pv360:
                raise ReaderError(f"{self.path}: a fid of {receivers} receivers that is not CSI "
                                  "has no known layout")
            count = repetitions
            encoding = [length // 2, repetitions]  # the block's samples as complex points
        stored = self._stored(dtype, (block, int(count)))
        stored = stored[:length]
        data = stored[0::2] + 1j * stored[1::2]
        data = data.reshape([int(n) for n in encoding], order="F")
        if csi:
            data = self._reorder_lines(data)
        dims = ["k_space_encode_step_0", "k_space_encode_step_1", "k_space_encode_step_2"] \
            if csi else ["k_space_encode_step_0", "repetition"]
        return data, dims[1:]

    def _reorder_lines(self, data: np.ndarray) -> np.ndarray:
        """CSI lines (axis 1) in the order of PVM_EncSteps1, where the method states it."""
        steps = self.method.get("PVM_EncSteps1")
        if steps is None:
            return data
        order = np.argsort(np.atleast_1d(steps))
        if np.array_equal(order, np.arange(order.size)):
            return data
        data = data.copy()
        for index in np.ndindex(data.shape[2:]):
            where = (slice(None), slice(None)) + index
            data[where] = data[where][:, order]
        return data

    # --- voxel FIDs ------------------------------------------------------------------------------

    def _voxel_fids(self, epsi: bool) -> Spectrum:
        """ParaVision's voxel FIDs (fid_proc.64 of an EPSI scan or a PV-360 CSI scan) laid out on
        the grid of visu_pars: (its spatial dimensions in their order, 1, points, repetition).
        EPSI stores (read, echo, phase, repetition), a point per echo; CSI (point, first matrix
        dimension, second, repetition), the digital filter's points first."""
        repetitions = int(self.acqp.get("NR", 1))
        if epsi:
            read, points, phase = (int(n) for n in self.method["PVM_EpiMatrix"][:3])
            stored = self._stored(self._dtype(), (2 * read, points, phase, repetitions))
            data = (stored[0::2] + 1j * stored[1::2]).transpose(2, 0, 1, 3)
            grid_size = [phase, points, read]
        else:
            points = int(self._first(self.method["PVM_SpecMatrix"]))
            first, second = (int(n) for n in self.method["PVM_Matrix"][:2])
            stored = self._stored(self._dtype(), (2 * points, first, second, repetitions))
            data = (stored[0::2] + 1j * stored[1::2]).transpose(2, 1, 0, 3)
            grid_size = [points, second, first]
        data = data.conj()[:, :, np.newaxis]
        affine = None
        if self.visu.get("VisuCoreSize") is not None:
            grid = Bruker2dseq(self.path, self.visu)
            if grid.size != grid_size:
                raise ReaderError(f"{self.path}: visu_pars states a {grid.size} grid, the method "
                                  f"{grid_size}")
            affine = grid.affine(0)
        else:
            self.notes.append("no visu_pars: no geometry")
        values = self._values(self.acqp.get("BF1"), self.acqp.get("NUCLEUS"),
                              self.acqp.get("ACQ_sw_version"), self.method.get("Method"),
                              ("acqp/BF1", "acqp/NUCLEUS", "acqp/ACQ_sw_version", "method/Method"))
        if self.method.get("PVM_RepetitionTime") is not None:
            values["RepetitionTime"] = (float(self.method["PVM_RepetitionTime"] / 1e3),
                                        "method/PVM_RepetitionTime")
        if epsi:
            if self.visu.get("VisuAcqEchoTime") is not None:  # PVM_EchoTime: the echo spacing
                values["EchoTime"] = (float(self.visu["VisuAcqEchoTime"] * 1e-3),
                                      "visu_pars/VisuAcqEchoTime")
            dwelltime, field = float(self.method["PVM_EpiEchoSpacing"]) * 1e-3, \
                "method/PVM_EpiEchoSpacing"
            self.notes.append("voxel FIDs of echo-planar spectroscopy as ParaVision reconstructs "
                              "them (fid_proc.64); one point per echo")
        else:
            data = data[:, :, :, self.points_before_echo():]
            if self.method.get("PVM_EchoTime") is not None:
                values["EchoTime"] = (float(self.method["PVM_EchoTime"] * 1e-3),
                                      "method/PVM_EchoTime")
            dwelltime, field = self._dwelltime()
            self.notes.append("voxel FIDs of a CSI grid as ParaVision reconstructs them "
                              "(fid_proc.64)")
        values["DwellTime"] = (dwelltime, field)
        tags = self._tags(data, ["repetition"])
        if data.shape[-1] == 1:
            data, tags = data[..., 0], ()
        return Spectrum(self.name(), data, dwelltime, affine, values, tags)

    def _dtype(self) -> np.dtype:
        order = "<" if str(self.acqp.get("BYTORDA")) == "little" else ">"
        if self.pv360:
            if self.kind == "fid_proc":
                return np.dtype("<f8")
            if str(self.acqp.get("ACQ_word_size")) == "_32_BIT":
                return np.dtype(order + "i4")
            raise ReaderError(f"{self.path}: unknown sample format")
        kind = self.FORMATS.get(str(self.acqp.get("GO_raw_data_format")))
        if kind is None or self.version not in self.CLASSIC:
            raise ReaderError(f"{self.path}: unknown sample format")
        return np.dtype(order + kind)

    def _stored(self, dtype: np.dtype, shape: tuple[int, ...]) -> np.ndarray:
        """The file as an array of ``shape`` (first axis fastest)."""
        size = self.path.stat().st_size
        if size != int(np.prod(shape)) * dtype.itemsize:
            raise ReaderError(f"{self.path}: {size} bytes, the parameters state {shape} samples "
                              f"of {dtype.itemsize} bytes")
        return np.fromfile(self.path, dtype=dtype).reshape(shape, order="F")

    # --- rawdata ---------------------------------------------------------------------------------

    def _rawdata(self) -> tuple[np.ndarray, list[str]]:
        """(points, receivers, transients), receivers left out where there is one (but CSI)."""
        jobs = self._job()
        receivers = self.method.get("PVM_EncNReceivers", 1)
        dtype = self._dtype()
        csi = self.pulprog == "CSI.ppg"
        if csi or receivers > 1:
            shape = (int(jobs[0]), receivers, int(jobs[3]))
            dims = ["channel", "repetition"]
        else:
            shape = (int(jobs[0]), int(jobs[3]))
            dims = ["repetition"]
        stored = self._stored(dtype, shape)
        if self.further_job:
            self.notes.append(f"{self.path.name} laid out by its entry of ACQ_jobs: {jobs[0]} "
                              f"values per scan and receiver, scans {jobs[3]}")
        return stored[0::2] + 1j * stored[1::2], dims

    @property
    def further_job(self) -> bool:
        """A rawdata file other than rawdata.job0 (rawdata.jobN, rawdata.Navigator)."""
        return self.kind == "rawdata" and self.path.name != "rawdata.job0"

    def _jobs(self) -> list:
        jobs = self.acqp.get("ACQ_jobs")
        return jobs if isinstance(jobs, list) and jobs and isinstance(jobs[0], list) else [jobs]

    def _job_index(self) -> int | None:
        """Where the file's job sits in ACQ_jobs: for a further rawdata.<name> the entry labelled
        <name> (PV-360), else for rawdata.jobN the N-th; for any other file the first."""
        if not self.further_job:
            return 0
        jobs = self._jobs()
        name = self.path.name.removeprefix("rawdata.")
        for index, job in enumerate(jobs):
            if isinstance(job, list) and job and job[-1] == f"<{name}>":
                return index
        number = name.removeprefix("job")
        return int(number) if number.isdigit() and int(number) < len(jobs) else None

    def _job(self) -> list:
        """The file's job of ACQ_jobs (PV-360: without its label)."""
        index = self._job_index()
        job = self._jobs()[index] if index is not None else None
        if not isinstance(job, list) or len(job) < 6:  # the sample rate is its sixth value
            raise ReaderError(f"{self.path}: acqp states no acquisition job (ACQ_jobs)")
        return job[:-1] if self.pv360 else job

    # --- 2dseq -----------------------------------------------------------------------------------

    def _reconstruction(self) -> Spectrum:
        """A complex 2dseq spectrum turned back into its FID."""
        dataset = Bruker2dseq(self.path, self.visu)
        spectrum, tags = self._complex_frames(dataset)
        shift = self.method.get("PVM_DigShift", 0)
        shift = shift if isinstance(shift, int) else 0
        fid = np.fft.ifft(np.fft.ifftshift(spectrum.conj(), axes=-1), axis=-1)
        fid = np.roll(fid, -shift, axis=-1)[..., : fid.shape[-1] - shift]
        groups = len(tags)
        fid = np.moveaxis(fid, range(groups), range(-1, -groups - 1, -1))  # groups last, in order
        spatial = fid.ndim - 1 - groups
        if spatial == 0:
            data, affine = fid.reshape((1, 1, 1) + fid.shape), self.voxel()
        elif spatial == 2:  # (y, x, points) -> (x, y, 1, points)
            data, affine = np.swapaxes(fid, 0, 1)[:, :, np.newaxis], dataset.affine(0)
        elif spatial == 3:  # (z, y, x, points) -> (x, y, z, points)
            data, affine = np.swapaxes(fid, 0, 2), dataset.affine(0)
        else:
            raise ReaderError(f"{self.path}: a spectroscopic 2dseq of {spatial} spatial "
                              "dimensions has no known layout")
        self.notes.append("complex 2dseq spectrum turned into a FID by inverse FFT, without the "
                          f"digital filter's {shift} points")
        visu = self.visu
        if self.pv360 or str(visu.get("VisuAcqSoftwareVersion", "")).startswith("<PV-360."):
            self.notes.append("ParaVision 360 complex 2dseq: how its reconstruction places the "
                              "digital filter's points is unverified (no sample)")
        values = self._values(visu.get("VisuAcqImagingFrequency"),
                              visu.get("VisuAcqImagedNucleus"),
                              visu.get("VisuAcqSoftwareVersion"),
                              visu.get("VisuAcquisitionProtocol"),
                              ("visu_pars/VisuAcqImagingFrequency",
                               "visu_pars/VisuAcqImagedNucleus",
                               "visu_pars/VisuAcqSoftwareVersion",
                               "visu_pars/VisuAcquisitionProtocol"))
        for key, field, scale, method_field in (
                ("EchoTime", "VisuAcqEchoTime", 1e-3, "PVM_EchoTime"),
                ("RepetitionTime", "VisuAcqRepetitionTime", 1e-3, "PVM_RepetitionTime")):
            if isinstance(visu.get(field), list):
                values[key] = ([float(v * scale) for v in visu[field]], f"visu_pars/{field}")
            elif visu.get(field) is not None:
                values[key] = (float(visu[field] * scale), f"visu_pars/{field}")
            elif self.method.get(method_field) is not None:
                values[key] = (float(self.method[method_field] * scale), f"method/{method_field}")
        name = visu.get("VisuSubjectName")
        if name is not None:
            values["PatientName"] = (str(name)[1:-1], "visu_pars/VisuSubjectName")
        dwelltime = 1.0 / (visu["VisuAcqPixelBandwidth"] * self._first(visu["VisuCoreSize"]))
        values["DwellTime"] = (dwelltime, "visu_pars/VisuAcqPixelBandwidth")
        return Spectrum(self.name(), data, dwelltime, affine, values, tags)

    def _complex_frames(self, dataset: Bruker2dseq) -> tuple[np.ndarray, tuple]:
        """The frames as complex spectra, (last frame group, ..., first, size[-1], ..., size[0])
        without the FG_COMPLEX group and groups of one frame, and the tags of the groups left,
        the first one first."""
        types = [t.upper() for t in dataset.frame_types]
        if "REAL_IMAGE" not in types or "IMAGINARY_IMAGE" not in types:
            raise ReaderError(f"{self.path}: a spectroscopic 2dseq without real and imaginary "
                              f"frames ({sorted(set(types))})")
        groups = dataset.groups()
        if dataset.group_index(self.COMPLEX) is None:
            if dataset.frame_count != 2:
                raise ReaderError(f"{self.path}: {dataset.frame_count} real and imaginary frames "
                                  f"without a {self.COMPLEX} frame group cannot be paired")
            groups = [(self.COMPLEX, 2)]
        names = [name for name, _ in groups]
        counts = [count for _, count in groups]
        if int(np.prod(counts)) != dataset.frame_count:
            raise ReaderError(f"{self.path}: frame groups of {counts} frames, "
                              f"{dataset.frame_count} frames stored")
        axis = len(groups) - 1 - names.index(self.COMPLEX)  # the first group is the last axis
        frames = dataset.spectral_frames()
        frames = frames.reshape(tuple(counts[::-1]) + frames.shape[1:])
        if len(types) == dataset.frame_count:  # a type per frame: those of the first pair
            numbers = np.moveaxis(np.arange(dataset.frame_count).reshape(counts[::-1]), axis, 0)
            types = [types[k] for k in numbers.reshape(numbers.shape[0], -1)[:, 0]]
        if sorted(types) != ["IMAGINARY_IMAGE", "REAL_IMAGE"]:
            raise ReaderError(f"{self.path}: the {self.COMPLEX} frame group holds {types}, not "
                              "one real and one imaginary frame")
        spectrum = np.take(frames, types.index("REAL_IMAGE"), axis=axis) + \
            1j * np.take(frames, types.index("IMAGINARY_IMAGE"), axis=axis)
        kept = [(name, count) for name, count in groups if name != self.COMPLEX]
        spectrum = spectrum.reshape([c for _, c in kept[::-1] if c > 1] + list(frames.shape[
            len(groups):]))
        tags: list[str | tuple] = []
        for name, count in kept:
            if count == 1:
                continue
            if name in self.GROUP_TAGS and self.GROUP_TAGS[name] not in tags:
                tags.append(self.GROUP_TAGS[name])
            else:
                user = sum(1 for t in tags if isinstance(t, tuple))
                tags.append((f"DIM_USER_{user}", name, None))
        if len(tags) > 3:
            raise ReaderError(f"{self.path}: {len(tags)} frame groups beside {self.COMPLEX}; "
                              "three dimensions can be kept")
        return spectrum, tuple(tags)

    # --- geometry, keys --------------------------------------------------------------------------

    def voxel(self) -> np.ndarray | None:
        """The method's voxel: the box axes of PVM_VoxArrGradOrient and Size taken as 1, 2, 0, the
        centre PVM_VoxArrPosition as stated; None for a method without localisation, which states
        no voxel."""
        fields = ("PVM_VoxArrGradOrient", "PVM_VoxArrPosition", "PVM_VoxArrSize")
        if any(self.method.get(field) is None for field in fields):
            self.notes.append("no voxel in the method file (PVM_VoxArr*): no geometry")
            return None
        orientation, position, size = (np.squeeze(np.asarray(self.method[field], float))
                                       for field in fields)
        # adapted from spec2nii (BSD; licence reproduced in THIRD_PARTY_LICENSES)
        reorder = [1, 2, 0]
        affine = np.zeros((4, 4))
        affine[3, 3] = 1
        affine[:3, :3] = orientation[reorder, :].T * size[reorder]
        affine[:3, 3] = position
        lying = str(self.acqp.get("ACQ_patient_pos", self.visu.get("VisuSubjectPosition", "")))
        if lying and lying != "Head_Supine":
            self.notes.append(f"subject position {lying}: the voxel is placed by the method file's "
                              "axes as checked for Head_Supine")
        return affine

    def points_before_echo(self) -> int:
        if self.further_job:
            return self._further_job_shift()
        shift = self.method.get("PVM_DigShift")
        if shift is not None:
            return int(shift)
        if self.pv360:
            first = self._first(self._first(self.acqp.get("ACQ_RxFilterInfo")))
            if not isinstance(first, (int, float)):
                raise ReaderError(f"{self.path}: neither method PVM_DigShift nor acqp "
                                  "ACQ_RxFilterInfo states the points before the echo")
            return int(np.round(first))
        return 0

    def _further_job_shift(self) -> int:
        """The points before the echo of a further job: the first value of its entry of
        ACQ_RxFilterInfo (one per job); PVM_DigShift states job0's only, so without that entry
        every point is kept."""
        info = self.acqp.get("ACQ_RxFilterInfo")
        index = self._job_index()
        if isinstance(info, list) and info and isinstance(info[0], list) and index is not None \
                and index < len(info) and isinstance(self._first(info[index]), (int, float)):
            return int(np.round(self._first(info[index])))
        self.notes.append(f"no points before the echo stated for {self.path.name} (PVM_DigShift "
                          "is job0's): every point kept")
        return 0

    def _dwelltime(self) -> tuple[float, str]:
        if self.further_job:  # the job's own sample rate
            return 1.0 / self._job()[5], "acqp/ACQ_jobs"
        if self.acqp.get("SW_h"):
            return 1.0 / self.acqp["SW_h"], "acqp/SW_h"
        return 1.0 / self._job()[5], "acqp/ACQ_jobs"

    def _tags(self, data: np.ndarray, dims: list[str]) -> tuple:
        """Tags of dimensions 5 and up: transients DIM_DYN, receivers DIM_COIL (rawdata: where the
        size is the number of repetitions or receivers), else DIM_USER_n; length 1 untagged."""
        tags: list[str | None] = []
        user = 0
        for index, dim in enumerate(dims):
            if index >= data.ndim - 4:
                break
            size = data.shape[index + 4]
            if size <= 1:
                tags.append(None)
                continue
            known = dim in self.TAGS
            if known and self.kind == "rawdata":
                expected = self.method.get("PVM_EncNReceivers") if dim == "channel" else \
                    self.method.get("PVM_NRepetitions")
                known = size == expected
            if known:
                tags.append(self.TAGS[dim])
            else:
                tags.append(f"DIM_USER_{user}")
                user += 1
        return tuple(tags)

    def _values(self, frequency, nucleus, software, sequence, fields) -> dict:
        """The keys of every spectrum; a value the parameter files do not state is left out."""
        offset = self._first(self.method.get("PVM_FrqWorkOffsetPpm"))
        values = {
            "Manufacturer": ("Bruker", None),
            **Reader.conversion(),
            "OriginalFile": ([self.original_file()], None),
            "kSpace": ([False, False, False], None),
        }
        if frequency is not None:
            values["SpectrometerFrequency"] = ([frequency], fields[0])
        if nucleus is not None and str(nucleus).strip("<>"):
            values["ResonantNucleus"] = ([str(nucleus)[1:-1]], fields[1])
        if offset is not None:
            values["TxOffset"] = (float(offset), "method/PVM_FrqWorkOffsetPpm")
        for key, value, field in (("SoftwareVersions", software, fields[2]),
                                  ("SequenceName", sequence, fields[3])):
            if value is not None:
                values[key] = (value, field)
        return values

    def original_file(self) -> str:
        """The data file from its scan folder on, e.g. 10/pdata/2/2dseq."""
        scan = self.scan_folder(self.path)
        return str(self.path.relative_to(scan.parent))

    def name(self) -> str:
        """FID_<scan>[_<processing>], Rawdata_<scan> or 2DSEQ_<scan>_<processing>_<subject>_<study>
        (the study number)."""
        if self.kind == "fid":
            return f"FID_{self.path.parent.name}"
        if self.kind == "fid_proc":
            scan = self.scan_folder(self.path)
            return f"FID_{scan.name}" if scan == self.path.parent else \
                f"FID_{scan.name}_{self.path.parent.name}"
        if self.kind == "rawdata":
            job = self.path.name.removeprefix("rawdata.")
            prefix = "Rawdata" if job == "job0" else f"Rawdata_{job}"
            return f"{prefix}_{self.path.parent.name}"
        subject = str(self.visu.get("VisuSubjectName", "<>"))[1:-1]
        study = self.visu.get("VisuStudyNumber", "")
        return f"2DSEQ_{self.path.parents[2].name}_{self.path.parent.name}_{subject}_{study}" \
            .rstrip("_")

    @staticmethod
    def scan_folder(path: Path) -> Path:
        """The scan folder of a data file: <scan>/pdata/<n>/<file> or <scan>/<file>."""
        return path.parents[2] if path.parent.parent.name == "pdata" else path.parent

    def _dim_desc_first(self) -> Any:
        description = self.acqp.get("ACQ_dim_desc")
        return description[0] if description else description

    @staticmethod
    def _first(value: Any) -> Any:
        return value[0] if isinstance(value, list) else value
