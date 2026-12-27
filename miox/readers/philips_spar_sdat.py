####################################################################################################
#                                       philips_spar_sdat.py                                       #
####################################################################################################
#                                                                                                  #
# Authors: J. P. Merkofer (j.p.merkofer@tue.nl)                                                    #
#                                                                                                  #
# Created: 02/10/26                                                                                #
#                                                                                                  #
# Purpose: Reader for Philips SPAR/SDAT pairs. Either file of the pair can be given; the SPAR is   #
#          kept whole as the vendor header.                                                        #
#                                                                                                  #
####################################################################################################


#*************#
#   imports   #
#*************#
from __future__ import annotations

import re
import warnings
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

# own
from miox.data import MRSData
from miox.processing import Spectral
from miox.readers.base import Reader, ReaderError
from miox.sniffing import Format, Sniff


#**************************************************************************************************#
#                                      PhilipsSparSdatReader                                       #
#**************************************************************************************************#
#                                                                                                  #
# Reads one SPAR/SDAT pair. The SPAR is parsed line by line (comment lines may start with a space; #
# values some exports write as a .NET type name instead of numbers, System.Collections..., are     #
# left out with a note). The SDAT holds rows x samples complex VAX single floats, stored in the    #
# left-handed frame: they are conjugated. A single voxel (volume_selection_enable yes) gets the    #
# box's affine: sizes lr, ap, cc, turned by the angulations (-lr, -ap, cc; intrinsic x, y, z) and  #
# centred at the off-centres (-lr, -ap, cc); without it a 10 m voxel. Spectroscopic imaging rows   #
# are put on their grid (dim2 x, dim3 y, dim4 z or slice points, x fastest; where the SPAR's rows  #
# count one slice of a 3D CSI, the SDAT holds every slice) with the SI geometry: in-plane voxels   #
# of phase_encoding_fov / dim2 points, slice_thickness (several slices: slice_distance apart, the  #
# first lowest: the water signal of a 5-slice in vivo MRSI follows the head in the subject's T1w), #
# centred at the si_*_off_center offsets and turned by the si_*_angulation angles, x and y running #
# from right to left and front to back (equal to the scanner's DICOM of the same scan). Several    #
# rows of a single voxel are DIM_DYN; all-zero indices of a higher dimension are left out. HYPER   #
# (scan_id HYPER) splits as the sequence acquires: the act file's first 32 rows are the short-TE   #
# block (35 ms), the rest the HERCULES edit conditions A to D in turn (80 ms); the ref file's      #
# water references are every 32nd row, alternating 80 and 35 ms. An edited (MEGA) 1H scan          #
# interleaves its edit conditions; the SPAR states neither the editing nor which comes first. A    #
# scan is taken as edited where its scan_id or file name holds mega, gaba or edit; the condition   #
# of the even and odd rows is then found in the data: the editing pulse co-edits NAA, so ON is the #
# mean with the lower NAA (2.01 ppm) per creatine (3.03 ppm) peak height. The rows become DIM_DYN  #
# x DIM_EDIT (ON first) where the two differ, else they stay DIM_DYN, with a note either way. Keys #
# and units as spec2nii writes them, with the inversion time in s and the patient position as a    #
# DICOM code; and the averages, de_coupling, the examination name (StudyDescription) and           #
# scan_date, the time the examination started (StudyDateTime: the scanner's DICOM of the same scan #
# states it as the study's time).                                                                  #
#                                                                                                  #
#**************************************************************************************************#
class PhilipsSparSdatReader(Reader):
    FORMATS = (Format.PHILIPS_SPAR_SDAT,)
    SOURCE = "SPAR"
    PLACEHOLDER = "System.Collections."  # what some exports write instead of a value
    INTEGER = re.compile(r"[-+]?(0|[1-9]\d*)")  # 007 is a text
    DECIMAL = re.compile(r"[-+]?(\d+\.\d*|\.\d+|\d+(?=[eE]))([eE][-+]?\d+)?")
    TEXTS = ("examination_name", "scan_id", "patient_name")  # typed by the operator: as written
    NO_VOXEL = np.diag([1e4, 1e4, 1e4, 1.0])  # a 10 m voxel, as spec2nii
    MS = 1e-3
    HYPER_SHORT_TE = 0.035  # s; HYPER acquires its short-TE block at 35 ms, the edited one at 80 ms
    HYPER_EDITED_TE = 0.08
    HYPER_SHORT_ROWS = 32  # short-TE transients before the edited ones; every 32nd ref row is kept
    EDITED = re.compile(r"mega|gaba|(?<!un)edit", re.IGNORECASE)  # names of edited scans
    EDIT_RATIO = (0.8, 1.25)  # NAA/Cr of the even over the odd rows: within, no edit is seen
    NAA, CREATINE, PEAK = 2.01, 3.03, 0.1  # ppm; a peak is the highest point within +- PEAK
    HERCULES = ("A", "B", "C", "D")
    HERCULES_EDIT_PULSES = {  # ppm, 20 ms pulses (Oeltzschner et al. 2019)
        "A": {"PulseOffset": [1.9, 4.58], "PulseDuration": 0.02},
        "B": {"PulseOffset": [1.9, 4.18], "PulseDuration": 0.02},
        "C": {"PulseOffset": 4.58, "PulseDuration": 0.02},
        "D": {"PulseOffset": 4.18, "PulseDuration": 0.02},
    }
    POSITIONS = {"head_first": "HF", "feet_first": "FF"}
    SCAN_DATE = re.compile(r"(\d{4})\.(\d\d)\.(\d\d) (\d\d:\d\d:\d\d)")  # 2023.07.24 17:06:25
    ORIENTATIONS = {"supine": "S", "prone": "P"}

    def read(self, sniff: Sniff) -> list[MRSData]:
        spar, sdat = self._pair(sniff)
        header = self.read_spar(spar)
        notes: list[str] = []
        data = self.read_sdat(sdat, int(header["samples"]), self.rows(header, sdat)).conj()
        data, affine, grid_notes = self._geometry(data, header)
        notes += grid_notes
        values = self._values(header, sdat, notes)
        vendor = {key: self.plain(value) for key, value in header.items()}
        name = sdat.stem
        args = (sniff, vendor, notes, affine)
        if str(header.get("scan_id", "")).lower() == "hyper":
            if "_ref" in sdat.stem:
                return self._hyper_ref(data, values, name, *args)
            return self._hyper(data, values, name, *args)
        tags = ("DIM_DYN",) if data.ndim == 5 else ()
        data, tags = self._edit_conditions(data, tags, header, sdat, notes)
        return [self._dataset(data, values, name, tags, *args)]

    # --- files -----------------------------------------------------------------------------------

    @classmethod
    def read_spar(cls, path: Path) -> dict:
        """The SPAR's parameters: ``key : value`` lines, the values numbers where they are written
        as one, else the text (see ``value``)."""
        params, unwritten = {}, []
        raw = path.read_bytes()
        try:
            text = raw.decode("utf-8")
        except UnicodeDecodeError:
            text = raw.decode("latin-1")
        for line in text.splitlines():
            line = line.strip()
            if not line or line.startswith("!") or ":" not in line:
                continue
            key, value = (part.strip() for part in line.split(":", 1))
            if value.startswith(cls.PLACEHOLDER):
                unwritten.append(key)
                continue
            params[key] = cls.value(key, value)
        if unwritten:
            warnings.warn(f"{path.name}: the export wrote no value for {', '.join(unwritten)}",
                          stacklevel=2)
        return params

    @classmethod
    def value(cls, key: str, text: str) -> int | float | str | None:
        """A SPAR value: a plain integer or decimal number as that number, a quoted text without
        its quotes, any other text as written (1024_2, 2020_01_15, 1,5), the operator's texts
        always; None for an empty one."""
        if key not in cls.TEXTS:
            if cls.INTEGER.fullmatch(text):
                return int(text)
            if cls.DECIMAL.fullmatch(text):
                return float(text)
        if len(text) > 1 and text[0] == text[-1] == '"':
            text = text[1:-1]
        return text or None

    @staticmethod
    def rows(header: dict, sdat: Path) -> int:
        """The SDAT's rows: the SPAR's, times the slices (dim4) where it counts one slice's and
        the file holds every slice."""
        rows, slices = int(header["rows"]), int(header.get("dim4_pnts") or 1)
        whole = 8 * int(header["samples"]) * rows * slices
        if header.get("dim4_direction") == "slice" and sdat.stat().st_size == whole:
            return rows * slices
        return rows

    @staticmethod
    def read_sdat(path: Path, samples: int, rows: int) -> np.ndarray:
        """(samples, rows) complex from VAX F single floats: per float the bytes hold the fraction's
        middle, sign and exponent, then its low and high bytes; value (0.5 + fraction / 2^24) x
        2^(exponent - 128), zero for exponent 0."""
        raw = np.frombuffer(path.read_bytes(), dtype=np.uint8)
        if raw.size != 8 * rows * samples:
            raise ReaderError(f"{path.name}: {raw.size} bytes, but the SPAR states {rows} rows of "
                              f"{samples} samples ({8 * rows * samples} bytes)")
        b = raw.reshape(-1, 4).astype(np.int64)
        sign = np.where(b[:, 1] & 0x80, -1.0, 1.0)
        exponent = ((b[:, 1] & 0x7F) << 1) + ((b[:, 0] & 0x80) >> 7)
        fraction = ((b[:, 0] & 0x7F) << 16) + (b[:, 3] << 8) + b[:, 2]
        values = sign * (0.5 + fraction / 16777216.0) * np.exp2(exponent - 128.0)
        values[exponent == 0] = 0.0
        data = (values[0::2] + 1j * values[1::2]).astype(np.complex64)
        return data.reshape(rows, samples).T

    def _pair(self, sniff: Sniff) -> tuple[Path, Path]:
        files = (sniff.path,) + sniff.companions
        spar = next((f for f in files if f.suffix.lower() == ".spar"), None)
        sdat = next((f for f in files if f.suffix.lower() == ".sdat"), None)
        if spar is None or sdat is None:
            raise ReaderError(f"incomplete SPAR/SDAT pair: {sniff.path.name}")
        return spar, sdat

    # --- geometry --------------------------------------------------------------------------------

    def _geometry(self, data: np.ndarray, header: dict) -> tuple[np.ndarray, np.ndarray, list]:
        """(x, y, z, points[, rows]) and the affine: the spectroscopic imaging grid, else the
        single voxel."""
        notes: list[str] = []
        grid = self._grid(data, header, notes)
        if grid is not None:
            return grid + (notes,)
        shape = (1, 1, 1) + data.shape if data.shape[1] > 1 else (1, 1, 1, data.shape[0])
        return data.reshape(shape), self.voxel(header), notes

    @classmethod
    def voxel(cls, header: dict) -> np.ndarray:
        """Affine of the single voxel, or of a 10 m voxel where the SPAR selects none."""
        if header.get("volume_selection_enable") != "yes":
            return cls.NO_VOXEL.copy()
        angles = [-header["lr_angulation"], -header["ap_angulation"], header["cc_angulation"]]
        sizes = [header["lr_size"], header["ap_size"], header["cc_size"]]
        centre = [-header["lr_off_center"], -header["ap_off_center"], header["cc_off_center"]]
        return cls.box(angles, sizes, centre)

    @staticmethod
    def box(angles: list[float], sizes: list[float], centre: list[float]) -> np.ndarray:
        """Affine of a box: diagonal sizes turned by intrinsic x, y, z angles (degrees)."""
        affine = np.eye(4)
        rotation = Rotation.from_euler("XYZ", [float(a) for a in angles], degrees=True)
        affine[:3, :3] = rotation.as_matrix() @ np.diag([float(s) for s in sizes])
        affine[:3, 3] = [float(c) for c in centre]
        return affine

    def _grid(self, data: np.ndarray, header: dict,
              notes: list[str]) -> tuple[np.ndarray, np.ndarray] | None:
        """Spectroscopic imaging rows on their grid, with its geometry; rows that are not the grid
        the SPAR states are left as they are, with a note."""
        if header.get("phase_encoding_enable") != "yes" or data.shape[1] < 2:
            return None
        sizes = {header.get(f"dim{n}_direction"): int(header.get(f"dim{n}_pnts") or 1)
                 for n in (2, 3, 4)}
        nx, ny = sizes.get("x", 1), sizes.get("y", 1)
        nz = sizes.get("z", sizes.get("slice", 1))  # 3D CSI: the slab's phase-encoded slices
        if nx * ny * nz != data.shape[1]:
            notes.append(f"phase encoding on, but the {data.shape[1]} rows are not the {nx} x {ny} "
                         f"x {nz} grid the SPAR states (dim2-dim4): kept in file order, as the "
                         "rows of a single voxel")
            return None
        grid = np.transpose(data.T.reshape(nz, ny, nx, -1), (2, 1, 0, 3))
        note = f"{nx * ny * nz} rows put on their {nx} x {ny} x {nz} grid (SPAR dim2-dim4)"
        fields = ("phase_encoding_fov", "slice_thickness", "si_lr_off_angulation",
                  "si_ap_off_angulation", "si_cc_off_angulation", "si_lr_off_center",
                  "si_ap_off_center", "si_cc_off_center")
        if any(not isinstance(header.get(key), (int, float)) for key in fields):
            notes.append(f"{note}; the SPAR states no imaging geometry: voxel positions unknown")
            return grid, np.eye(4)
        size = float(header["phase_encoding_fov"]) / nx
        height = float(header["slice_thickness"])  # one slice: the slab
        if nz > 1:  # slices slice_distance apart, else the slab shared out
            spacing = header.get("slice_distance")
            height = float(spacing) if isinstance(spacing, (int, float)) else height / nz
            note += "; the first slice lowest (along cc), as for a z dimension"
        angles = [-header["si_lr_off_angulation"], -header["si_ap_off_angulation"],
                  header["si_cc_off_angulation"]]
        centre = [-header["si_lr_off_center"], -header["si_ap_off_center"],
                  header["si_cc_off_center"]]
        affine = self.box(angles, [size, size, height], centre)
        affine[:3, :2] *= -1  # x from right to left, y from front to back
        affine[:3, 3] -= affine[:3, :3] @ ((np.array([nx, ny, nz]) - 1) / 2)
        notes.append(note)
        return grid, affine

    # --- keys ------------------------------------------------------------------------------------

    def _values(self, header: dict, sdat: Path, notes: list[str]) -> dict:
        """Standard keys: (value, SPAR field)."""
        frequency = float(header["synthesizer_frequency"]) / 1e6
        values = {
            "SpectrometerFrequency": ([frequency], "synthesizer_frequency"),
            "ResonantNucleus": ([str(header["nucleus"])], "nucleus"),
            "EchoTime": (float(header["echo_time"]) * self.MS, "echo_time"),
            "RepetitionTime": (float(header["repetition_time"]) / 1e3, "repetition_time"),
            "TxOffset": (float(header["offset_frequency"]) / frequency, "offset_frequency"),
            "Manufacturer": ("Philips", None),
            "kSpace": ([False, False, False], None),
            **Reader.conversion(),
            "OriginalFile": ([sdat.name], None),
        }
        inversion = header.get("spectrum_inversion_time")
        if isinstance(inversion, (int, float)) and inversion > 0:
            values["InversionTime"] = (float(inversion) * self.MS, "spectrum_inversion_time")
        for key, field in (("SoftwareVersions", "equipment_sw_verions"),
                           ("ProtocolName", "scan_id"), ("PatientName", "patient_name"),
                           ("PatientDoB", "patient_birth_date"),
                           ("StudyDescription", "examination_name"),
                           ("Decoupling", "de_coupling")):
            if header.get(field) is not None:
                values[key] = (str(header[field]), field)
        averages = header.get("averages")
        if isinstance(averages, (int, float)) and averages > 0:
            values["NumberOfAverages"] = (int(averages), "averages")
        date = self.SCAN_DATE.fullmatch(str(header.get("scan_date", "")))
        if date:  # of the examination: the DICOM of the same scan states it as the study's
            values["StudyDateTime"] = ("{}-{}-{}T{}".format(*date.groups()), "scan_date")
        position = self._position(header, notes)
        if position:
            values["PatientPosition"] = position
        return values

    def _position(self, header: dict, notes: list[str]) -> tuple[str, str] | None:
        """The DICOM code of patient_position and patient_orientation (head_first supine: HFS)."""
        entry, side = header.get("patient_position"), header.get("patient_orientation")
        if entry is None or side is None:
            return None
        code = (self.POSITIONS.get(str(entry)), self.ORIENTATIONS.get(str(side)))
        if None in code:
            notes.append(f"patient position '{entry} {side}' has no DICOM code here: kept as text")
            return f"{entry} {side}", "patient_position"
        return "".join(code), "patient_position"

    # --- datasets --------------------------------------------------------------------------------

    def _dataset(self, data, values, name, tags, sniff, vendor, notes, affine) -> MRSData:
        dwelltime = 1.0 / float(vendor["sample_frequency"])
        values = dict(values, DwellTime=(dwelltime, "sample_frequency"))
        notes = list(notes)
        data, tags = self.without_zero_indices(data, tags, notes)
        return self.dataset(sniff, data, dwelltime, values, vendor, name, notes, self.SOURCE,
                            affine, tags)

    def _edit_conditions(self, data: np.ndarray, tags: tuple, header: dict, sdat: Path,
                         notes: list[str]) -> tuple[np.ndarray, tuple]:
        """The interleaved transients of an edited 1H scan (scan_id or file name with mega, gaba
        or edit; an even number of rows) as pairs (DIM_DYN) by edit condition (DIM_EDIT, ON
        first). ON is the mean of the even or of the odd rows with the lower NAA per creatine
        peak; where the two are within EDIT_RATIO of each other the rows stay as they are. A pair
        with an all-zero row is left out."""
        if (tags != ("DIM_DYN",) or data.shape[-1] % 2 or header.get("nucleus") != "1H"
                or not self.EDITED.search(f"{header.get('scan_id')} {sdat.stem}")):
            return data, tags
        fids = data.reshape(data.shape[3:])
        even, odd = (self._naa_per_creatine(fids[:, k::2].mean(axis=1), header) for k in (0, 1))
        ratio = even / odd if odd else np.nan
        rule = (f"NAA (2.01 ppm) per creatine (3.03 ppm) peak height of the mean even over the "
                f"mean odd rows is {ratio:.2f}")
        low, high = self.EDIT_RATIO
        if not (ratio < low or ratio > high):
            notes.append(f"edited scan by its name, but the edit conditions of its rows could not "
                         f"be told apart: {rule}, not below {low} or above {high}; the rows are "
                         "kept in file order")
            return data, tags
        on = 0 if ratio < 1 else 1
        notes.append(f"edited scan by its name, rows split by edit condition: {rule}; ON is the "
                     f"{('even', 'odd')[on]} rows (lower NAA, which the editing pulse co-edits), "
                     f"OFF the {('odd', 'even')[on]} rows")
        pairs = np.stack((data[..., on::2], data[..., 1 - on::2]), axis=-1)
        empty = np.all(pairs == 0, axis=(0, 1, 2, 3)).any(axis=-1)
        if empty.any() and not empty.all():
            notes.append(f"pairs {', '.join(map(str, np.flatnonzero(empty)))} (rows // 2) left "
                         "out: a row of each is all zero")
            pairs = pairs[..., ~empty, :]
        edit = ("DIM_EDIT", "edit condition (NAA per creatine of the rows)",
                {"EditCondition": ["ON", "OFF"]})
        return pairs, (("DIM_DYN", "transient pairs (rows // 2)", None), edit)

    @classmethod
    def _naa_per_creatine(cls, fid: np.ndarray, header: dict) -> float:
        """NAA over creatine peak height of the magnitude spectrum, 4.65 ppm at the centre; nan
        where the spectrum does not hold both."""
        spectrum = np.abs(np.fft.fftshift(np.fft.fft(fid.conj())))
        ppm = Spectral.ppm_axis(fid.size, float(header["sample_frequency"]),
                                float(header["synthesizer_frequency"]) / 1e6)
        peaks = [spectrum[np.abs(ppm - centre) <= cls.PEAK] for centre in (cls.NAA, cls.CREATINE)]
        if any(not peak.size for peak in peaks) or not peaks[1].max() > 0:
            return np.nan
        return float(peaks[0].max() / peaks[1].max())

    def _hyper(self, data, values, name, sniff, vendor, notes, affine) -> list[MRSData]:
        blocks, extra = self.hyper_blocks(data, values)
        return [self._dataset(block, block_values, name + suffix, tags, sniff, vendor,
                              notes + extra, affine)
                for suffix, block, block_values, tags in blocks]

    @classmethod
    def hyper_blocks(cls, data: np.ndarray, values: dict, lead: tuple = ()) -> tuple[list, list]:
        """A HYPER act scan's short-TE block (the first 32 transients of the last axis) and its
        HERCULES conditions A to D in turn: (name suffix, data, values, dimension tags) of each,
        ``lead`` the tags before the transients, and the notes."""
        short, edited = data[..., : cls.HYPER_SHORT_ROWS], data[..., cls.HYPER_SHORT_ROWS:]
        complete = edited.shape[-1] // 4 * 4
        notes = []
        if complete < edited.shape[-1]:
            notes.append(f"edited block: {edited.shape[-1] - complete} transients of an "
                         "incomplete set of four conditions left out")
        edited = edited[..., :complete]
        edited = edited.reshape(edited.shape[:-1] + (complete // 4, 4)).swapaxes(-2, -1)
        short_values = dict(values, EchoTime=(cls.HYPER_SHORT_TE, None),
                            WaterSuppressed=(True, None))
        edited_values = dict(values, EchoTime=(cls.HYPER_EDITED_TE, None),
                             WaterSuppressed=(True, None),
                             EditPulse=(cls.HERCULES_EDIT_PULSES, None))
        conditions = ("DIM_EDIT", "HERCULES j-difference editing, four conditions",
                      {"EditCondition": list(cls.HERCULES)})
        return [("_hyper_short_te", short, short_values, lead + ("DIM_DYN",)),
                ("_hyper_edited", edited, edited_values, lead + (conditions, "DIM_DYN"))], notes

    def _hyper_ref(self, data, values, name, *args) -> list[MRSData]:
        """Water references: every 32nd row, the first at the edited (80 ms) echo time, then
        alternating with the short (35 ms) one."""
        references = data[..., :: self.HYPER_SHORT_ROWS]
        edited, short = references[..., 0::2], references[..., 1::2]
        short_values = dict(values, EchoTime=(self.HYPER_SHORT_TE, None),
                            WaterSuppressed=(False, None))
        edited_values = dict(values, EchoTime=(self.HYPER_EDITED_TE, None),
                             WaterSuppressed=(False, None))
        return [self._dataset(short, short_values, f"{name}_hyper_ref_short_te", ("DIM_DYN",),
                              *args),
                self._dataset(edited, edited_values, f"{name}_hyper_ref_edited", ("DIM_DYN",),
                              *args)]
