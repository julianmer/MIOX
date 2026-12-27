####################################################################################################
#                                           metaimage.py                                           #
####################################################################################################
#                                                                                                  #
# Authors: J. P. Merkofer (j.p.merkofer@tue.nl)                                                    #
#                                                                                                  #
# Created: 04/10/26                                                                                #
#                                                                                                  #
# Purpose: Reader for MetaImage files (.mha with attached data, .mhd with a detached data file),   #
#          the ITK/MetaIO image format.                                                            #
#                                                                                                  #
####################################################################################################


#*************#
#   imports   #
#*************#
from __future__ import annotations

import zlib
from pathlib import Path

import numpy as np

# own
from miox.data import MRImage
from miox.meta.meta import Meta
from miox.readers.base import Reader, ReaderError
from miox.sniffing import Format, Sniff


#**************************************************************************************************#
#                                         MetaImageReader                                          #
#**************************************************************************************************#
#                                                                                                  #
# "Key = value" lines up to ElementDataFile, which names the data file (LOCAL: the bytes that      #
# follow; a file name; LIST: one file per slice named on the following lines; a printf pattern     #
# with a range). DimSize gives the sizes, the first axis fastest; ElementType the MetaIO type;     #
# TransformMatrix (direction cosines, row-major; also written Rotation or Orientation) and Offset  #
# (also Position or Origin) the geometry in ITK's patient space (LPS, turned into RAS here);       #
# ElementSpacing the voxel size; ElementNumberOfChannels a trailing channel dimension.             #
# CompressedData marks zlib-compressed bytes, BinaryData = False numbers written as text;          #
# BinaryDataByteOrderMSB (or ElementByteOrderMSB) the byte order; HeaderSize the bytes to skip in  #
# a data file (-1: the data are its last bytes). Values are stored as written.                     #
#                                                                                                  #
#**************************************************************************************************#
class MetaImageReader(Reader):
    FORMATS = (Format.METAIMAGE,)
    SOURCE = "MetaImage header"
    TYPES = {
        "MET_CHAR": "i1", "MET_UCHAR": "u1", "MET_SHORT": "i2", "MET_USHORT": "u2",
        "MET_INT": "i4", "MET_UINT": "u4", "MET_LONG": "i4", "MET_ULONG": "u4",
        "MET_LONG_LONG": "i8", "MET_ULONG_LONG": "u8", "MET_FLOAT": "f4", "MET_DOUBLE": "f8",
    }
    LPS_TO_RAS = np.array([-1.0, -1.0, 1.0])
    BYTE_ORDER_MSB = ("BinaryDataByteOrderMSB", "ElementByteOrderMSB")  # names of one MetaIO field
    MATRIX = ("TransformMatrix", "Rotation", "Orientation")
    OFFSET = ("Offset", "Position", "Origin")
    KEYS = {  # standard key: header keys, the first one stated is read
        "Modality": ("Modality",),
        "PatientName": ("PatientName",),
        "PatientID": ("PatientID", "ITK_PatientID"),  # ITK_: ITK's metadata dictionary entry
        "StudyDescription": ("StudyDescription",),
        "SeriesDescription": ("SeriesDescription",),
    }

    def read(self, sniff: Sniff) -> list[MRImage]:
        header, offset = self._header(sniff.path)
        try:
            data = self._data(sniff.path, header, offset)
        except (ValueError, OSError, KeyError) as e:
            raise ReaderError(f"{sniff.path.name}: {e}") from e
        ndims = int(header["NDims"])
        notes = []
        channels = int(header.get("ElementNumberOfChannels", 1))
        while data.ndim - (channels > 1) < 3:
            data = np.expand_dims(data, data.ndim - (channels > 1))
        affine = self._affine(header, ndims, notes)
        meta = Meta({"header": header})
        for key, fields in self.KEYS.items():
            field = next((f for f in fields if header.get(f)), None)
            if field:
                meta.set(key, header[field], f"{self.SOURCE}: {field}", f"header/{field}")
        if "AnatomicalOrientation" in header:
            meta.set("metaimage_AnatomicalOrientation", header["AnatomicalOrientation"],
                     f"{self.SOURCE}: AnatomicalOrientation", "header/AnatomicalOrientation")
        dims = ("volume",) * max(data.ndim - 3 - (channels > 1), 0)
        dims += ("channel",) if channels > 1 else ()
        name = sniff.path.name.rsplit(".", 1)[0]
        return [MRImage(data, affine, meta, self.provenance(sniff, tuple(notes)), name, dims)]

    def _header(self, path: Path) -> tuple[dict[str, str], int]:
        header: dict[str, str] = {}
        with open(path, "rb") as fh:
            while True:
                line = fh.readline()
                if not line:
                    break
                text = line.decode("utf-8", "replace").strip()
                if "=" not in text:
                    continue
                key, value = (part.strip() for part in text.split("=", 1))
                header[key] = value
                if key == "ElementDataFile":
                    break
            offset = fh.tell()
        if "NDims" not in header or "DimSize" not in header or "ElementType" not in header:
            raise ReaderError(f"{path.name}: header without NDims, DimSize or ElementType")
        return header, offset

    def _data(self, path: Path, header: dict[str, str], offset: int) -> np.ndarray:
        sizes = [int(v) for v in header["DimSize"].split()]
        dtype = np.dtype(self.TYPES[header["ElementType"].strip()])
        if dtype.itemsize > 1:
            big = self._flag(header, *self.BYTE_ORDER_MSB)
            dtype = dtype.newbyteorder(">" if big else "<")
        channels = int(header.get("ElementNumberOfChannels", 1))
        count = int(np.prod(sizes)) * channels
        compressed = self._flag(header, "CompressedData")
        spec = header["ElementDataFile"].strip()
        skip = int(header.get("HeaderSize", 0) or 0)
        if spec.upper() == "LOCAL":
            files, skip = [path], offset
        else:
            files = self._files(path, spec)
        tail = None
        if skip == -1:  # the data are the last bytes of every file
            if "BinaryData" in header and not self._flag(header, "BinaryData"):
                raise ValueError("HeaderSize -1 does not locate data written as text")
            if compressed and "CompressedDataSize" not in header:
                raise ValueError("HeaderSize -1 with compressed data needs CompressedDataSize")
            tail = count * dtype.itemsize // len(files)
            tail = int(header["CompressedDataSize"]) if compressed else tail
        blobs = [self._bytes(f, skip, compressed, tail) for f in files]
        if "BinaryData" in header and not self._flag(header, "BinaryData"):
            raw = np.concatenate([np.array(b.split(), dtype.newbyteorder("=")) for b in blobs])
        else:
            size = dtype.itemsize
            raw = np.concatenate(
                [np.frombuffer(b[: (len(b) // size) * size], dtype) for b in blobs])
        if raw.size < count:
            raise ValueError(f"{raw.size} values, expected {count}")
        shape = sizes[::-1] + ([channels] if channels > 1 else [])
        data = raw[:count].reshape(shape)
        order = list(range(len(sizes)))[::-1] + ([len(sizes)] if channels > 1 else [])
        return np.transpose(data, order)

    @staticmethod
    def _flag(header: dict[str, str], *keys: str) -> bool:
        """True when the first of the keys the header has says so."""
        value = next((header[key] for key in keys if key in header), "False")
        return value.strip().lower() == "true"

    @staticmethod
    def _bytes(path: Path, skip: int, compressed: bool, tail: int | None = None) -> bytes:
        """The data bytes of a file after ``skip`` bytes, or its last ``tail`` bytes."""
        with open(path, "rb") as fh:
            fh.seek(skip if skip > 0 else 0)
            blob = fh.read()
        if tail is not None:
            blob = blob[max(len(blob) - tail, 0):]
        return zlib.decompress(blob) if compressed else blob

    @staticmethod
    def _files(path: Path, spec: str) -> list[Path]:
        parts = spec.split()
        if parts[0].upper() == "LIST":
            text = path.read_text(errors="replace")
            after = text.split("ElementDataFile", 1)[1].split("\n", 1)[1]
            return [path.parent / line.strip() for line in after.splitlines() if line.strip()]
        if len(parts) >= 3 and "%" in parts[0]:
            pattern, start, stop = parts[0], int(parts[1]), int(parts[2])
            step = int(parts[3]) if len(parts) > 3 else 1
            return [path.parent / (pattern % n) for n in range(start, stop + 1, step)]
        return [path.parent / spec]

    def _affine(self, header: dict[str, str], ndims: int, notes: list[str]) -> np.ndarray:
        n = min(ndims, 3)
        stated = header.get("ElementSpacing") or header.get("ElementSize") or "1 " * ndims
        spacing = [float(v) for v in stated.split()][:n]
        spacing += [1.0] * (3 - len(spacing))
        matrix = np.eye(3)
        stated = next((header[key] for key in self.MATRIX if key in header), None)
        if stated is not None:
            values = [float(v) for v in stated.split()]
            if len(values) == ndims * ndims:
                matrix[:n, :n] = np.asarray(values).reshape(ndims, ndims)[:n, :n].T
        offset = np.zeros(3)
        stated = next((header[key] for key in self.OFFSET if key in header), None)
        if stated is not None:
            values = [float(v) for v in stated.split()]
            offset[: min(len(values), 3)] = values[:3]
        else:
            notes.append("no Offset: origin at zero")
        affine = np.eye(4)
        affine[:3, :3] = matrix * np.asarray(spacing)
        affine[:3, 3] = offset
        affine[:3, :] *= self.LPS_TO_RAS[:, np.newaxis]  # ITK's patient space is LPS
        return affine
