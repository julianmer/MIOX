####################################################################################################
#                                             audit.py                                             #
####################################################################################################
#                                                                                                  #
# Authors: J. P. Merkofer (j.p.merkofer@tue.nl)                                                    #
#                                                                                                  #
# Created: 01/10/26                                                                                #
#                                                                                                  #
# Purpose: Coverage audit: every field of each vendor header of a file, and whether a standard     #
#          key, some other key, or nothing is read from it; one table per vendor header.           #
#                                                                                                  #
####################################################################################################


#*************#
#   imports   #
#*************#
from __future__ import annotations

import json
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path

# own
from miox.meta.keys import KeyTable
from miox.readers import Loader
from miox.sniffing import Format


#**************************************************************************************************#
#                                              Status                                              #
#**************************************************************************************************#
#                                                                                                  #
# What is read from a header field.                                                                #
#                                                                                                  #
#**************************************************************************************************#
class Status(StrEnum):
    STANDARD = "standard"  # a key of the key table
    OTHER = "other"  # a key outside the key table, e.g. a user-defined NIfTI-MRS key
    UNUSED = "unused"  # nothing


#**************************************************************************************************#
#                                              Field                                               #
#**************************************************************************************************#
#                                                                                                  #
# One field of an audited vendor header.                                                           #
#                                                                                                  #
#**************************************************************************************************#
@dataclass(frozen=True)
class Field:
    path: str
    status: Status
    key: str
    """The key read from this field, empty if none."""
    value: str
    """Short preview of the value."""


#**************************************************************************************************#
#                                             Coverage                                             #
#**************************************************************************************************#
#                                                                                                  #
# The audit of one vendor header of a file: all its fields, the datasets that have it, counts and  #
# a Markdown table.                                                                                #
#                                                                                                  #
#**************************************************************************************************#
@dataclass(frozen=True)
class Coverage:
    path: Path
    format: Format
    fields: tuple[Field, ...]
    datasets: tuple[str, ...] = ()
    """Names of the datasets the header belongs to."""

    def summary(self) -> dict[Status, int]:
        counts = dict.fromkeys(Status, 0)
        for f in self.fields:
            counts[f.status] += 1
        return counts

    def to_markdown(self) -> str:
        s = self.summary()
        names = ", ".join(name for name in self.datasets if name)
        lines = [
            f"# Coverage: `{self.path.name}` ({self.format})",
            "",
            *([f"Datasets: {names}.", ""] if names else []),
            f"{len(self.fields)} header fields: {s[Status.STANDARD]} read into standard keys, "
            f"{s[Status.OTHER]} into other keys, {s[Status.UNUSED]} unused.",
            "",
            "| field | status | key | value |",
            "|---|---|---|---|",
        ]
        for f in self.fields:
            lines.append(f"| `{f.path}` | {f.status} | {f.key} | {f.value} |")
        return "\n".join(lines) + "\n"


#**************************************************************************************************#
#                                             Auditor                                              #
#**************************************************************************************************#
#                                                                                                  #
# Loads a file and matches each of its vendor headers against the fields the keys of the datasets  #
# with that header were read from (datasets whose headers hold the same fields share one; a        #
# dataset without a header has none). A key read from a nested block covers every field inside it. #
#                                                                                                  #
#**************************************************************************************************#
class Auditor:
    PREVIEW_LIMIT = 60  # characters of a value shown in the table

    def __init__(self):
        self.loader = Loader()
        self.keys = KeyTable()

    def audit(self, path: str | Path) -> list[Coverage]:
        """Audit the metadata coverage of one file: one Coverage per vendor header in it (one
        without fields when no dataset has a header)."""
        path = Path(path)
        datasets = self.loader.load(path)
        headers: dict[str, list] = {}  # the header's fields as text -> the datasets that have it
        for d in datasets:
            if d.meta.vendor:
                headers.setdefault(json.dumps(d.meta.vendor_fields(), default=str), []).append(d)
        return [self._coverage(path, group) for group in list(headers.values()) or [datasets]]

    def _coverage(self, path: Path, datasets: list) -> Coverage:
        """The audit of the vendor header the ``datasets`` share."""
        read_from = {}  # vendor field -> key
        for d in datasets:
            read_from.update({field: key for key, field in d.meta.fields.items()})
        fields = []
        for field, value in datasets[0].meta.vendor_fields().items():
            key = self._key(field, read_from)
            if not key:
                status = Status.UNUSED
            elif key in self.keys:
                status = Status.STANDARD
            else:
                status = Status.OTHER
            fields.append(Field(field, status, key, self._preview(value)))
        return Coverage(path, datasets[0].provenance.format, tuple(fields),
                        tuple(d.name for d in datasets))

    @staticmethod
    def _key(field: str, read_from: dict[str, str]) -> str:
        parts = field.split("/")
        for n in range(len(parts), 0, -1):
            key = read_from.get("/".join(parts[:n]))
            if key:
                return key
        return ""

    def _preview(self, value) -> str:
        text = json.dumps(value, default=str)
        if len(text) > self.PREVIEW_LIMIT:
            text = text[: self.PREVIEW_LIMIT - 1] + "…"
        return text.replace("|", "\\|")
