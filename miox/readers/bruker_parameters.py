####################################################################################################
#                                       bruker_parameters.py                                       #
####################################################################################################
#                                                                                                  #
# Authors: J. P. Merkofer (j.p.merkofer@tue.nl)                                                    #
#                                                                                                  #
# Created: 04/12/26                                                                                #
#                                                                                                  #
# Purpose: Parser for Bruker ParaVision parameter files (acqp, method, visu_pars, reco, subject):  #
#          JCAMP-DX text with ParaVision's arrays, strings and structs as parameter values.        #
#                                                                                                  #
####################################################################################################


#*************#
#   imports   #
#*************#
from __future__ import annotations

import re
from collections.abc import Iterator
from pathlib import Path
from typing import Any

# own
from miox.readers.base import ReaderError


#**************************************************************************************************#
#                                         BrukerParameters                                         #
#**************************************************************************************************#
#                                                                                                  #
# A parameter file is a list of entries ``##label=value``; a value runs over the following lines   #
# up to the next entry, lines starting with ``$$`` are comments and ``##END=`` closes the file.    #
# Labels of ParaVision's own parameters start with ``$``, which the name leaves out; the values of #
# the JCAMP-DX header entries (TITLE, JCAMPDX, ...) are kept as text. Every other value is made of #
# - numbers and words, separated by blanks: a number becomes an int or a float, several numbers a  #
#   list of ints, or of floats when one of them is no int; a word stays text;                      #
# - strings ``<text>``, kept with their brackets: a backslash gives the next character as text     #
#   (``\>``, ``\<``, a line break), a line break alone is a wrap and no text;                      #
# - structs ``(item, item, ...)``, each a list of its items, structs inside structs included;      #
# - repeats ``@n*(value)``, written out n times.                                                   #
# A value may start with the array size ``( n, m, ... )``: numbers are then nested to that size    #
# (one row of one number stays that number). One struct is its list of items, several structs a    #
# list of them. A value that does not follow these rules is kept as its text.                      #
#                                                                                                  #
#**************************************************************************************************#
class BrukerParameters:
    HEADER = ("TITLE", "JCAMPDX", "JCAMP-DX", "DATA TYPE", "DATATYPE", "ORIGIN", "OWNER")
    VERSION = ("JCAMPDX", "JCAMP-DX")
    SIZE = re.compile(r"\(\s*\d+(?:\s*,\s*\d+)*\s*\)")
    NUMBER = re.compile(r"[+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?")
    REPEAT = re.compile(r"@(\d+)\*\(")

    def read(self, path: Path) -> dict[str, Any]:
        """The parameters of the file by name, in file order."""
        raw = path.read_bytes()
        try:
            text = raw.decode("utf-8")
        except UnicodeDecodeError:
            text = raw.decode("latin-1")
        parameters = {}
        for label, lines in self._entries(text):
            if label in self.HEADER:
                parameters[label] = "\n".join(lines)
            else:
                parameters[label.replace("$", "")] = self._value("\n".join(lines))
        if not any(name in parameters for name in self.VERSION):
            raise ReaderError(f"{path.name}: no ParaVision parameter file (no ##JCAMPDX= entry)")
        return parameters

    @staticmethod
    def _entries(text: str) -> Iterator[tuple[str, list[str]]]:
        """Each entry as its label and the lines of its value, comments left out."""
        label, lines = None, []
        for line in text.splitlines():
            if line.startswith("$$"):
                continue
            if line.startswith("##"):
                if label is not None:
                    yield label, lines
                label, _, first = line[2:].partition("=")
                label = label.strip()
                if label == "END":
                    return
                lines = [first.lstrip()]
            elif label is not None:
                lines.append(line)
        if label is not None:
            yield label, lines

    def _value(self, text: str) -> Any:
        size = None
        match = self.SIZE.match(text)
        if match and text[match.end():].strip():
            size = [int(n) for n in match.group()[1:-1].split(",")]
            text = text[match.end():].lstrip()
        try:
            elements, end = self._sequence(text, 0)
            if end != len(text):
                raise ValueError(f"{text[end]!r} outside a struct")
        except (ValueError, IndexError):
            return text
        if elements and all(isinstance(e, list) for e in elements):
            return elements[0] if len(elements) == 1 else elements
        value = self._typed(elements)
        if size and isinstance(value, list) and not isinstance(value[0], (str, list)):
            return self._nested(value, size)
        return value

    def _sequence(self, text: str, i: int) -> tuple[list, int]:
        """The elements from ``i`` up to a ``,`` or ``)`` outside any of them, or the end of the
        text, and where they stop."""
        elements = []
        while i < len(text) and text[i] not in ",)":
            if text[i].isspace():
                i += 1
            elif text[i] == "<":
                string, i = self._string(text, i + 1)
                elements.append(string)
            elif text[i] == "(":
                struct, i = self._struct(text, i + 1)
                elements.append(struct)
            elif (repeat := self.REPEAT.match(text, i)):
                repeated, i = self._sequence(text, repeat.end())
                if text[i] != ")":
                    raise ValueError("repeat without ')'")
                elements += repeated * int(repeat.group(1))
                i += 1
            else:
                start = i
                while i < len(text) and not text[i].isspace() and text[i] not in ",)":
                    i += 1
                elements.append(text[start:i])
        return elements, i

    @staticmethod
    def _string(text: str, i: int) -> tuple[str, int]:
        """The string whose ``<`` was read, up to its ``>``, and where it stops."""
        characters = ["<"]
        while text[i] != ">":
            if text[i] == "\\":
                i += 1
                characters.append(text[i])
            elif text[i] != "\n":
                characters.append(text[i])
            i += 1
        return "".join(characters) + ">", i + 1

    def _struct(self, text: str, i: int) -> tuple[list, int]:
        """The items of the struct whose ``(`` was read, up to its ``)``, and where it stops."""
        items = []
        while True:
            elements, i = self._sequence(text, i)
            items.append(self._typed(elements))
            if text[i] == ")":
                return items, i + 1
            i += 1

    def _typed(self, elements: list) -> Any:
        """One element as itself, several as a list: numbers when all are, else as read; no
        element is an empty text."""
        if not elements:
            return ""
        words = [e for e in elements if isinstance(e, str) and not e.startswith("<")]
        if len(words) < len(elements) or not all(self.NUMBER.fullmatch(w) for w in words):
            return elements[0] if len(elements) == 1 else elements
        try:
            numbers = [int(w) for w in words]
        except ValueError:
            numbers = [float(w) for w in words]
        return numbers[0] if len(numbers) == 1 else numbers

    @staticmethod
    def _nested(values: list, size: list[int]) -> list:
        """``values`` nested to ``size``, the last dimension fastest; as they are when their
        count is another."""
        count = 1
        for n in size:
            count *= n
        if len(values) != count:
            return values
        for n in reversed(size[1:]):
            values = [values[i:i + n] for i in range(0, len(values), n)]
        return values
