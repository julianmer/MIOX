####################################################################################################
#                                        update_records.py                                         #
####################################################################################################
#                                                                                                  #
# Authors: J. P. Merkofer (j.p.merkofer@tue.nl)                                                    #
#                                                                                                  #
# Created: 01/10/26                                                                                #
#                                                                                                  #
# Purpose: Regenerates the records from the public data under tests/data: sniff.json for every     #
#          file except obvious non-data and for every file or folder with a read record, read.json #
#          for every file with a reader and every folder of a folder format. Records of files no   #
#          longer present are kept so a subset fetch never erases the full set; --prune removes    #
#          them.                                                                                   #
#                                                                                                  #
####################################################################################################


#*************#
#   imports   #
#*************#
from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

# own
from miox import Format, Sniffer  # noqa: E402
from tests.conftest import PUBLIC_DATA, RECORDS  # noqa: E402
from tests.records.records import ReadRecords  # noqa: E402


#**************************************************************************************************#
#                                          RecordUpdater                                           #
#**************************************************************************************************#
#                                                                                                  #
# Sniffs every public data file and reads every one that has a reader, merging the results into    #
# the records: all files, or those whose path holds one of the given texts. What changes in the    #
# sniff and read records is summed up by field before anything is written; a dry run stops         #
# there. Records that become errors are written only when allowed.                                 #
#                                                                                                  #
#**************************************************************************************************#
class RecordUpdater:
    IGNORE_SUFFIXES = {
        ".png",
        ".jpg",
        ".jpeg",
        ".pdf",
        ".md",
        ".py",
        ".mat",
        ".json",
        ".log",
        ".csv",
        ".tex",
        ".gitattributes",
        ".gitignore",
        ".zip",
        ".part",  # a download in progress
    }
    IGNORE_NAMES = {".DS_Store", ".fetched", ".fetching"}  # the last two: fetch markers
    INDEX = re.compile(r"\[\d+\]")  # the index of a dataset or value in a record's path
    IGNORE_FOLDERS = {"augmentrum_reference"}  # arrays derived by scripts, not files of a format

    def __init__(self, only: tuple[str, ...] = (), dry: bool = False, allow_errors: bool = False,
                 prune: bool = False):
        self.sniffer = Sniffer()
        self.reads = ReadRecords()
        self.out = RECORDS / "sniff.json"
        self.only, self.dry, self.allow_errors, self.prune = only, dry, allow_errors, prune

    def run(self) -> int:
        targets = [p for p in self.reads.targets() if self.wanted(p)]
        sniffs_before, sniffs = self.sniff(targets)
        reads_before, reads = self.read(targets)
        self.summary("sniff", sniffs_before, sniffs)
        self.summary("read", reads_before, reads)
        errors = [k for k, v in sorted(reads.items())
                  if self.reads.is_error(v) and not self.reads.is_error(reads_before.get(k))]
        if errors:
            print(f"{len(errors)} records would be new errors:")
            for key in errors:
                print(f"  {key}: {reads[key]['error']}")
        if self.dry:
            print("nothing written (dry run)")
            return 0
        if errors and not self.allow_errors:
            print("nothing written: new error records are written only with --allow-errors")
            return 1
        self.out.write_text(json.dumps(dict(sorted(sniffs.items())), indent=1) + "\n")
        print(f"{len(sniffs)} records in {self.out}")
        lines = (f"{json.dumps(k)}: {json.dumps(v)}" for k, v in sorted(reads.items()))
        self.reads.PATH.write_text("{\n" + ",\n".join(lines) + "\n}\n")  # one line per file
        print(f"{len(reads)} records in {self.reads.PATH}")
        return 0

    def wanted(self, path: Path) -> bool:
        relpath = path.relative_to(PUBLIC_DATA).as_posix()
        return not self.only or any(text in relpath for text in self.only)

    def summary(self, name: str, before: dict, after: dict) -> None:
        """Prints how many records change and, by field, how often."""
        changed, fields = 0, Counter()
        for key in sorted(before.keys() | after.keys()):
            error = self.reads.is_error(after.get(key))
            if key not in after:
                kinds = ["record removed"]
            elif key not in before:
                kinds = ["record added as an error" if error else "record added"]
            elif self.reads.is_error(before[key]) != error:
                kinds = ["now an error" if error else "no longer an error"]
            else:
                kinds = []
                for line in self.reads.differences(before[key], after[key]):
                    where, _, what = line.partition(": ")
                    kind = what if what in ("unexpected", "missing") else "changed"
                    kinds.append(f"{self.INDEX.sub('[]', where)} {kind}")
            changed += bool(kinds)
            fields.update(kinds)
        print(f"{changed} {name} records differ" + (":" if changed else ""))
        for field, count in fields.most_common():
            print(f"  {count:6d}  {field}")

    def sniff(self, targets: list[Path]) -> tuple[dict, dict]:
        """The sniff records before and after: every data file and every read target."""
        before = json.loads(self.out.read_text()) if self.out.is_file() else {}
        records = dict(before)
        paths = sorted(set(filter(self.wanted, self._data_files())) | set(targets))
        for path in paths:
            s = self.sniffer.sniff(path)
            records[path.relative_to(PUBLIC_DATA).as_posix()] = {
                "format": s.format,
                "vendor": s.vendor,
                "kind": s.kind,
            }
        print(f"{len(paths)} files and folders sniffed")
        return before, self._stale("sniff", self._one_slice_per_series(records))

    @staticmethod
    def _one_slice_per_series(records: dict) -> dict:
        """DICOM image files are recorded one per folder: the series are checked as wholes."""
        kept, folders = {}, set()
        for key, record in sorted(records.items()):
            folder = key.rsplit("/", 1)[0]
            if record["format"] == str(Format.DICOM_IMAGE):
                if folder in folders:
                    continue
                folders.add(folder)
            kept[key] = record
        return kept

    def read(self, targets: list[Path]) -> tuple[dict, dict]:
        """The read records before and after."""
        before = self.reads.expected()
        records = dict(before)
        for path in targets:
            records[path.relative_to(PUBLIC_DATA).as_posix()] = self.reads.record(path)
        print(f"{len(targets)} files and folders read")
        return before, self._stale("read", records)

    def _stale(self, name: str, records: dict) -> dict:
        """``records`` without those of files no longer under tests/data when pruning; else
        they are kept and counted."""
        stale = {k for k in records
                 if self.wanted(PUBLIC_DATA / k) and not (PUBLIC_DATA / k).exists()}
        if stale and not self.prune:
            print(f"{len(stale)} {name} records of files no longer under tests/data kept "
                  "(--prune removes them)")
            return records
        return {k: v for k, v in records.items() if k not in stale}

    def _data_files(self):
        for path in sorted(q for top in PUBLIC_DATA.iterdir() for q in top.rglob("*")):
            if (
                not path.is_file()
                or path.name in self.IGNORE_NAMES
                or path.suffix.lower() in self.IGNORE_SUFFIXES
            ):
                continue
            if ".git" in path.parts or self.IGNORE_FOLDERS & set(path.parts) \
                    or self.reads.is_lfs_pointer(path):
                continue
            yield path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Update the sniff and read records.")
    parser.add_argument("only", nargs="*",
                        help="texts: only files whose path holds one of them (default: all)")
    parser.add_argument("--dry-run", action="store_true",
                        help="show what would change in the records, write nothing")
    parser.add_argument("--allow-errors", action="store_true",
                        help="write records that become errors (a file read before, or new)")
    parser.add_argument("--prune", action="store_true",
                        help="remove the records of files no longer under tests/data")
    arguments = parser.parse_args()
    updater = RecordUpdater(tuple(arguments.only), arguments.dry_run, arguments.allow_errors,
                            arguments.prune)
    sys.exit(updater.run())
