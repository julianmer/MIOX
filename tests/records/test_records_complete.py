####################################################################################################
#                                     test_records_complete.py                                     #
####################################################################################################
#                                                                                                  #
# Authors: J. P. Merkofer (j.p.merkofer@tue.nl)                                                    #
#                                                                                                  #
# Created: 02/12/26                                                                                #
#                                                                                                  #
# Purpose: The records cover what they should: a read record for every file and folder that        #
#          scripts/update_records.py reads, and a sniff record for every read record.              #
#                                                                                                  #
####################################################################################################


#*************#
#   imports   #
#*************#
from __future__ import annotations

import json

import pytest

# own
from tests.conftest import RECORDS
from tests.records.records import ReadRecords


@pytest.mark.data
def test_read_records_are_the_targets(public_data):
    """Every target has a read record, and every read record of a fetched file is a target."""
    records = ReadRecords()
    fetched = {k for k in records.expected()
               if (public_data / k).exists() and not records.is_lfs_pointer(public_data / k)}
    targets = {p.relative_to(public_data).as_posix() for p in records.targets()}
    assert sorted(targets - fetched) == []
    assert sorted(fetched - targets) == []


def test_every_read_record_has_a_sniff_record():
    sniffs = json.loads((RECORDS / "sniff.json").read_text())
    assert sorted(ReadRecords().expected().keys() - sniffs.keys()) == []
