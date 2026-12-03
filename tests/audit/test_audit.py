####################################################################################################
#                                          test_audit.py                                           #
####################################################################################################
#                                                                                                  #
# Authors: J. P. Merkofer (j.p.merkofer@tue.nl)                                                    #
#                                                                                                  #
# Created: 02/10/26                                                                                #
#                                                                                                  #
# Purpose: Coverage audit on synthetic NIfTI-MRS files: standard, other and unused fields, a       #
#          nested block covered by the key read from it, and one table per vendor header. No test  #
#          data needed.                                                                            #
#                                                                                                  #
####################################################################################################


#*************#
#   imports   #
#*************#
from __future__ import annotations

import numpy as np
from nifti_mrs.create_nmrs import gen_nifti_mrs

# own
from miox.audit import Auditor, Status
from miox.cli import CLI
from miox.data import MRSData, Provenance
from miox.meta import Meta
from miox.sniffing import Format


def _nifti_mrs(path, echo_time=0.03):
    image = gen_nifti_mrs(np.ones((1, 1, 1, 64), complex), 2.5e-4, 123.2, "1H", no_conj=True)
    image.add_hdr_field("EchoTime", echo_time)
    image.add_hdr_field("my_block", {"a": 1, "b": 2}, doc="test block")
    image.save(path)
    return path


def test_audit_statuses(tmp_path):
    path = _nifti_mrs(tmp_path / "svs.nii.gz")
    [coverage] = Auditor().audit(path)
    fields = {f.path: f for f in coverage.fields}
    assert fields["header_extension/EchoTime"].status == Status.STANDARD
    assert fields["nifti/pixdim"].key == "DwellTime"
    assert fields["header_extension/my_block/a"].status == Status.OTHER
    assert fields["header_extension/my_block/a"].key == "my_block"
    assert fields["nifti/descrip"].status == Status.UNUSED
    assert sum(coverage.summary().values()) == len(coverage.fields)


def _dataset(name, vendor, read):
    """A spectroscopy dataset with ``vendor`` as its header and keys read from fields of it."""
    meta = Meta(vendor)
    for key, field in read.items():
        meta.set(key, 1.0, "test", field)
    provenance = Provenance((), Format.NIFTI_MRS, "test", {})
    return MRSData(np.ones((1, 1, 1, 8), complex), 1e-4, np.eye(4), meta, provenance, name=name)


def test_one_table_per_vendor_header(tmp_path, monkeypatch):
    shared = {"te": 30, "tr": 2000}
    datasets = [
        _dataset("scan", shared, {"EchoTime": "te"}),
        _dataset("water", shared, {}),
        _dataset("other", {"te": 30, "tr": 2000, "flip": 90}, {"RepetitionTime": "tr"}),
        _dataset("no header", {}, {}),
    ]
    auditor = Auditor()
    monkeypatch.setattr(auditor.loader, "load", lambda path: datasets)
    first, second = auditor.audit(tmp_path / "x")
    assert first.datasets == ("scan", "water") and second.datasets == ("other",)
    assert {f.path: f.status for f in first.fields} == {"te": Status.STANDARD,
                                                        "tr": Status.UNUSED}
    assert {f.path: f.key for f in second.fields} == {"te": "", "tr": "RepetitionTime",
                                                      "flip": ""}
    assert "Datasets: scan, water." in first.to_markdown()


def test_command_prints_a_table_per_header(tmp_path, capsys):
    _nifti_mrs(tmp_path / "a.nii.gz")
    _nifti_mrs(tmp_path / "b.nii.gz", echo_time=0.035)
    assert CLI().run(["audit", str(tmp_path)]) == 0
    assert capsys.readouterr().out.count("# Coverage: ") == 2
