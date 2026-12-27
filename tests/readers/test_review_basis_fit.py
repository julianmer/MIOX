####################################################################################################
#                                     test_review_basis_fit.py                                     #
####################################################################################################
#                                                                                                  #
# Authors: J. P. Merkofer (j.p.merkofer@tue.nl)                                                    #
#                                                                                                  #
# Created: 02/12/26                                                                                #
#                                                                                                  #
# Purpose: Edge cases of the basis-set, fit-result and phantom readers on synthetic files: LCModel #
#          .RAW files with their control or MakeBasis files, LCModel basis sets and output tables, #
#          TARQUIN and Vespa files, FSL-MRS, Osprey, ProFit, MARSS, MRS-Sim and spant basis or     #
#          data without optional values, Osprey containers, SpinWizard folders and KomaMRI motion. #
#                                                                                                  #
####################################################################################################


#*************#
#   imports   #
#*************#
from __future__ import annotations

import base64
import json
import zlib
from pathlib import Path

import h5py
import numpy as np
import pytest
import scipy.io

# own
import miox
from miox.readers.base import ReaderError
from miox.readers.spant_rds import RObject, RSerial, SpantRdsReader
from miox.sniffing import Format, Kind, Sniff

SPANT = Path(__file__).parents[1] / "data/spant/tests/testthat/abfit_sim_mrs_data.rds"


def _fid(frequency: float = 100, n: int = 64) -> np.ndarray:
    t = np.arange(n) * 2.5e-4
    return np.exp(2j * np.pi * frequency * t - t / 0.05)


def _cell(*items) -> np.ndarray:
    cell = np.empty((1, len(items)), dtype=object)
    for i, item in enumerate(items):
        cell[0, i] = item
    return cell


#**************************************************************************************************#
#                                          LCModel .RAW                                            #
#**************************************************************************************************#
NMID = " $NMID\n ID='x', FMTDAT='(2E15.6)'\n $END\n"


def _pairs(values) -> str:
    return "".join(f"{complex(v).real:15.6E}{complex(v).imag:15.6E}\n" for v in values)


def test_lcmodel_raw_mrsi_grid_from_the_control_file(tmp_path):
    """NUNFIL of the control file splits the FIDs, columns fastest on NDCOLS x NDROWS."""
    values = [voxel + 1j * point for voxel in range(4) for point in range(4)]
    (tmp_path / "csi.RAW").write_text(NMID + _pairs(values))
    control = (" $LCMODL\n hzpppm=123.2\n deltat=5e-4\n nunfil=4\n ndcols=2\n ndrows=2\n"
               " filraw='csi.RAW'\n $END\n")
    (tmp_path / "csi.CONTROL").write_text(control)
    [d] = miox.load(tmp_path / "csi.RAW")
    assert d.shape == (2, 2, 1, 4) and d.data[1, 0, 0, 0] == 1 and d.data[0, 1, 0, 3] == 2 + 3j
    (tmp_path / "csi.CONTROL").write_text(control.replace("ndcols=2", "ndcols=3"))
    [d] = miox.load(tmp_path / "csi.RAW")
    assert d.shape == (1, 1, 1, 4, 4) and d.data[0, 0, 0, 0, 3] == 3
    assert any("does not hold them" in n for n in d.provenance.notes)


def test_lcmodel_raw_number_of_points_written_as_float(tmp_path):
    seqpar = " $SEQPAR\n HZPPPM=123.2\n NumberOfPoints=4.\n $END\n"
    (tmp_path / "two.RAW").write_text(seqpar + NMID + _pairs(range(8)))
    [d] = miox.load(tmp_path / "two.RAW")
    assert d.shape == (1, 1, 1, 4, 2) and d.data[0, 0, 0, 0, 1] == 4


def test_lcmodel_raw_dwell_time_only_in_the_control_file(tmp_path):
    (tmp_path / "met.RAW").write_text(" $SEQPAR\n HZPPPM=123.2\n $END\n" + NMID + _pairs(range(4)))
    (tmp_path / "met.CONTROL").write_text(" $LCMODL\n FILRAW='met.RAW'\n DELTAT=8.33E-04\n $END\n")
    [d] = miox.load(tmp_path / "met.RAW")
    assert d.dwelltime == pytest.approx(8.33e-4) and d.spectrometer_frequency == 123.2


def test_lcmodel_raw_text_with_eszett_before_the_namelists(tmp_path):
    """Upper case of ß is SS: the end of the namelists is found in the text as written."""
    text = " Klinik Gießen, Straße 5, Fußweg, Maßstab, groß\n" + NMID + _pairs([1 + 2j, 3 + 4j])
    (tmp_path / "x.RAW").write_text(text, encoding="utf-8")
    [d] = miox.load(tmp_path / "x.RAW")
    assert d.data.ravel().tolist() == [1 + 2j, 3 + 4j]


def test_lcmodel_raw_side_file_of_the_same_stem_first(tmp_path):
    """a-2.CONTROL names a-2.RAW only: it is not a.RAW's control file, though it sorts first."""
    (tmp_path / "a.RAW").write_text(NMID + _pairs(range(4)))
    (tmp_path / "a-2.CONTROL").write_text(
        " $LCMODL\n hzpppm=297.2\n deltat=2.5e-4\n filraw='a-2.RAW'\n $END\n")
    [d] = miox.load(tmp_path / "a.RAW")
    assert "SpectrometerFrequency" not in d.meta
    (tmp_path / "a.CONTROL").write_text(
        " $LCMODL\n hzpppm=123.2\n deltat=5e-4\n filraw='a.RAW'\n $END\n")
    [d] = miox.load(tmp_path / "a.RAW")
    assert d.spectrometer_frequency == 123.2 and d.meta.vendor["side_file"] == "a.CONTROL"


def test_lcmodel_control_with_ampersand_and_slash(tmp_path):
    (tmp_path / "b.RAW").write_text(NMID + _pairs(range(4)))
    (tmp_path / "b.control").write_text(" &LCMODL\n hzpppm=123.2\n deltat=5e-4\n &END\n")
    [d] = miox.load(tmp_path / "b.RAW")
    assert d.spectrometer_frequency == 123.2 and d.dwelltime == 5e-4
    (tmp_path / "b.control").write_text(" &LCMODL\n hzpppm=123.2\n deltat=5e-4, nunfil=4 /\n")
    [protocol] = miox.load(tmp_path / "b.control")
    assert protocol.meta["DwellTime"] == 5e-4 and protocol.meta["NumberOfPoints"] == 4
    [d] = miox.load(tmp_path / "b.RAW")
    assert d.spectrometer_frequency == 123.2


def test_lcmodel_makebasis_nmall(tmp_path):
    for name in ("Ala", "NAA"):
        (tmp_path / f"{name}.RAW").write_text(NMID + _pairs(range(8)))
    (tmp_path / "makebasis.in").write_text(
        " $seqpar\n echot=30.\n $end\n $nmall\n hzpppm=127.8\n deltat=.0005\n nunfil=8\n $end\n"
        " $nmeach\n filraw='Ala.RAW'\n metabo='Ala'\n $end\n"
        " $nmeach\n filraw='NAA.RAW'\n metabo='NAA'\n $end\n"
    )
    [protocol] = miox.load(tmp_path / "makebasis.in")
    assert protocol.meta["SpectrometerFrequency"] == [127.8]
    assert protocol.meta["DwellTime"] == 5e-4 and protocol.meta["NumberOfPoints"] == 8
    [d] = miox.load(tmp_path / "Ala.RAW")
    assert d.spectrometer_frequency == 127.8 and d.dwelltime == 5e-4


#**************************************************************************************************#
#                                         LCModel .BASIS                                           #
#**************************************************************************************************#
def _basis(
    points: list, ndatab: int = 4, seqpar: str = " HZPPPM = 123.2,\n", tail: str = ""
) -> str:
    """One metabolite, NAA, whose spectrum is ``points``, in FMTBAS (6E13.5) fields."""
    values = [v for z in points for v in (z.real, z.imag)]
    lines = "".join("".join(f"{v:13.5E}" for v in values[i : i + 6]) + "\n"
                    for i in range(0, len(values), 6))
    return (f" $SEQPAR\n{seqpar} ECHOT = 30.0\n $END\n"
            f" $BASIS1\n IDBASI = 'test',\n FMTBAS = '(6E13.5)',\n BADELT = 5.0E-04,\n"
            f" NDATAB = {ndatab}\n $END\n"
            " $NMUSED\n FILERAW = 'NAA'\n $END\n"
            " $BASIS\n ID = 'NAA',\n METABO = 'NAA',\n CONC = 1.0,\n ISHIFT = 0\n $END\n"
            + lines + tail)


def test_lcmodel_basis_checks_ndatab(tmp_path):
    (tmp_path / "cut.basis").write_text(_basis([1, 2, 3]))
    with pytest.raises(ReaderError, match="NAA has 3 points, NDATAB states 4"):
        miox.load(tmp_path / "cut.basis")


def test_lcmodel_basis_last_nmused_and_no_hzpppm(tmp_path):
    (tmp_path / "t.basis").write_text(_basis([1, 2, 3, 4], seqpar="", tail=" $NMUSED\n $END\n"))
    [b] = miox.load(tmp_path / "t.basis")
    assert b.metabolites == ["NAA"] and "SpectrometerFrequency" not in b.meta
    assert np.allclose(b.fid("NAA"), np.fft.ifft([1, 2, 3, 4], norm="ortho"))


def test_lcmodel_odd_number_of_values(tmp_path):
    (tmp_path / "odd.RAW").write_text(NMID + _pairs(range(4))[:-16] + "\n")
    with pytest.raises(ReaderError, match="odd number of values"):
        miox.load(tmp_path / "odd.RAW")
    (tmp_path / "odd.basis").write_text(_basis([1, 2, 3, 4]).rstrip()[:-13] + "\n")
    with pytest.raises(ReaderError, match="odd number of values"):
        miox.load(tmp_path / "odd.basis")


#**************************************************************************************************#
#                                     LCModel and TARQUIN output                                   #
#**************************************************************************************************#
def test_lcmodel_csv_names_cut_to_the_same_text(tmp_path):
    f = tmp_path / "dup.csv"
    f.write_text("Row, Col, MM14+Lip13a+L, MM14+Lip13a+L %SD, MM14+Lip13a+L/Cr+PCr, MM14+Lip13a+L,"
                 " MM14+Lip13a+L %SD, MM14+Lip13a+L/Cr+PCr\n"
                 "  1,   1,    0.357,   17,    1.426,    0.111,   55,    0.444\n")
    [r] = miox.load(f)
    assert r.metabolites == ["MM14+Lip13a+L (1)", "MM14+Lip13a+L (2)"]
    assert r.row("MM14+Lip13a+L (2)") == {"metabolite": "MM14+Lip13a+L (2)",
                                          "concentration": 0.111, "sd_percent": 55.0,
                                          "/Cr+PCr": 0.444}
    assert any("cut to the same text" in n for n in r.provenance.notes)


def test_lcmodel_csv_cells_that_are_no_number(tmp_path):
    f = tmp_path / "cells.csv"
    f.write_text("Row, Col, NAA, NAA %SD, NAA/Cr+PCr, Cr, Cr %SD, Cr/Cr+PCr\n"
                 "  1,   1, ********,  999,    0.798,  0.5,     \n")
    [r] = miox.load(f)
    assert r.row("NAA") == {"metabolite": "NAA", "concentration": None, "sd_percent": 999.0,
                            "/Cr+PCr": 0.798}
    assert r.row("Cr") == {"metabolite": "Cr", "concentration": 0.5, "sd_percent": None,
                           "/Cr+PCr": None}
    assert any("NAA (********)" in n for n in r.provenance.notes)


def test_lcmodel_coord_curve_with_an_unreadable_value(tmp_path):
    f = tmp_path / "fit.COORD"
    f.write_text(
        " LCModel (Version 6.3-1B)\n 2 lines in following concentration table = NCONC+1\n"
        "    Conc.  %SD /Cr+PCr  Metabolite\n    0.500   4%   1.000 Cr\n"
        "    4 points on ppm-axis = NY\n  4.0 3.0\n  2.0 1.0\n NY phased data points follow\n"
        "  1.0 2.0 ******** 4.0\n NY points of the fit to the data follow\n  1.5 2.5 3.5 4.5\n"
        " NY background values follow\n  0.5 0.5 0.5 0.5\n"
    )
    [r] = miox.load(f)
    assert r.curves["fit"].tolist() == [1.5, 2.5, 3.5, 4.5]
    assert "data curve holds 3 of 4 values" in r.provenance.notes


def test_tarquin_csv_amplitude_that_is_no_number(tmp_path):
    f = tmp_path / "res.csv"
    f.write_text("Signal amplitudes\nRow,Col,Slice,NAA,Cr\n1,1,1,2.0,-nan(ind)\n"
                 "CRLBs (standard deviation)\nRow,Col,Slice,NAA,Cr\n1,1,1,0.1,-nan(ind)\n")
    [r] = miox.load(f)
    assert r.row("Cr") == {"metabolite": "Cr", "concentration": None, "sd": None,
                           "sd_percent": None}
    assert r.row("NAA")["sd_percent"] == pytest.approx(5.0)


#**************************************************************************************************#
#                                              Vespa                                               #
#**************************************************************************************************#
def _viff(data: np.ndarray, nucleus: str = "<nucleus>1H</nucleus>") -> str:
    pairs = np.column_stack([data.ravel().real, data.ravel().imag]).astype(">f4").tobytes()
    shape = ",".join(map(str, data.shape))
    return ('<vespa_export version="1.0.0"><dataset id="a"><blocks><block_raw id="b">'
            "<data_type>complex64</data_type><sweep_width>4000.0</sweep_width>"
            f"<frequency>123.2</frequency>{nucleus}<seqte>30.0</seqte>"
            f'<data data_type="complex64" encoding="xdr zlib base64" shape="{shape}">'
            f"{base64.b64encode(zlib.compress(pairs)).decode()}</data></block_raw></blocks>"
            "</dataset></vespa_export>")


def test_vespa_viff_voxels_in_place(tmp_path):
    """Vespa stores (z, y, x, points): voxel (x, y, z) holds 100 x + 10 y + z here."""
    z, y, x = np.meshgrid(range(2), range(3), range(4), indexing="ij")
    data = np.repeat((100 * x + 10 * y + z)[..., None], 8, axis=-1).astype(complex)
    (tmp_path / "csi.xml").write_text(_viff(data))
    [d] = miox.load(tmp_path / "csi.xml")
    assert d.shape == (4, 3, 2, 8)
    assert d.data[3, 2, 1, 0] == 321 and d.data[1, 0, 0, 0] == 100 and d.data[0, 0, 1, 0] == 1


def test_vespa_viff_without_nucleus(tmp_path):
    (tmp_path / "svs.xml").write_text(_viff(_fid().reshape(1, 1, 1, -1), nucleus=""))
    [d] = miox.load(tmp_path / "svs.xml")
    assert "ResonantNucleus" not in d.meta and d.spectrometer_frequency == 123.2


#**************************************************************************************************#
#                                   Basis sets without optional values                             #
#**************************************************************************************************#
def test_fsl_mrs_basis_states_its_nucleus(tmp_path):
    stored = np.conj(_fid())
    basis = {"basis_re": stored.real.tolist(), "basis_im": stored.imag.tolist(),
             "basis_dwell": 2.5e-4, "basis_centre": 49.9, "basis_name": "PCr"}
    (tmp_path / "PCr.json").write_text(json.dumps({"basis": basis, "seq": {"Nucleus": "31P"}}))
    [b] = miox.load(tmp_path / "PCr.json")
    assert b.meta["ResonantNucleus"] == ["31P"]
    assert b.meta.fields["ResonantNucleus"] == "seq/Nucleus"
    basis["basis_nucleus"] = "13C"
    (tmp_path / "PCr.json").write_text(json.dumps({"basis": basis, "seq": {"Nucleus": "31P"}}))
    [b] = miox.load(tmp_path / "PCr.json")
    assert b.meta["ResonantNucleus"] == ["13C"]


def test_osprey_basis_names_and_columns(tmp_path):
    basis = {"name": _cell("NAA", "Cr"), "fids": np.stack([_fid(f) for f in (1, 2, 3, 4)], 1),
             "Bo": 2.89, "dwelltime": 2.5e-4}
    scipy.io.savemat(tmp_path / "four.mat", {"BASIS": basis})
    with pytest.raises(ReaderError, match="2 names for 4 FID columns"):
        miox.load(tmp_path / "four.mat")
    basis = {"name": _cell("NAA", "Cr"), "fids": np.stack([_fid(1), _fid(2)], 1),
             "dwelltime": 2.5e-4}
    scipy.io.savemat(tmp_path / "nobo.mat", {"BASIS": basis})
    [b] = miox.load(tmp_path / "nobo.mat")
    assert b.metabolites == ["NAA", "Cr"] and "SpectrometerFrequency" not in b.meta


def test_profit_basis_fids_as_one_matrix(tmp_path):
    basis = {"fid": np.conj(np.stack([_fid(f) for f in (100, 200, 300)], 1)),
             "met": _cell("NAA", "Cr", "Cho"), "dt": 2.5e-4, "f0": 123.2e6, "pts": 64}
    scipy.io.savemat(tmp_path / "profit.mat", {"basis": basis})
    [b] = miox.load(tmp_path / "profit.mat")
    assert b.shape == (1, 1, 1, 64, 3) and np.allclose(b.fid("Cr"), _fid(200))


def test_marss_basis_without_frequency(tmp_path):
    scipy.io.savemat(tmp_path / "Cr.mat", {"exptDat": {"fid": np.conj(_fid())[:, None],
                                                       "sw_h": 4000.0, "nspecC": 64}})
    [b] = miox.load(tmp_path / "Cr.mat")
    assert b.metabolites == ["Cr"] and "SpectrometerFrequency" not in b.meta


def test_mrs_sim_basis_without_te_reference_and_field(tmp_path):
    header = {"carrier_frequency": 123.2, "dwelltime": 2.5e-4}
    metabolites = {"NAA": {"fid": np.stack([_fid().real, _fid().imag])}}
    scipy.io.savemat(tmp_path / "sim.mat", {"header": header, "metabolites": metabolites,
                                            "artifacts": {"none": 0}})
    [b] = miox.load(tmp_path / "sim.mat")
    assert b.metabolites == ["NAA"] and b.spectrometer_frequency == 123.2
    assert not {"ResonantNucleus", "EchoTime", "ReferencePPM"} & set(b.meta)
    scipy.io.savemat(tmp_path / "sim.mat", {"header": header | {"B0": 2.9},
                                            "metabolites": metabolites, "artifacts": {"none": 0}})
    [b] = miox.load(tmp_path / "sim.mat")
    assert b.meta["ResonantNucleus"] == ["1H"]
    assert b.meta["FieldStrength"] == 2.9 and b.meta.fields["FieldStrength"] == "header/B0"


@pytest.mark.data
def test_spant_data_without_nucleus():
    if not SPANT.is_file():
        pytest.skip("spant samples absent")
    item = RSerial(SPANT.read_bytes()).read()
    names = item.names
    item.value = [v for n, v in zip(names, item.value, strict=True) if n != "nuc"]
    item.attributes["names"] = RObject("character", [n for n in names if n != "nuc"])
    sniff = Sniff(SPANT, Format.SPANT_RDS, Kind.SPECTROSCOPY)
    [d] = SpantRdsReader()._object(sniff, item, "sim", {})
    assert "ResonantNucleus" not in d.meta and "SpectrometerFrequency" in d.meta


#**************************************************************************************************#
#                                Osprey containers, SpinWizard, KomaMRI                            #
#**************************************************************************************************#
def test_osprey_container_with_a_missing_reference(tmp_path):
    def struct(frequency: float) -> dict:
        return {"fids": _fid(frequency), "specs": _fid(frequency), "sz": np.array([64, 1]),
                "spectralwidth": 4000.0, "dwelltime": 2.5e-4, "txfrq": 123.2e6, "te": 30.0,
                "tr": 2000.0, "dims": {"t": 1, "coils": 0, "averages": 0, "subSpecs": 0,
                                       "extras": 0}}
    container = {"raw": _cell(struct(100), struct(200)),
                 "raw_ref": _cell(struct(0), np.zeros((0, 0))), "flags": {"didLoad": 1}}
    scipy.io.savemat(tmp_path / "cont.mat", {"MRSCont": container})
    datasets = miox.load(tmp_path / "cont.mat")
    assert [d.name for d in datasets] == ["raw_1", "raw_2", "raw_ref_1"]
    assert "MRSCont/raw_ref: no FID-A struct for dataset 2" in datasets[2].provenance.notes


def test_spinwizard_blank_first_line_and_appledouble(tmp_path):
    (tmp_path / "BasisSetParameters.txt").write_text("\n  123.20000\n  4.00000\n")
    for name, frequency in (("NAA", 100), ("Cr", -50)):
        stored = np.conj(_fid(frequency))
        (tmp_path / name).write_text("".join(f"{z.real}\t\t{z.imag}\n" for z in stored))
    (tmp_path / "._NAA").write_bytes(b"\x00\x05\x16\x07\x00\x02\x00\x00Mac OS X        ")
    [b] = miox.load(tmp_path)
    assert b.metabolites == ["Cr", "NAA"]
    assert b.spectrometer_frequency == pytest.approx(123.2) and b.dwelltime == pytest.approx(2.5e-4)


def test_koma_motion_stored_as_datasets(tmp_path):
    path = tmp_path / "arbitrary.phantom"
    with h5py.File(path, "w") as fh:
        fh.attrs.update({"Name": "ring", "Ns": 4, "Dims": 2, "Version": "0.8.3"})
        for c in "xyz":
            fh[f"position/{c}"] = np.arange(4.0)
        for k in ("ρ", "T1", "T2"):
            fh[f"contrast/{k}"] = np.ones(4)
        fh.create_group("motion").attrs["model"] = "ArbitraryMotion"
        for k in ("dx", "dy", "dz"):
            fh[f"motion/{k}"] = np.zeros((4, 3))
    with pytest.raises(ReaderError, match="motion ArbitraryMotion stored as datasets"):
        miox.load(path)
