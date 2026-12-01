####################################################################################################
#                                         check_install.py                                         #
####################################################################################################
#                                                                                                  #
# Authors: J. P. Merkofer (j.p.merkofer@tue.nl)                                                    #
#                                                                                                  #
# Created: 01/12/26                                                                                #
#                                                                                                  #
# Purpose: Checks an installed MIOX without the development extras: imports every module, then     #
#          reads one spectroscopy file per vendor and format from the public test data and draws   #
#          its Quick Look page and its preview figure. A dependency that is missing, not declared  #
#          or of a release the readers do not work with fails here. Needs nothing but the package. #
#                                                                                                  #
####################################################################################################


#*************#
#   imports   #
#*************#
from __future__ import annotations

import argparse
import importlib
import pkgutil
import sys
import tempfile
import warnings
from pathlib import Path

# own
import miox
import miox.cli
import miox.readers


#**************************************************************************************************#
#                                           InstallCheck                                           #
#**************************************************************************************************#
#                                                                                                  #
# One sample per vendor reader, all of the subset scripts/fetch_test_data.py fetches by default.   #
# A sample passes when it loads as spectroscopy with finite values and both `miox preview` forms   #
# (the page as .html, the figure as .png) end with status 0. A sample that is not there fails.     #
#                                                                                                  #
#**************************************************************************************************#
class InstallCheck:
    DATA = Path(__file__).resolve().parents[1] / "tests" / "data" / "spec2nii_test_data"
    MODULES = ("miox.quicklook_pages", "miox.viewer", "miox.preview")
    SAMPLES = (
        ("Siemens twix", "Siemens/VBData/Twix/meas_MID153_svs_se_Tra_sat_FID108743.dat"),
        ("Siemens RDA", "Siemens/VEData/rda/svs_se_iso_tra_sat.rda"),
        ("Siemens DICOM", "Siemens/VEData/DICOM/svs_se_iso_tra_sat_13_1"),
        ("Siemens XA DICOM", "Siemens/XAData/XA30/meas_MID00479_FID106847_svs_se_135sws.dcm"),
        ("Philips SPAR/SDAT", "philips/P1/SV_PRESS_sh_6_2_raw_act.SDAT"),
        ("Philips DICOM", "philips/DICOM/SV_phantom_center/IM-0018-0002-0001.dcm"),
        ("GE P-file", "ge/pFiles/svMRS/P03072.7"),
        ("Bruker fid", "bruker/PV-6.0.1/10/fid"),
        ("Bruker 2dseq", "bruker/PV-6.0.1/10/pdata/2/2dseq"),
        ("Bruker ParaVision 360 fid", "bruker/PV-360.1.1/15/fid"),
        ("Bruker ParaVision 360 rawdata", "bruker/PV-360.3.5/19/rawdata.job0"),
        ("UIH DICOM", "UIH/mrs_data/dicom/svs_press_te144_SVS_801"),
        ("Varian", "varian/13C_spuls_01.fid"),
        ("jMRUI text", "jmrui/metab_jmrui.txt"),
        ("jMRUI binary", "jmrui/press2.mrui"),
        ("LCModel .RAW", "other/metab.RAW"),
        ("NIfTI-MRS", "other/metab.nii"),
    )

    def __init__(self, data: Path):
        self.data = data

    def run(self) -> int:
        print(f"miox {miox.__version__} from {Path(miox.__file__).parent}")
        failures = self.imports()
        with tempfile.TemporaryDirectory() as folder:
            for label, name in self.SAMPLES:
                problem = self.sample(self.data / name, Path(folder))
                print(f"{'FAILED' if problem else 'ok':6}  {label}: {problem or name}")
                failures += bool(problem)
        print(f"{len(self.SAMPLES)} samples, {failures} failures")
        return 1 if failures else 0

    @staticmethod
    def imports() -> int:
        """Every reader module and the modules a read alone does not load."""
        names = [f"miox.readers.{m.name}" for m in pkgutil.iter_modules(miox.readers.__path__)]
        failures = 0
        for name in (*names, *InstallCheck.MODULES):
            try:
                importlib.import_module(name)
            except Exception as e:  # noqa: BLE001  whatever an import raises is the finding
                print(f"FAILED  import {name}: {type(e).__name__}: {e}")
                failures += 1
        print(f"{len(names) + len(InstallCheck.MODULES)} modules imported, {failures} failures")
        return failures

    @staticmethod
    def sample(path: Path, folder: Path) -> str:
        """What is wrong with the sample, or nothing."""
        if not path.exists():
            return f"{path} is not there (scripts/fetch_test_data.py fetches it)"
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                datasets = miox.load(path)
                if not any(isinstance(d, miox.MRSData) for d in datasets):
                    return f"no spectroscopy among {[type(d).__name__ for d in datasets]}"
                for d in datasets:
                    if isinstance(d, miox.MRSData) and not (abs(d.data) < float("inf")).all():
                        return f"{d.name}: values that are not finite"
                for suffix in ("html", "png"):
                    out = folder / f"preview.{suffix}"
                    out.unlink(missing_ok=True)
                    status = miox.cli.main(["preview", str(path), "--to", str(out)])
                    if status != 0 or not out.exists() or out.stat().st_size == 0:
                        return f"miox preview --to .{suffix} ended with status {status}"
        except Exception as e:  # noqa: BLE001  whatever a read raises is the finding
            return f"{type(e).__name__}: {e}"
        return ""


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Check an installed MIOX on one file per vendor.")
    parser.add_argument("data", nargs="?", type=Path, default=InstallCheck.DATA,
                        help="the spec2nii_test_data folder (default: under tests/data)")
    sys.exit(InstallCheck(parser.parse_args().data).run())
