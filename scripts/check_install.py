####################################################################################################
#                                         check_install.py                                         #
####################################################################################################
#                                                                                                  #
# Authors: J. P. Merkofer (j.p.merkofer@tue.nl)                                                    #
#                                                                                                  #
# Created: 01/12/26                                                                                #
#                                                                                                  #
# Purpose: Checks an installed MIOX without the development extras: the package is not the one of  #
#          this checkout, the console script runs, every module and every dependency imported only #
#          when needed imports, then one file per vendor and format from the public test data is   #
#          read and its Quick Look page drawn (and its preview figure, for spectroscopy). A        #
#          dependency that is missing, not declared or of a release the readers do not work with   #
#          fails here. Needs nothing but the package.                                              #
#                                                                                                  #
####################################################################################################


#*************#
#   imports   #
#*************#
from __future__ import annotations

import argparse
import importlib
import pkgutil
import shutil
import subprocess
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
# One sample per vendor reader and per dependency a reader leans on, all of the subset             #
# scripts/fetch_test_data.py fetches by default. A sample passes when it loads as the expected     #
# class with finite values and the `miox preview` forms end with status 0: the page as .html, and  #
# for spectroscopy also the figure as .png. A sample that is not there fails.                      #
#                                                                                                  #
#**************************************************************************************************#
class InstallCheck:
    REPOSITORY = Path(__file__).resolve().parents[1]
    DATA = REPOSITORY / "tests" / "data"
    MODULES = ("miox.quicklook_pages", "miox.viewer", "miox.preview")
    DEPENDENCIES = ("zarr", "matio", "contourpy")  # imported only inside the functions using them
    SPEC2NII = "spec2nii_test_data"
    SAMPLES = (  # label, path under tests/data, class of at least one dataset
        ("Siemens twix", f"{SPEC2NII}/Siemens/VBData/Twix/meas_MID153_svs_se_Tra_sat_FID108743.dat",
         miox.MRSData),
        ("Siemens RDA", f"{SPEC2NII}/Siemens/VEData/rda/svs_se_iso_tra_sat.rda", miox.MRSData),
        ("Siemens DICOM", f"{SPEC2NII}/Siemens/VEData/DICOM/svs_se_iso_tra_sat_13_1", miox.MRSData),
        ("Siemens XA DICOM",
         f"{SPEC2NII}/Siemens/XAData/XA30/meas_MID00479_FID106847_svs_se_135sws.dcm", miox.MRSData),
        ("Philips SPAR/SDAT", f"{SPEC2NII}/philips/P1/SV_PRESS_sh_6_2_raw_act.SDAT", miox.MRSData),
        ("Philips DICOM", f"{SPEC2NII}/philips/DICOM/SV_phantom_center/IM-0018-0002-0001.dcm",
         miox.MRSData),
        ("GE P-file", f"{SPEC2NII}/ge/pFiles/svMRS/P03072.7", miox.MRSData),
        ("Bruker fid", f"{SPEC2NII}/bruker/PV-6.0.1/10/fid", miox.MRSData),
        ("Bruker 2dseq", f"{SPEC2NII}/bruker/PV-6.0.1/10/pdata/2/2dseq", miox.MRSData),
        ("Bruker ParaVision 360 fid", f"{SPEC2NII}/bruker/PV-360.1.1/15/fid", miox.MRSData),
        ("Bruker ParaVision 360 rawdata", f"{SPEC2NII}/bruker/PV-360.3.5/19/rawdata.job0",
         miox.MRSData),
        ("UIH DICOM", f"{SPEC2NII}/UIH/mrs_data/dicom/svs_press_te144_SVS_801", miox.MRSData),
        ("Varian", f"{SPEC2NII}/varian/13C_spuls_01.fid", miox.MRSData),
        ("jMRUI text", f"{SPEC2NII}/jmrui/metab_jmrui.txt", miox.MRSData),
        ("jMRUI binary", f"{SPEC2NII}/jmrui/press2.mrui", miox.MRSData),
        ("LCModel .RAW", f"{SPEC2NII}/other/metab.RAW", miox.MRSData),
        ("NIfTI-MRS", f"{SPEC2NII}/other/metab.nii", miox.MRSData),
        ("Osprey basis .mat (mat-io)",
         "osprey/fit/basissets/3T/philips/hercules-press/basis_philips_hercules-press.mat",
         miox.BasisSet),
        ("JPEG 2000 DICOM image (python-gdcm)", "dcm_qa_ts/In/9.dcm", miox.MRImage),
        ("ISMRMRD HDF5 raw (h5py)", "ismrmrd/simple_spiral.h5", miox.RawData),
        ("Bruker TopSpin (nmrglue)", "nmrglue/bruker_1d", miox.MRSData),
    )

    def __init__(self, data: Path):
        self.data = data

    def run(self) -> int:
        location = Path(miox.__file__).resolve().parent
        print(f"miox {miox.__version__} from {location}")
        failures = 0
        if location.is_relative_to(self.REPOSITORY):
            print(f"FAILED  miox imported from the checkout {self.REPOSITORY}, not the install")
            failures += 1
        failures += self.console_script() + self.imports()
        with tempfile.TemporaryDirectory() as folder:
            for label, name, kind in self.SAMPLES:
                problem = self.sample(self.data / name, kind, Path(folder))
                print(f"{'FAILED' if problem else 'ok':6}  {label}: {problem or name}")
                failures += bool(problem)
        print(f"{len(self.SAMPLES)} samples; {failures} failures in all")
        return 1 if failures else 0

    @staticmethod
    def console_script() -> int:
        """`miox --version` of the environment this interpreter belongs to."""
        script = shutil.which("miox", path=str(Path(sys.executable).parent))
        if script is None:
            print(f"FAILED  no miox console script beside {sys.executable}")
            return 1
        result = subprocess.run([script, "--version"], capture_output=True, text=True)
        expected = f"miox {miox.__version__}"
        if result.returncode != 0 or result.stdout.strip() != expected:
            print(f"FAILED  {script} --version: status {result.returncode}, "
                  f"{(result.stdout + result.stderr).strip()!r} instead of {expected!r}")
            return 1
        print(f"ok      {script} --version: {expected}")
        return 0

    @staticmethod
    def imports() -> int:
        """Every reader module, the modules a read alone does not load, and the dependencies
        imported only where they are used."""
        names = [f"miox.readers.{m.name}" for m in pkgutil.iter_modules(miox.readers.__path__)]
        names += [*InstallCheck.MODULES, *InstallCheck.DEPENDENCIES]
        failures = 0
        for name in names:
            try:
                importlib.import_module(name)
            except Exception as e:  # noqa: BLE001  whatever an import raises is the finding
                print(f"FAILED  import {name}: {type(e).__name__}: {e}")
                failures += 1
        print(f"{len(names)} modules imported, {failures} failures")
        return failures

    @staticmethod
    def sample(path: Path, kind: type, folder: Path) -> str:
        """What is wrong with the sample, or nothing."""
        if not path.exists():
            return f"{path} is not there (scripts/fetch_test_data.py fetches it)"
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                datasets = miox.load(path)
                if not any(isinstance(d, kind) for d in datasets):
                    return f"no {kind.__name__} among {[type(d).__name__ for d in datasets]}"
                for d in datasets:
                    if isinstance(d, kind) and not (abs(d.data) < float("inf")).all():
                        return f"{d.name}: values that are not finite"
                for suffix in ("html", "png") if issubclass(kind, miox.MRSData) else ("html",):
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
                        help="the public test data folder (default: tests/data)")
    sys.exit(InstallCheck(parser.parse_args().data).run())
