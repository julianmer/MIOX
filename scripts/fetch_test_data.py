####################################################################################################
#                                        fetch_test_data.py                                        #
####################################################################################################
#                                                                                                  #
# Authors: J. P. Merkofer (j.p.merkofer@tue.nl)                                                    #
#                                                                                                  #
# Created: 01/10/26                                                                                #
#                                                                                                  #
# Purpose: Fetches the public test data into tests/data (gitignored): the spec2nii test set (git   #
#          LFS, a small per-format subset by default, --all for everything, retried on the         #
#          server's rate limit), the NIfTI-MRS examples and the OSI2ONE k-space data from Zenodo,  #
#          the test folders of further public repositories, single files by URL (ITK's GE images   #
#          through an IPFS gateway, ISMRMRD and Gadgetron k-space samples, one M4Raw file, the GE  #
#          P-files and ScanArchives of ge_to_ismrmrd, a Philips raw/lab/sin export, TOPPE files),  #
#          NEMA's spectroscopy DICOM examples, MRD (version 2) streams made from fetched files by  #
#          the MRD project's own tools, and single members of large Zenodo archives (Varian        #
#          imaging scans) read through HTTP range requests, and zip archives (nmrglue's NMR test   #
#          data, Spinsolve sets); NMR samples of BMRB entries, NMRPipe, SIMPSON and RS2D files;    #
#          RNMRTK files written by nmrglue's converter from its Bruker samples; MaRGE files,       #
#          member by member, from the zip of a TU Graz repository record, each checked against the #
#          record's listing of sizes and CRC-32s; with --all, CheShImP's ParaVision folders from   #
#          its Dataverse dataset. Repositories, files, archives, Zenodo records, Dataverse         #
#          datasets and zip containers write a marker (.fetched in their folder) as their last     #
#          step; --check reports what each source holds without fetching anything.                 #
#                                                                                                  #
####################################################################################################


#*************#
#   imports   #
#*************#
from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import shutil
import socket
import subprocess
import sys
import time
import urllib.parse
import urllib.request
import zipfile
import zlib
from collections.abc import Callable, Iterator
from pathlib import Path


#**************************************************************************************************#
#                                            fid_folder                                            #
#**************************************************************************************************#
#                                                                                                  #
# The files of a VnmrJ .fid folder inside an archive, by their target paths.                       #
#                                                                                                  #
#**************************************************************************************************#
def fid_folder(target: str, member: str) -> dict[str, str]:
    return {f"{target}/{name}": f"{member}/{name}" for name in ("fid", "procpar", "text", "log")}


#**************************************************************************************************#
#                                           DataFetcher                                            #
#**************************************************************************************************#
#                                                                                                  #
# Downloads the public test data. Every source resumes, and downloads go to .part names renamed    #
# once complete; repositories, files, archives and Zenodo records write their marker (MARKER: what #
# was fetched) as their last step. A source that fails is set aside whole (its folder renamed      #
# .part), so that no test sees part of it, and resumed from there by the next run. A folder        #
# without a marker that was made before markers existed counts as fetched when it passes the       #
# checks possible offline.                                                                         #
#                                                                                                  #
#**************************************************************************************************#
class DataFetcher:
    MARKER = ".fetched"  # in a source's folder: what was fetched, written as the last step
    PENDING = ".fetching"  # the same while a fetch is under way; renamed to MARKER at its end
    COMPLETE = "complete"
    VERIFIED = "complete, no marker yet (checked offline; marked by the next run)"
    MD5_LIMIT = 2_000_000_000  # bytes; larger Zenodo files from before markers: size only
    SPEC2NII_URL = "https://git.fmrib.ox.ac.uk/wclarke/spec2nii_test_data.git"
    ZENODO_SMALL_LIMIT = 5_000_000  # bytes; larger files of a Zenodo record only with --all
    TIMEOUT = 120  # seconds without data before a download is retried
    TCIA_TIMEOUT = 600  # seconds; TCIA builds a series' archive before it answers
    ZENODO = {  # folder: (record, files always fetched; None for every file up to the limit)
        "nifti_mrs_examples": ("5085449", None),
        "osi2one": ("21807140", ("OSIIONE_Reference_System_Data_v1.zip",)),
        "osi2one_lumc": ("19661402", ()),
        "dsistudio_templates": ("6324701", ("CMU60.2mm.fib.gz",)),  # DSI Studio FIB, CC BY 4.0
    }
    ZENODO_ALL = {  # with --all: further files of large records (CC BY 4.0)
        "osi2one_lumc": ("partial_fourier.zip",),
    }
    DATAVERSE_ALL = {  # with --all; folder: (server, dataset DOI, folders and files)
        "cheshimp": (  # CheShImP (CC0): ParaVision 360 CSI of an egg, EPSI and STEAM of chips;
            "https://dataverse.csuc.cat", "doi:10.34810/data2815",  # its two zips left out
            ("Egg/", "EPSI/", "ReadMe.txt"),
        ),
    }

    # LFS include patterns for the subset: one small example per format and vendor
    COMMITS = {  # folder: the commit of its repository the records were made from
        "abcd_protocols": "42bf07898f5dff0937bf10c471b420afedeaaa04",
        "basis_toolbox": "53925137e29fbefd6582171595af59665edd3f9f",
        "bids_examples": "5e00d47b6f1db106dda1b776d5243eb41b4cb95b",
        "bidsphysio": "96433fec332f0e3146d2878c18676c0293ce4536",
        "bioread": "4a48bd9030ebd41f662e3717c372f78f48a268f1",
        "brkraw_dataset": "5ceb5bbb60763b78eaf55905e9def516ec87ef6d",
        "bruker2nifti": "b799a84a0747012772387d5c780109fe2e704c52",
        "bruker_data_test": "89a722d085f87e4bc56f7bee9f74b007181d4bdc",
        "bvbabel": "092c1de30b073c1426c0acb60b8afc2702da71bb",
        "dcm_qa": "df431d86c3e5069fb20784afb739db4da985e791",
        "dcm_qa_12bit": "953703a78f01324bb8e5ea71edc4beb75bae8cef",
        "dcm_qa_agfa": "a8463172dd352280242535ee153f3b7ccf0c1664",
        "dcm_qa_asl": "c4d61965bab12a60c9dc2786e6256c71864ccc61",
        "dcm_qa_canon_enh": "93e37540507a23693b957e03867ad24ec7ec911a",
        "dcm_qa_dti": "25be46554f81c9c482980ed6eee5a7fe2c9624b9",
        "dcm_qa_enh": "58953e7b0150c6b866b2cc2fc2b40366625672dc",
        "dcm_qa_fmap": "ac63f1b2f0756ccf80b458f95b4f61296a92756c",
        "dcm_qa_frag": "8d102ee4545e248f40d0db81024297cefac1e9c9",
        "dcm_qa_ge": "e92133ae414e2b23e8c4d07a4030ab4dbb41518e",
        "dcm_qa_me": "411384cb890a5d47dd7ae0d16793de258cfe2030",
        "dcm_qa_mosaic": "2dbdc581a6c36a2501d41f2eaf6928dc9fb98601",
        "dcm_qa_nih": "6a11dc671ac6a0631585d59c840e7ff364494943",
        "dcm_qa_pdt2": "ae6013ba4d8613fb28050055344e53d3325447cf",
        "dcm_qa_philips": "74efdbc01eb62540fbb702787c3a7a2c0e22f9eb",
        "dcm_qa_philips_asl": "084475ef03682d094df0627bf3a5d3bd8fadf50b",
        "dcm_qa_philips_enh": "4ee75064f8fe2ae622ca0d2555f9e53b90e2f620",
        "dcm_qa_spec": "1c136faa514bc4a9790e87b58598709ba92256fa",
        "dcm_qa_stc": "a3c74322d4e8deee7faaaaddc9cadd06c3b7de0b",
        "dcm_qa_toshiba": "41f7b5143f376de81c3221275ef8576598063c56",
        "dcm_qa_ts": "5ea2cf0c48e04a943b9473ced7db701bc4ae57d8",
        "dcm_qa_uih": "f3bd991a98eaf49a6f928f276a41f666d658a64b",
        "dcm_qa_xa30": "54a9f42222e2ebef6f24e01f9c618fe85ff63b2b",
        "dicompare": "049c107224b128b4f6191133286a109d6a9e36fa",
        "fida": "bc9edd2f76ccaeeeeb6696ea7b5dc4a0ee1f73bd",
        "dmiwizard": "4d17867b879ea3ecfe0160dab24b1c753d26be81",
        "fsl_mrs_testdata": "7aa0305e543426ad903f5e9207443771d804f4ce",
        "hyperpolarized_toolbox": "729f0d74d3f8d707a5f992a83aada9e45f53dc75",
        "i2nii": "4cd5e97197f3aeaf76b456f2a18a7520ca13ce58",
        "jcamp_data_test": "3ca825a543181357d64b81b127b265362b0ce94b",
        "jeol_data_test": "a1e6e83a08351bbbc6c392788de6f62c67c315ba",
        "jnifti": "314201b5a5adc27b6b244bf8266e4af227044312",
        "komamri": "06f1669c0e4f7c7d039abad781bac042b3eb09e9",
        "laynii": "8d6096e6443d26d461d57261fa733ce2ffbdb383",
        "lcmodel": "c9d95ff9b1fd2e7e8b256088ba1f5cf4df5fb207",
        "lipsia": "1f583467aa3803e723f0a3f6e70f3fceecdd3143",
        "mri_protocol": "da41d4177fdd9041f09d58be0d9ac8031be9ce13",
        "mrs_fitting_challenge": "9cbb72a84b4f363d95fc2e13823c232da5221b80",
        "mrs_sim": "5c7745f53fa409c6e0e987f51e624a73d6c1d638",
        "mrscloud": "5718fec905ae4b9897a9afdd14be8f6266105bab",
        "mrsimulator": "b242cd3388c6a3c85ccc96a27e5b751e00f9c8a6",
        "mrtrix_test_data": "9e8df5a1174a8332494148aa347e6f6aeb590822",
        "nibabel": "29c97bb5cbeae6cc3a8b59171ea4e2eebbddb0cb",
        "nifti_zarr_py": "42305e2b4d67e201164a7d547de1c712d5045d1b",
        "niivue": "2a060d5f64a15094a5147f3eae42d3382333f206",
        "nitest_freesurfer": "0d307865704df71c3b2248139714806aad47139d",
        "nitransforms": "06537caee1e5908e7faada275187a0568982b549",
        "nmrglue_repo": "cd0c2c9d1cac4f1125a89dbe6ecdcd8ca194b59d",
        "nmrml": "99b854e7dc61ca85fcae16a068691dde160fa012",
        "osprey": "98b2e354f633211e5ff79ab6d263edde674a2e58",
        "osprey_mrsi": "e5a201f2a0069945b098b34034a84257acad0eda",
        "profit": "a817b9ea71b39babd2987f9d9fc3761295b2a4e0",
        "pyamares": "145f817d28cd387a25ef8abc6a9c6e236dd2696b",
        "pyvista_vtk_data": "6a55220dff84f3f9c0cd170945d2f9d695f871af",
        "quadsystems_data_test": "d8a3b8bb77b061cee3d471bb9d2bf079a1fb7be0",
        "scanphyslog2bids": "6015a990e6059a54b2b076c230dd3f74f65000f5",
        "simpyson": "f2317b1e62685f93640faac7158745f1d440b30c",
        "spant": "3ed80fdc8d79f65b4c3511e6244cd961527d409b",
        "spec2nii_test_data": "9607cdf7efbd648dc21205ff19128491ddcbd835",
        "specvis": "8e18409bea546523e0090f9bed391633038b9e42",
        "suspect": "6b7a9db223c386546d909b8c5475e0a2ba14b1d3",
        "tarquin": "47e9b98263bf27f5a732445b1a13121005326b09",
        "vespa_io": "14d732712f0a32d9a2093b536ca8d4755c318107",
    }
    SUBSET = [
        "Siemens/VBData/Twix/meas_MID153_svs_se_Tra_sat_FID108743.dat",
        "Siemens/VBData/DICOM/svs_se_Tra_sat_13_1/*",
        "Siemens/VBData/tim_trio_sop_class_uid/*",
        "Siemens/VEData/Twix/meas_MID00242_FID62747_svs_se_iso_tra_sat.dat",
        "Siemens/VEData/rda/svs_se_iso_tra_sat.rda",
        "Siemens/VEData/DICOM/svs_se_iso_tra_sat_13_1/*",
        "Siemens/VEData/T1.nii.gz",
        "Siemens/XAData/XA20/DICOM/*",
        "Siemens/XAData/XA20/rda/*",
        "Siemens/XAData/XA30/*.dcm",
        "Siemens/XAData/XA31/rda/*",
        "Siemens/anon/*",
        "Siemens/fid/*",
        "Siemens/rda/*",
        "UIH/mrs_data/dicom/svs_press_te144_SVS_801/*",
        "UIH/mrs_data/dicom/csi_hise_te144_CSI_1201/*",
        "bruker/PV-360.1.1/subject",
        "bruker/PV-360.1.1/15/**",
        "bruker/PV-360.3.5/subject",
        "bruker/PV-360.3.5/19/**",
        "bruker/PV-6.0.1/subject",
        "bruker/PV-6.0.1/10/**",
        "ge/pFiles/svMRS/P03072.7",
        "ge/from_dicom/*",
        "philips/P1/*",
        "philips/DICOM/SV_phantom_center/*",
        "philips/DICOM/structural/*",
        "philips/hyper/*.SPAR",
        "philips/hyper/*.SDAT",
        "philips/hyper/*.dcm",
        "philips/HERCULES_spar_sdat/*",
        "jmrui/*",
        "other/*",
        "varian/**",
    ]

    # further public sets: folder -> (git URL, paths to check out, or None for the whole repo)
    NIIVUE_FILES = [f"packages/niivue/demos/images/{name}" for name in (  # tracts, meshes, ...
        "dsistudio.src.gz",
        "dsistudio.fib.gz",
        "TR_S_R.tt.gz",
        "colby.trx",
        "colby.trk",
        "tract.SLF1_R.tck",
        "tract.FAT_R.vtk",
        "mni152.SLF1_R.tsf",
        "mz3/3Mesh.mz3",
        "mz3/11ScalarMesh.mz3",
        "mz3/cortex_5124.mz3",
        "Lobules.label.gii",
        "trix/mask_1bit.mif",
        "trix/fa.mif",
    )] + ["LICENSE"]
    FREESURFER_FILES = [  # fsaverage surfaces, morphometry, annotation, label
        "fsaverage/surf/lh.white",
        "fsaverage/surf/lh.pial",
        "fsaverage/surf/lh.inflated",
        "fsaverage/surf/lh.curv",
        "fsaverage/surf/lh.sulc",
        "fsaverage/surf/lh.thickness",
        "fsaverage/label/lh.aparc.annot",
        "fsaverage/label/lh.V1.label",
        "LICENSE.rst",
        "README.rst",
        "subjects/bert/surf/lh.inflated.nofix",
    ]
    REPOSITORIES = {
        "mrs_fitting_challenge": ("https://github.com/wtclarke/mrs_fitting_challenge.git", None),
        "suspect": ("https://github.com/openmrslab/suspect.git", ["tests/test_data"]),
        "tarquin": ("https://github.com/martin3141/tarquin.git", ["data"]),
        "dcm_qa_spec": ("https://github.com/neurolabusc/dcm_qa_spec.git", None),
        "lcmodel": ("https://github.com/schorschinho/LCModel.git", ["test_lcm"]),
        "vespa_io": (
            "https://github.com/vespa-mrs/vespa.io.git",
            ["docs/user_manuals/files/tutorial_data_analysis.zip"],
        ),
        "hyperpolarized_toolbox": (
            "https://github.com/LarsonLab/hyperpolarized-mri-toolbox.git",
            ["reconstruction/EPSI demo/dummy_ddf"],
        ),
        "basis_toolbox": (
            "https://github.com/igweckay/MRS-Basis-Set-Conversion-Toolbox.git",
            ["sample_basis_sets"],
        ),
        "osprey": ("https://github.com/schorschinho/osprey.git", ["fit/basissets", "exampledata"]),
        "fida": (  # FID-A's GE example P-files, PRESS and MEGA-PRESS (BSD-3, LFS)
            "https://github.com/CIC-methods/FID-A.git", ["/exampleData/GE", "/LICENSE.txt"],
        ),
        "osprey_mrsi": (  # Philips 5-slice MRSI SPAR/SDAT with the subject's T1w (MIT)
            "https://github.com/HJZollner/osprey-mrsi.git",
            ["/exampledata/mrsi/Philips/TE_15", "/LICENSE.md"],
        ),
        "bids_examples": (  # MRS-BIDS example trees, empty data files (no licence: local only)
            "https://github.com/bids-standard/bids-examples.git", ["mrs_*"],
        ),
        "spant": (  # spant's saved objects and example data (GPL-3: local test data only)
            "https://github.com/martin3141/spant.git", ["*.rds", "inst/extdata"],
        ),
        "dmiwizard": (  # deuterium MRSI data and outputs of DMIWizard (CC0)
            "https://github.com/radegraaf/DMIWizard.git", None,
        ),
        "mrscloud": (  # MRSCloud simulation configurations (no licence: local only)
            "https://github.com/shui5/MRSCloud.git", ["*.json", "LICENSE*"],
        ),
        "specvis": (  # LCModel and TARQUIN outputs of GE, Philips and Siemens data (MIT)
            "https://github.com/HJZollner/SpecVis.git", ["/examples/data", "/LICENSE.md"],
        ),
        "mrs_sim": (  # MRS-Sim's basis set and parameter files (AGPL-3: local test data only)
            "https://github.com/JohnLaMaster/MRS-Sim.git",
            [f"/src/basis_sets/{name}" for name in ("PRESS_30_GE_2000.mat", "artifacts.mat",
                                                     "ranges_30ms.mat", "metabolite_database.json",
                                                     "metabolites_database.json")]
            + ["/LICENSE.md"],
        ),
        "fsl_mrs_testdata": (  # FSL-MRS test data (GitHub mirror, LFS; non-commercial: local only)
            "https://github.com/wtclarke/fsl_mrs.git",
            [f"/fsl_mrs/tests/testdata/{folder}" for folder in ("fmrs_tools", "sim", "mrs_io")]
            + ["/LICENSE"],
        ),
        "bruker2nifti": (  # ParaVision banana study (MIT repository; data PDDL)
            "https://github.com/SebastianoF/bruker2nifti.git",
            ["/test_data/bru_banana", "/LICENSE*"],
        ),
        "brkraw_dataset": (  # pruned ParaVision 6.0.1 phantom study (CC BY 4.0; PV5.1 is 231 MB)
            "https://github.com/BrkRaw/brkraw-dataset.git",
            ["/PV6.0.1", "/LICENSE", "/README.md"],
        ),
        "bidsphysio": (  # physio logs with their BIDS conversions (MIT)
            "https://github.com/cbinyu/bidsphysio.git",
            [f"bidsphysio.{m}/tests/data" for m in ("acq2bids", "base", "dcm2bids", "edf2bids",
                                                     "physio2bids", "pmu2bids")],
        ),
        "bioread": (  # BIOPAC AcqKnowledge files of versions 3.8.1 to 5.0.1 (MIT)
            "https://github.com/uwmadison-chm/bioread.git", ["test/data", "test/fixtures"],
        ),
        "komamri": (  # KomaMRI's test files: Pulseq files with MATLAB Pulseq's readings, JEMRIS
            # signals, phantoms, a simulated MRD file (MIT)
            "https://github.com/JuliaHealth/KomaMRI.jl.git",
            ["KomaMRICore/test/test_files", "KomaMRIFiles/test/test_files",
             "KomaMRIPlots/test/test_files", "examples/2.phantoms"],
        ),
        "mri_protocol": (  # one Siemens Vida protocol as .exar1, printed .xml and .pdf (MIT)
            "https://github.com/lrq3000/mri_protocol.git", ["SiemensVidaProtocol"],
        ),
        "dicompare": (  # protocol fixtures: .exar1, .pro, printed protocols, ExamCards (MIT)
            "https://github.com/astewartau/dicompare.git",
            ["dicompare/tests/fixtures", "DUAL_ECHO_EPI.ExamCard", "SSdense_July2024.ExamCard"],
        ),
        "abcd_protocols": (  # ABCD study protocols: a Philips ExamCard and printed PDFs (Unlicense)
            "https://github.com/nih-fmrif/abcd_protocols.git", None,
        ),
        "scanphyslog2bids": (  # Philips SCANPHYSLOG files with their scans (MIT)
            "https://github.com/lukassnoek/scanphyslog2bids.git", ["scanphyslog2bids/data"],
        ),
        "pyamares": ("https://github.com/HawkMRS/pyAMARES.git", ["pyAMARES/examples", "tests"]),
        "profit": ("https://gitlab.tuebingen.mpg.de/AG_Henning/ProFit-1D.git", ["sampleBasisSet"]),
        "nibabel": (
            "https://github.com/nipy/nibabel.git",
            ["nibabel/tests/data", "nibabel/nicom/tests/data", "nibabel/gifti/tests/data"],
        ),
        "dcm_qa_nih": ("https://github.com/neurolabusc/dcm_qa_nih.git", None),
        "dcm_qa_enh": ("https://github.com/neurolabusc/dcm_qa_enh.git", None),
        "dcm_qa_mosaic": ("https://github.com/neurolabusc/dcm_qa_mosaic.git", None),
        "dcm_qa_ts": ("https://github.com/neurolabusc/dcm_qa_ts.git", None),
        "dcm_qa_12bit": ("https://github.com/neurolabusc/dcm_qa_12bit.git", None),
        "dcm_qa_frag": ("https://github.com/neurolabusc/dcm_qa_frag.git", None),
        "dcm_qa_me": ("https://github.com/neurolabusc/dcm_qa_me.git", None),
        "dcm_qa_pdt2": ("https://github.com/neurolabusc/dcm_qa_pdt2.git", None),
        "dcm_qa": ("https://github.com/neurolabusc/dcm_qa.git", None),
        "dcm_qa_ge": ("https://github.com/neurolabusc/dcm_qa_ge.git", None),
        "dcm_qa_xa30": ("https://github.com/neurolabusc/dcm_qa_xa30.git", None),
        "dcm_qa_philips": ("https://github.com/neurolabusc/dcm_qa_philips.git", None),
        "dcm_qa_philips_enh": ("https://github.com/neurolabusc/dcm_qa_philips_enh.git", None),
        "dcm_qa_philips_asl": ("https://github.com/neurolabusc/dcm_qa_philips_asl.git", None),
        "dcm_qa_uih": ("https://github.com/neurolabusc/dcm_qa_uih.git", None),
        "dcm_qa_canon_enh": ("https://github.com/neurolabusc/dcm_qa_canon_enh.git", None),
        "dcm_qa_toshiba": ("https://github.com/neurolabusc/dcm_qa_toshiba.git", None),
        "dcm_qa_agfa": ("https://github.com/neurolabusc/dcm_qa_agfa.git", None),
        "dcm_qa_fmap": ("https://github.com/neurolabusc/dcm_qa_fmap.git", None),
        "dcm_qa_dti": ("https://github.com/neurolabusc/dcm_qa_dti.git", None),
        "dcm_qa_asl": ("https://github.com/neurolabusc/dcm_qa_asl.git", None),
        "dcm_qa_stc": ("https://github.com/neurolabusc/dcm_qa_stc.git", None),
        "mrtrix_test_data": (
            "https://github.com/MRtrix3/test_data.git",
            ["dwi.mif", "mask.mif", "template.mif.gz", "mrmath", "mrconvert"],
        ),
        "bruker_data_test": (  # Bruker TopSpin experiments, folders and zip exports (MIT)
            "https://github.com/cheminfo/bruker-data-test.git", ["data"],
        ),
        "jeol_data_test": (  # JEOL Delta .jdf files, 1D and 2D (MIT)
            "https://github.com/cheminfo/jeol-data-test.git", ["data"],
        ),
        "jcamp_data_test": (  # NMR spectra and FIDs as JCAMP-DX, several vendors (MIT)
            "https://github.com/cheminfo/jcamp-data-test.git", ["data/nmr", "LICENSE"],
        ),
        "nmrml": (  # Bruker and Varian FIDs with their nmrML conversions (MIT)
            "https://github.com/nmrML/nmrML.git", ["examples", "LICENSE"],
        ),
        "bvbabel": (  # BrainVoyager files (MIT)
            "https://github.com/ofgulban/bvbabel.git", ["test_data", "LICENSE"],
        ),
        "niivue": (  # tractography, mesh, DSI Studio and MRtrix demo files (BSD-2 repository)
            "https://github.com/niivue/niivue.git", NIIVUE_FILES,
        ),
        "pyvista_vtk_data": (  # VTK legacy and XML images (Apache-2.0 repository)
            "https://github.com/pyvista/vtk-data.git",
            ["Data/brain.vtk", "Data/head.vti", "LICENSE"],
        ),
        "jnifti": (  # JNIfTI samples (Apache-2.0)
            "https://github.com/NeuroJSON/jnifti.git", ["samples", "LICENSE_Apache-2.0.txt"],
        ),
        "i2nii": (  # Stimulate .spr/.sdt (BSD-2)
            "https://github.com/rordenlab/i2nii.git", ["test", "LICENSE"],
        ),
        "lipsia": (  # Vista .v images (Apache-2.0)
            "https://github.com/lipsia-fmri/lipsia.git", ["data", "LICENSE"],
        ),
        "laynii": (  # the NIfTI sources of three lipsia Vista files (BSD-3)
            "https://github.com/layerfMRI/LAYNII.git",
            ["test_data/Ding2016_occip_T2starweighted_filtered_for_tests.nii.gz",
             "test_data/Ding2016_occip_rim.nii.gz", "test_data/rim_M.nii.gz", "LICENSE"],
        ),
        "nifti_zarr_py": (  # NIfTI-Zarr examples with their NIfTI sources (MIT)
            "https://github.com/neuroscales/nifti-zarr-py.git", ["tests/data", "LICENSE"],
        ),
        "nitest_freesurfer": (  # fsaverage surfaces, annot, label (FreeSurfer licence, kept)
            "https://github.com/effigies/nitest-freesurfer.git", FREESURFER_FILES,
        ),
        "nitransforms": (  # one affine as AFNI, LTA, FSL, ITK and X5 files, warps (MIT)
            "https://github.com/nipy/nitransforms.git", ["nitransforms/tests/data", "LICENSE"],
        ),
        "nmrglue_repo": (  # NMRPipe files written by NMRPipe from a known recipe (BSD-3)
            "https://github.com/jjhelmus/nmrglue.git", ["nmrglue/fileio/tests/data", "LICENSE.txt"],
        ),
        "simpyson": (  # one SIMPSON run: input, FID, spectrum and a CSV of the FID (MIT)
            "https://github.com/nuts-org/simpyson.git", ["examples/read", "LICENSE.md"],
        ),
        "mrsimulator": (  # SIMPSON FIDs with their inputs and spin systems (BSD-3)
            "https://github.com/deepanshs/mrsimulator.git",
            ["tests/spectral_integration_tests/simpson_simulated_lineshapes", "LICENSE"],
        ),
        "quadsystems_data_test": (  # RS2D proton and HSQC sets (no licence file: local only)
            "https://github.com/cheminfo/quadsystems-data-test.git",
            ["data/sample1/sample1-proton.zip", "data/sample3/sample3-hsqc.zip"],
        ),
    }
    SOURCEFORGE_GADGETRON = "https://sourceforge.net/projects/gadgetron/files/testdata/standalone"
    ARCHIVES = {  # folder: archive(s) unpacked into it
        "tcia_hitachi_oasis": (  # Hitachi Oasis DWI-ADC, CMB-BRCA (CC BY 4.0)
            "https://services.cancerimagingarchive.net/nbia-api/services/v1/getImage?SeriesInstanceUID="
            "1.3.6.1.4.1.14519.5.2.1.93796319512998741262662885610411350810"
        ),
        "tcia_hitachi_echelon": (  # Hitachi Echelon Oval DWI b300, CMB-MML (CC BY 4.0)
            "https://services.cancerimagingarchive.net/nbia-api/services/v1/getImage?SeriesInstanceUID="
            "1.3.6.1.4.1.14519.5.2.1.1.9679156953940711646830195889485639413"
        ),
        "nmrglue": (  # nmrglue's test data: Agilent, Bruker, Tecmag, SIMPSON inputs (BSD-3 project)
            "https://github.com/jjhelmus/nmrglue/releases/download/v0.5/test_data_v0.5-dev.zip"
        ),
        "trx_test_data": (  # one tractogram as .trx/.trk/.tck/.vtk (no licence: local only)
            "https://github.com/tee-ar-ex/trx-test-data/releases/download/v0.1.0/gold_standard.zip"
        ),
        "gadgetron_arrays": (  # Gadgetron hoNDArray dumps (SourceForge test data, no licence)
            f"{SOURCEFORGE_GADGETRON}/shepp.tar.gz/download",
            f"{SOURCEFORGE_GADGETRON}/fb_data.zip/download",
        ),
        "spinsolve_zenodo": (  # Spinsolve inversion recovery of formic acid, CC BY 4.0
            "https://zenodo.org/records/15131439/files/SIR-SWAPE_data.zip?download=1"
        ),
        "spinsolve_ethanol": (  # Spinsolve ethanol 1H with its JCAMP-DX twin (no licence: local)
            "https://github.com/jjhelmus/nmrglue/files/7077567/092237-1D.EXTENDED%2B-EtOH.zip"
        ),
        "spinsolve_examples": (  # Spinsolve urea 13C and an Expert set (no licence: local)
            "https://github.com/jjhelmus/nmrglue/files/7083773/Data.Examples.zip"
        ),
    }
    # single files: folder -> (base URL, {relative path: name or content id under the base})
    GITHUB = "https://raw.githubusercontent.com"  # raw files at the commit named in the URL
    PYNRRD = f"{GITHUB}/mhe/pynrrd/deff953027024a87ad5522084f5ef4a338d1ad33/nrrd/tests/data"  # MIT
    SWELLING = (  # fdf images and their ImageJ text exports, CC BY 4.0 (Beata Wereszczyńska)
        f"{GITHUB}/BeataWereszczynska/"
        "Swelling_tablet_fronts_D_k_from_MRI_T2_or_img/e0da811c69f8547b3d3bfffc6ffb86eff6a93a8a"
    )
    IPFS = "https://ipfs.filebase.io/ipfs"  # gateway to ITK's test data store, Apache 2.0
    PYNRRD_FILES = (
        "BallBinary30x30x30.nhdr", "BallBinary30x30x30.nii.gz", "BallBinary30x30x30.nrrd",
        "BallBinary30x30x30.raw", "BallBinary30x30x30_byteskip_minus_five.nhdr",
        "BallBinary30x30x30_byteskip_minus_one.nhdr",
        "BallBinary30x30x30_byteskip_minus_one_nifti.nhdr", "BallBinary30x30x30_bz2.nrrd",
        "BallBinary30x30x30_gz.nrrd", "BallBinary30x30x30_gz_byteskip_minus_one.nrrd",
        "BallBinary30x30x30_gz_lineskip.nrrd", "BallBinary30x30x30_nifti.nhdr",
        "test1d_ascii.nrrd", "test2d_ascii.nrrd", "test_customFields.nrrd",
        "test_simple4d_raw.nrrd",
    )
    SWELLING_FILES = (
        "MRI_FDF/0009.fdf", "MRI_FDF/0030.fdf", "MRI_TXTimages/0009.txt", "MRI_TXTimages/0030.txt",
        "LICENSE",
    )
    ITK_GE_FILES = {  # relative path: content id
        "test_ge5/113766.003.001": "bafkreiecl6v2p36p5ewgmmptvjajopa2bod3bcnqdgq2rosq4nmd25fl3e",
        "test_ge5/113766.003.002": "bafkreicbywnrrjcl2wehhbqmff73bjcwwoucopxutj53g5virc5x2qal6m",
        "test_ge5/113766.003.003": "bafkreihvzsg2qtvsy7pbdry25tzm5gzjqwyo5gyfw36vix26chj5eu4oe4",
        "test_ge5/113766.003.004": "bafkreiffchdk6cqi2tkyysxfwbaw2kqit6k7fq7exnsbopn76ehrtp2jfq",
        "test_ge5/113766.003.005": "bafkreiafcd4siu7wrrm7c6k5ou5a7wm4p2j7iyczgngjh5h5a74rmk4eem",
        "test_ge5/113766.003.006": "bafkreicv562xhqs7mdeasawxh5p5kjnhua4boomkvjp2i4ob6fskhvnv5i",
        "test_ge4/19771.002.001": "bafkreidl5lywjunmfxfy6kbaocfok2fuehj5bx4ciiozw46pcxaa44rzte",
        "test_ge4/19771.002.002": "bafkreib5x4r4zcroilk36n2bsx3wo7y5grmoosudojifnn2dcf2viwieiu",
        "test_ge4/19771.002.003": "bafkreickggjzritwhvbdqj64w6s4olnsh5f4icp6ycqyvtidpzybqitndm",
        "test_ge4/19771.002.004": "bafkreia6nz4nrxgal47ns5epex7wxgaag4gughg5xorjem7oewdj7ck6nu",
        "test_ge4/19771.002.005": "bafkreic4zoyqnybqogydtkiwidosy3v6xwnofzjnofir7txgd553bel4zq",
        "test_ge4/19771.002.006": "bafkreiftiogu3h7dpyk55svoz6fw7ybzlfd3u3odancrs23rhgljrbjvdq",
        "ct_genesis/c_vf1122.fre": "bafkreia6hxgzn43ez65h4tren4dxlcoheh665pfaq4rysylc6tygazztd4",
        "ct_genesis/c_vf1123.fre": "bafkreidcnq2bohnkvzvmexfbpedg4xlxvov77a2nqcvoyfn2deu2eqptmy",
        "ct_genesis/c_vf1210.fre": "bafkreih35u5ecdox6sbbwphke7f3xsq7dea7gdeeeizorgyo67e6sabcwi",
        "ct_genesis/c_vf1211.fre": "bafkreif26rvs3wdnvsoiyycpidrirr4fygob3fsn3bfhlde6e7frllfpgq",
        "baseline/c_vf1122.fre.mha": "bafybeieqjaqvkwbubml5lsnwzy25wlgadhwqtytt6mig6g6n6f7yb3tfcu",
        "baseline/c_vf1210.fre.mha": "bafybeifecxwzugdiethtnupgvc5uumlkyucp7zbkokfbzpzgb6nk2xecri",
        "baseline/113766.003.001.mha":
            "bafkreighxzakrzvtd5ykjw5ju4eycxwmxcruphkqi6weza2zayhx2ub33a",
        "baseline/19771.002.001.mha": "bafkreidvxasu7bdqrqvsicgkmirp4tzunpgnm6z4y6egoo5ch3f6yyrxyi",
    }
    ITK_IO_FILES = {  # ITK's GIPL test image and the baseline its reading must equal
        "ramp.gipl": "bafkreibtmnmqob7py3i5yqrs7w2a3mjuax7guh7ouie74k2gdorv5agoee",
        "ramp.gipl.gz": "bafkreif5qdohfa6d6otd2xj7wn523qaxeypqsgmmqntklmsvnghtqm3xgi",
        "baseline/ramp.mhd": "bafkreibybxnagopkoydjp67r3w2i2hkl57fxxthwnf4ap33ngmg3vl2z7u",
        "baseline/ramp.raw": "bafkreieqf2sifxgtp3xffbv3zplzya36iqbvq6rszcjme6eev4jcf7x3le",
    }
    KITWARE = "https://data.kitware.com/api/v1/file/hashsum/sha512"  # SimpleITK-Notebooks data
    ANTS_FILES = {  # one ANTs registration as affine .mat and composite .h5 (Apache 2.0)
        "B1_fixed_B2_moving0GenericAffine.mat": "09eaa8e86eb2fdf4617887ac330da1c8b26c2a25ef69e53a89"
        "d69f81b350ec9461635c93eb22f011cbd4256e4a915c40c09e6d28a5079739b2312d793bab07d3/download",
        "B1_fixed_B2_movingComposite.h5": "184e27629eb4a0ae03d23443503592a94b2f807a5267a4b98353de"
        "dcadcebec71ac521eb297256c4b298eacc90af99fa1d1af1815ad14a14501a479179dae385/download",
    }
    MALATERRE = "https://raw.githubusercontent.com/malaterre"
    GDCMDATA = (  # legacy MR DICOM and ACR-NEMA files (gdcmdata: no licence, local only)
        "MR-MONO2-12-an2.acr", "MR-MONO2-12-angio-an1.acr", "MR-MONO2-16-head.dcm",
        "MR-MONO2-8-16x-heart.dcm", "MR16BitsAllocated_8BitsStored.dcm",
        "MR-Brucker-CineTagging-NonSquarePixels.dcm",
        "MR_ELSCINT1_00e1_1042_SQ_feff_00e0_Item.dcm",
        "MR_GE_with_Private_Compressed_Icon_0009_1110.dcm", "MR_Spectroscopy_SIEMENS_OF.dcm",
        "PICKER-16-MONO2-No_DicomV3_Preamble.dcm", "PICKER-16-MONO2-Nested_icon.dcm",
        "SIEMENS_GBS_III-16-ACR_NEMA_1.acr", "SIEMENS_MAGNETOM-12-ACR_NEMA_2-Modern.dcm",
        "TOSHIBA_MRT150-16-MONO2-ACR_NEMA_2.dcm", "gdcm-MR-SIEMENS-16-2.acr",
        "gdcm-ACR-LibIDO.acr",
    )
    GDCMDATA_FILES = {  # at a commit, + GDCM's MD5s of the decoded images
        name: f"gdcmdata/9b38ac7a8baee4e943505ab3c56fb7d19d54754f/{name}" for name in GDCMDATA
    } | {
        "gdcmMD5DataImages.cxx": "GDCM/2cd05d13222b175e791b5ae3c08feeabcc1ed1f0/Testing/Source/"
                                 "Data/gdcmMD5DataImages.cxx",
    }
    CORONADO = (  # one scan of rmcoronado/IEE3773_2-2023
        f"{GITHUB}/rmcoronado/IEE3773_2-2023/63d240996e938f5b4ea79bacc8fef3238f61c4cb/"
        "4_%20Separacion%20de%20agua%20y%20grasa/data/flyback_no/DIXON_2P"
    )
    CORONADO_FILES = {  # Philips 2-point Dixon raw with the scanner's DICOM (no licence: local)
        f"dixon_2p/{name}": name for name in ("RAW/raw_000.data", "RAW/raw_000.list",
                                              "DICOM/IM_000.dcm")
    }
    ISMRMRD = "https://downloads.sourceforge.net/project/ismrmrd/data"  # ISMRMRD's own samples
    ISMRMRD_FILES = ("simple_gre.h5", "simple_spiral.h5")
    ISMRMRD_FILES_ALL = ("3D_partial_fourier.h5",)
    GADGETRON = "https://gadgetrondata.blob.core.windows.net/gadgetrontestdata"
    GADGETRON_FILES = (  # twix imaging .dat with their ISMRMRD conversions and reconstructions
        "simple_gre/meas_MiniGadgetron_GRE.dat", "simple_gre/simple_gre_in_20220831.mrd",
        "simple_gre/ismrmrd_dump_output_20240811.h5", "simple_gre/simple_gre_out_20210909_klk.mrd",
        "simple_gre/ref_20240810.mrd",
        "radial_phantom/meas_MID00133_FID20080_CV_Radial_Fixed_Angle_128_x8_32phs.dat",
        "radial_phantom/fixed_radial_mode1_20210923_klk.mrd",
        "T2W/meas_MID00057_T2w.dat", "T2W/generic_grappa_T2W_ref_20220817_klk.mrd",
        "generic/meas_MID01095_FID40115/meas_MID01095_FID40115.mrd",
        "generic/meas_MID01095_FID40115/ref_20210923_klk.mrd",
        "matlab/Kidney4cmSlice.mrd", "hyper/Kidney4cmSlice_sb_outV4.mrd",
        "spiral/simple_spiral_out_v2.mrd", "gre_3d/simple_gre_out_3d_20210910_klk.mrd",
        "grappa_3d/grappa2x1_ref_20210917.mrd", "epi/epi_2d_out_20161020_pjv.mrd",
        "rtgrappa/grappa_rate2_cpu_out.mrd",
        "cmr/T1SRmapping/meas_MID00613_FID40909_pre_SASHA_10pt_TS600_256/"
        "meas_MID00613_FID40909_pre_SASHA_10pt_TS600_256.dat",  # with PMU waveforms (62 MB)
        "tse/meas_MID00450_FID76726_SAX_TE62_DIR_TSE/"
        "meas_MID00450_FID76726_SAX_TE62_DIR_TSE.dat",
    )
    GADGETRON_FILES_ALL = (  # the large raw files (0.1 to 1.2 GB each)
        "gre_3d/meas_MID248_gre_FID30644.dat", "spiral/meas_MID00080_FID16005_MiniIRT_B0.dat",
        "spiral/meas_MID1132_MiniIRT_spiral_16int_tr500_acc1_10reps_FID13142.dat",
        "rtgrappa/acc_data_with_device_2.dat", "epi/meas_MID517_nih_ep2d_bold_fa60_FID82077.dat",
        "grappa_3d/gre_3D_Grappa2x1.mrd", "grappa_3d/gre_3D_Grappa2x2.mrd",
        "grappa_3d/grappa2x2_ref_20210917.mrd",
        "generic/meas_MID836_1slice_FID22517/meas_MID836_1slice_FID22517.dat",
        "generic/meas_MID836_1slice_FID22517/ref_20220817_klk.mrd",
    )
    M4RAW = (  # CC BY 4.0
        "https://huggingface.co/datasets/mylyu/M4Raw_brain/resolve/"
        "46cb84455c0d6653b3b4afe27d56b10fbd4cd424"
    )
    M4RAW_FILES = ("multicoil_test/2022101103_T206.h5", "H5_FORMAT.md", "LICENSE")
    LABRAWSIN = f"{GITHUB}/welcheb/labrawsin_env/e294ac8fa2ab60c51c03d141d00a5f05fe89dd4c"  # MIT
    LABRAWSIN_FILES = {  # one Philips raw/lab/sin export (coronal GRE)
        **{f"20250617_210621_COR_GRE.{s}": f"20250617_210621_COR_GRE.{s}"
           for s in ("lab", "raw", "sin")},
        "LICENSE": "LICENSE",
    }
    GE_TO_ISMRMRD = (  # NIH
        f"{GITHUB}/ismrmrd/ge_to_ismrmrd/89d71b7dbfe3b3856df9eb953aedbe9bfffd3409"
    )
    GE_TO_ISMRMRD_FILES = {  # P-files and ScanArchives of GE's converter, public domain
        "P20480_GRE.7": "sampleData/P20480_GRE.7", "P21504_FSE.7": "sampleData/P21504_FSE.7",
        "ScanArchive_GRE.h5": "sampleData/ScanArchive_GRE.h5",
        "ScanArchive_FSE.h5": "sampleData/ScanArchive_FSE.h5",
        "ScanArchive_EPI.h5": "sampleData/ScanArchive_EPI.h5", "LICENSE": "LICENSE",
    }
    OSF = "https://osf.io"  # phys2bids' test files (project 3txqr, no licence stated)
    OSF_FILES = {  # GE physio logs: file: OSF file id
        "PPGData_epiRT_0000000000_00_00_000.gep": "wb84d/download",
        "RESPData_epiRT_0000000000_00_00_000.gep": "qawjv/download",
        "PPGData_epiRT_0000000000_00_00_000": "u9wsr/download",
        "RESPData_epiRT_0000000000_00_00_000": "49xpw/download",
    }
    TOPPE = f"{GITHUB}/toppeMRI/toppe/f3ae4f342058bb40d8ce87ef48cc92a122a82026"  # MIT
    TOPPE_FILES = {  # the public TOPPE files: one .mod, a module list, two entry files
        "tipdown.mod": "attic/c++/tipdown.mod",
        "modules.txt": "attic/examples/ISMRM2019_SoftwareDemo/modules.txt",
        "toppe0.entry": "attic/examples/3DGRE/toppe0.entry",
        "toppeN.entry": "attic/examples/MRITogether2021_PulseqOnGE/EPI/toppeN.entry",
        "LICENSE": "LICENSE",
    }
    MRD_REPOSITORY = f"{GITHUB}/ismrmrd/mrd/5ca61525e776a2b374c0350ac4a5f2fd46ccb827"  # MIT
    MRD_FILES = {  # a Pulseq file the MRD tools convert, and the licence
        "haste.seq": "test/test_data/pulseq/1.4.2/haste.seq", "LICENSE": "LICENSE",
    }
    BMRB = "https://bmrb.io/ftp/pub/bmrb/entry_directories"  # BMRB: public domain statement
    BMRB_FILES = {  # Varian FIDs beside their NMRPipe and Sparky files, and the assigned shifts
        f"{entry}/{name}": f"bmr{entry}/{folder}/{name}"
        for entry, folder, names in (
            ("15089", "timedomain_data/JMA.I.2803_StR65_gNhsqc.fid",
             ("fid", "procpar", "fid.com", "test.fid", "Process_N15_HSQC.csh")),
            ("17169", "timedomain_data/v600/chsqc_ct28",
             ("fid", "procpar", "pipe_conversion/C13_hsqc.fid", "C13_hsqc.pipe", "C13_hsqcB.ft",
              "Convert_C13_hsqc.csh", "Process_C13_hsqc.csh")),
            ("18465", "timedomain_data/v6/NHSQC",
             ("fid", "procpar", "o157_nhsqcv6.ucsf", "Convert_N15_HSQC.csh",
              "Process_N15_HSQC.csh")),
        )
        for name in names
    } | {f"{e}/bmr{e}_3.str": f"bmr{e}/bmr{e}_3.str" for e in ("15089", "17169", "18465")}
    YARRA = (
        f"{GITHUB}/yarra-framework/yarramodules-examples/49d5215b281578a28124be5c9f82b8f7942923f8"
    )
    YARRA_FILES = {  # Yarra mode and module files (README says GPL: local test data only)
        name: name for name in (
            "BartSample/modes/BartSample.mode", "BartSample/BartSample.ymf",
            "MatlabSample/modes/MatlabSample_Drive.mode",
            "MatlabSample/modes/MatlabSample_PACS.mode", "MatlabSample/MatlabSample.ymf",
            "README.md",
        )
    }
    PHYSIO_EXAMPLES = (
        f"{GITHUB}/ComputationalPsychiatry/PhysIO-Examples/ae3c9f8048c7c74050bd8f8b960f26a30c880e1f"
    )
    PHYSIO_EXAMPLES_FILES = {  # the HCP physio log (GPL repository: local test data only)
        "Siemens_HCP/PPU3T/tfMRI_MOTOR_LR_Physio_log.txt":
            "Siemens_HCP/PPU3T/tfMRI_MOTOR_LR_Physio_log.txt",
    }
    NIDMRESULTS = (
        f"{GITHUB}/incf-nidash/nidmresults-examples/dfbcca00d59e58ba1ecee02f9788d89cd9ecb243"
    )
    NIDMRESULTS_FILES = {  # two SPM analyses (SPM.mat) with their NIDM-Results ground truth
        name: name for name in (  # (no licence: local test data only)
            "README.md", "spm_default/SPM.mat", "spm_default/batch.m", "spm_default/config.json",
            "spm_default/README.md", "spm_full_example001/SPM.mat",
            "spm_full_example001/batch.m", "spm_full_example001/config.json",
            "spm_full_example001/nidm_example001.mat",
            "_ground_truth/1.3.0/spm_full_example001/example001_spm_results.ttl",
            "_ground_truth/1.3.0/con_t/nidm.ttl", "_ground_truth/1.3.0/hrf_spmcanonical/nidm.ttl",
            "_ground_truth/1.3.0/thr_voxeluncp001/nidm.ttl",
        )
    }
    MARGE = (  # MaRGE FENCE data (TU Graz, CC BY 4.0): members of the record's 2.2 GB zip
        "https://repository.tugraz.at/api/records/j111b-6q129/files/data.zip/container"
    )
    MARGE_FILES = {  # a Localizer, a noise scan and a RARE with their .csv, one setup note
        name: f"data/{name}" for name in (
            "FENCE_InVivoSNR/FENCE/FENCE_Setup.txt",
            "FENCE_InVivoSNR/FENCE/NoiseFactor/Noise.673.csv",
            "FENCE_InVivoSNR/FENCE/NoiseFactor/Noise.673.mat",
            "FENCE_InVivoSNR/FENCE/Spectrum/Localizer.972.csv",
            "FENCE_InVivoSNR/FENCE/Spectrum/Localizer.972.mat",
            "FENCE_Phantom_OSIIcoil/NoShield/Imaging/Grounding_RARE.2025.11.07.15.38.47.924.csv",
            "FENCE_Phantom_OSIIcoil/NoShield/Imaging/Grounding_RARE.2025.11.07.15.38.47.924.mat",
        )
    }
    FILES = {
        "pynrrd": (PYNRRD, dict(zip(PYNRRD_FILES, PYNRRD_FILES, strict=True))),
        "agilent_fdf": (SWELLING, dict(zip(SWELLING_FILES, SWELLING_FILES, strict=True))),
        "itk_ge": (IPFS, ITK_GE_FILES),
        "ismrmrd": (ISMRMRD, dict(zip(ISMRMRD_FILES, ISMRMRD_FILES, strict=True))),
        "gadgetron": (GADGETRON, dict(zip(GADGETRON_FILES, GADGETRON_FILES, strict=True))),
        "m4raw": (M4RAW, dict(zip(M4RAW_FILES, M4RAW_FILES, strict=True))),
        "ge_to_ismrmrd": (GE_TO_ISMRMRD, GE_TO_ISMRMRD_FILES),
        "labrawsin": (LABRAWSIN, LABRAWSIN_FILES),
        "mrd": (MRD_REPOSITORY, MRD_FILES),
        "phys2bids_ge": (OSF, OSF_FILES),
        "toppe": (TOPPE, TOPPE_FILES),
        "bmrb": (BMRB, BMRB_FILES),
        "yarra": (YARRA, YARRA_FILES),
        "physio_examples": (PHYSIO_EXAMPLES, PHYSIO_EXAMPLES_FILES),
        "itk_io": (IPFS, ITK_IO_FILES),
        "simpleitk_ants": (KITWARE, ANTS_FILES),
        "gdcmdata": (MALATERRE, GDCMDATA_FILES),
        "philips_dixon": (CORONADO, CORONADO_FILES),
        "nidmresults": (NIDMRESULTS, NIDMRESULTS_FILES),
    }
    CONTAINERS = {  # folder: (an InvenioRDM zip's container URL, {target: member})
        "marge": (MARGE, MARGE_FILES),
    }
    COWS = "https://s3.amazonaws.com/openneuro.org/ds006812/sub-01/mrs/sourcedata"  # OpenNeuro
    COWS_FILES = {  # ds006812 (CC0): Siemens Prisma twix, sLASER metabolite and macromolecule scans
        name: name for name in ("sub-01_acq-01_svs_slaser_vapor7_metab_PFL.dat",
                                "sub-01_acq-04_svs_slaser_cows7_mm_PFL.dat")
    }
    FILES_ALL = {  # with --all
        "cows": (COWS, COWS_FILES),
        "ismrmrd": (ISMRMRD, dict(zip(ISMRMRD_FILES_ALL, ISMRMRD_FILES_ALL, strict=True))),
        "gadgetron": (
            GADGETRON, dict(zip(GADGETRON_FILES_ALL, GADGETRON_FILES_ALL, strict=True))
        ),
    }
    STRAWBERRY = "zenodo_repo_strawberry_mri"  # zenodo 7442381 (CC BY 4.0), one 13 GB zip
    STRAWBERRY_SCANS = f"{STRAWBERRY}/hydroref/s_20220824_strawberry_stol01_day01_hydroref_01"
    TBV = "https://download.brainvoyager.com/tbv/TBV_FacesHouses.zip"  # Turbo-BrainVoyager
    TBV_FILES = {  # sample (no licence stated: local test data only): V16, FMR/STC, AMR with
        name: f"TBV_FacesHouses/{name}" for name in (  # the Analyze and VMR of the same scan
            "SubjectNK_PreparedAnatomy/NK1.v16", "SubjectNK_PreparedAnatomy/NK1.vmr",
            "Ser0004/untitled.v16", "Ser0004/untitled.vmr", "Ser0004/untitled_firstvol.fmr",
            "Ser0004/untitled_firstvol.stc", "Ser0004/untitled_firstvol_as_anat.amr",
            "Ser0004/FacesHouses_firstvol.fmr", "Ser0004/FacesHouses_firstvol.stc",
            "Ser0004/FacesHouses_firstvol_IDENTITY.vtc",
            "Ser0004/FacesHouses_firstvol_VTC-Host.vmr", "Ser0004/Analyze00001.hdr",
            "Ser0004/Analyze00001.img", "Ser0004/Analyze00001.pos", "Ser0004/FFA_PPA.prt",
            "Ser0004/FacesHouses_3DMC.sdm",
        )
    }
    URL_ZIP_MEMBERS = {  # folder: (archive URL, {target: member}); read by HTTP range requests
        "brainvoyager_tbv": (TBV, TBV_FILES),
    }
    ZIP_MEMBERS = {  # folder: (Zenodo record, archive, {target: member})
        "varian_strawberry": ("7442381", f"{STRAWBERRY}.zip", {
            **fid_folder("mems.fid", f"{STRAWBERRY_SCANS}/mems_T2_MESE_strawberries_ms_T2_MESE_"
                         "sagittal_01.fid"),
            **fid_folder("fsems.fid", f"{STRAWBERRY_SCANS}/fsems_varianIR_prep_strawb_varianIR_"
                         "strawberry_sagittal_01.fid"),
            "t2_map.MAT": f"{STRAWBERRY}/qmaps/sb_href/s0_t2_2par_s01d01_hydroref.MAT",
            "readme.txt": f"{STRAWBERRY}/readme.txt",
        }),
        "lowfield_halbach": ("20411475", "repeatability_share_data.zip", {  # 47 mT (CC BY 4.0)
            name: f"repeatability_share_data/{name}" for name in (
                "dataset_description.json", "k-space_data/9092/T1w_TSE_340_ICU1.h5",
                "sub-9092/ses-icu01/anat/sub-9092_ses-icu01_T1w.nii.gz",
                "sub-9092/ses-icu01/anat/sub-9092_ses-icu01_T1w.json",
                "sub-9092/ses-icu01/misc/sub-9092_ses-icu01_run-02_T1w_kspace.nii.gz",
                "sub-9092/ses-icu01/misc/sub-9092_ses-icu01_run-02_T1w_kspace.json")
        }),
        "mrsi_bids": ("7701228", "chbh_2d_slaser_mrsi_bids.zip", {  # 2D MRSI in BIDS (CC BY 4.0)
            name: f"chbh_2d_slaser_mrsi_bids/{name}" for name in (
                "dataset_description.json", "CHANGES", "sub-01/mrs/sub-01_run-1_mrsi.nii.gz",
                "sub-01/mrs/sub-01_run-1_mrsi.json")
        }),
    }
    NEUROMET = "RawData-mrm29034_20211012_Riemann-Fillmer.zip"  # zenodo 5500320 (CC BY-NC-SA 4.0)
    ZIP_MEMBERS_ALL = {  # with --all
        "neuromet_special": ("5500320", NEUROMET, {  # Siemens 7 T twix, SPECIAL with three pulses
            name: name for name in ("p1_T1_1_GOIA.dat", "p1_T1_1_HS.dat", "p1_T1_1_WURST.dat")
        }),
        "varian_strawberry": ("7442381", f"{STRAWBERRY}.zip", {
            **fid_folder("mge3d.fid", f"{STRAWBERRY_SCANS}/mge3d_qsm_strawberry_lowres_mge_"
                         "6echo_qsm_01.fid"),
            "t2star_map.MAT":
                f"{STRAWBERRY}/qmaps/sb_href/s0_t2star_2par_s01d01_href_intmaskautoset.MAT",
        }),
    }
    RNMRTK_SOURCES = ("bruker_1d", "bruker_2d")  # nmrglue samples converted to RNMRTK
    MRD_PYTHON = "mrd-python==2.2.1"  # the MRD project's tools (MIT), run through uv only here
    MRD_CONVERSIONS = {  # MRD stream: ISMRMRD file it is converted from (ismrmrd_to_mrd)
        "generic_gre.mrd": "gadgetron/generic/meas_MID01095_FID40115/meas_MID01095_FID40115.mrd",
        "simple_gre.mrd": "gadgetron/simple_gre/simple_gre_in_20220831.mrd",
        "kidney_spiral.mrd": "gadgetron/matlab/Kidney4cmSlice.mrd",
        "simple_gre_images.mrd": "gadgetron/simple_gre/simple_gre_out_20210909_klk.mrd",
        "epi_images.mrd": "gadgetron/epi/epi_2d_out_20161020_pjv.mrd",
        "radial_images.mrd": "gadgetron/radial_phantom/fixed_radial_mode1_20210923_klk.mrd",
        "hyper_images.mrd": "gadgetron/hyper/Kidney4cmSlice_sb_outV4.mrd",
    }
    MRD_NDJSON = (  # binary streams also written as NDJSON
        "import sys, mrd\n"
        "with mrd.BinaryMrdReader(sys.argv[1]) as r, mrd.NDJsonMrdWriter(sys.argv[2]) as w:\n"
        "    w.write_header(r.read_header())\n"
        "    w.write_data(r.read_data())\n"
    )
    MRD_NOISE = (  # the noise covariance of a stream's noise readouts, by MRD's own writer
        "import sys, numpy as np, mrd\n"
        "with mrd.BinaryMrdReader(sys.argv[1]) as r:\n"
        "    head = r.read_header()\n"
        "    noise = [item.value for item in r.read_data()\n"
        "             if isinstance(item, mrd.StreamItem.Acquisition)\n"
        "             and item.value.head.flags & mrd.AcquisitionFlags.IS_NOISE_MEASUREMENT]\n"
        "data = np.concatenate([a.data for a in noise], axis=1)\n"
        "info = head.acquisition_system_information\n"
        "covariance = mrd.NoiseCovariance(\n"
        "    coil_labels=list(info.coil_label),\n"
        "    receiver_noise_bandwidth=info.relative_receiver_noise_bandwidth or 1.0,\n"
        "    noise_dwell_time_ns=noise[0].head.sample_time_ns or 0, sample_count=data.shape[1],\n"
        "    matrix=(data @ data.conj().T / data.shape[1]).astype(np.complex64))\n"
        "with mrd.BinaryMrdNoiseCovarianceWriter(sys.argv[2]) as w:\n"
        "    w.write_noise_covariance(covariance)\n"
    )
    NEMA = "ftp://medical.nema.org/medical/dicom/DataSets/WG16"
    NEMA_FILES = {  # spectroscopy DICOM examples of the DICOM working group 16
        "Siemens/Siemens_spectroEnhDICOM": None,  # None: every file in the folder
        "Philips/Philips%20MR%20Spectroscopy/DICOM": "XX_",  # only files starting with this
    }

    def __init__(self, dest: Path, everything: bool, retries: int):
        self.dest = dest
        self.everything = everything
        self.retries = retries
        socket.setdefaulttimeout(self.TIMEOUT)

    def run(self) -> None:
        """Every source; one that fails (network, server, a file missing there) is reported, the
        others go on, and the exit status is non-zero at the end."""
        self.dest.mkdir(parents=True, exist_ok=True)
        self.failed: list[str] = []
        for name, fetch, _, args in self.sources():
            self._step(name, fetch, *args)
        if self.failed:
            sys.exit("not fetched (rerun later): " + ", ".join(self.failed))

    def check(self) -> int:
        """What every source holds, without fetching or writing anything; 1 when a run would
        fetch something."""
        needed = []
        for name, _, status, args in self.sources():
            fetch, state = status(*args)
            print(f"{name}: {state}")
            if fetch:
                needed.append(name)
        print("to fetch: " + ", ".join(needed) if needed else "nothing to fetch")
        return 1 if needed else 0

    def sources(self) -> Iterator[tuple[str, Callable, Callable, tuple]]:
        """Every source as (name, fetch, status, the arguments of both)."""
        yield "spec2nii", self.spec2nii, self.spec2nii_status, (self.dest / "spec2nii_test_data",)
        for name, (record, keys) in self.ZENODO.items():
            more = self.ZENODO_ALL.get(name, ()) if self.everything else ()
            yield name, self.zenodo, self.zenodo_status, (
                self.dest / name, record, None if keys is None else keys + more)
        dataverse = self.DATAVERSE_ALL if self.everything else {}
        for name, (server, doi, wanted) in dataverse.items():
            yield name, self.dataverse, self.dataverse_status, (
                self.dest / name, server, doi, wanted)
        for name, (url, paths) in self.REPOSITORIES.items():
            yield name, self.repository, self.repository_status, (self.dest / name, url, paths)
        files: dict[str, dict[str, str]] = {}  # folder: {relative path: URL}
        for group in (self.FILES, self.FILES_ALL) if self.everything else (self.FILES,):
            for name, (base, names) in group.items():
                files[name] = files.get(name, {}) | {p: f"{base}/{n}" for p, n in names.items()}
        for name, urls in files.items():
            yield name, self.files, self.files_status, (self.dest / name, urls)
        for name, (url, members) in self.CONTAINERS.items():
            yield name, self.container, self.container_status, (self.dest / name, url, members)
        for name, url in self.ARCHIVES.items():
            yield name, self.archive, self.archive_status, (self.dest / name, url)
        yield "nema_wg16", self.nema, self.nema_status, (self.dest / "nema_wg16",)
        groups = (self.ZIP_MEMBERS, self.ZIP_MEMBERS_ALL) if self.everything else (
            self.ZIP_MEMBERS,)
        for group in groups:
            for name, (record, archive, members) in group.items():
                url = f"https://zenodo.org/api/records/{record}/files/{archive}/content"
                yield name, self.zip_members, self.zip_members_status, (
                    self.dest / name, url, members)
        for name, (url, members) in self.URL_ZIP_MEMBERS.items():
            yield name, self.zip_members, self.zip_members_status, (self.dest / name, url, members)
        yield "mrd", self.mrd, self.mrd_status, (self.dest / "mrd",)
        yield "rnmrtk", self.rnmrtk, self.rnmrtk_status, (self.dest / "rnmrtk",)

    def _step(self, name: str, fetch, dest: Path, *args) -> None:
        """One source, fetched into ``dest``; one that fails is set aside whole as ``dest``.part,
        so that no test sees part of it, and the next run resumes it from there."""
        aside = dest.with_name(dest.name + ".part")
        if aside.is_dir() and not dest.exists():
            aside.rename(dest)
        try:
            fetch(dest, *args)
        except (OSError, subprocess.CalledProcessError, zipfile.BadZipFile) as e:
            print(f"{name}: failed ({e})")
            self.failed.append(name)
            if dest.exists():
                shutil.rmtree(aside, ignore_errors=True)
                dest.rename(aside)

    def marker(self, dest: Path, name: str | None = None) -> dict | None:
        """The record in ``dest`` (the marker, or the file ``name``); None when there is none."""
        try:
            return json.loads((dest / (name or self.MARKER)).read_text())
        except (OSError, ValueError):
            return None

    def progress(self, dest: Path) -> dict:
        """What ``dest`` holds by its records: an unfinished fetch's record before the marker."""
        return self.marker(dest, self.PENDING) or self.marker(dest) or {}

    def unmarked(self, dest: Path) -> bool:
        """A folder made before markers existed: it holds neither record."""
        return dest.is_dir() and not any((dest / n).exists() for n in (self.MARKER, self.PENDING))

    def mark(self, dest: Path, record: dict, complete: bool = False) -> None:
        """Writes ``record`` as the record of an unfinished fetch (a marker from before is
        removed); with ``complete`` it becomes the marker, the last step of every source."""
        dest.mkdir(parents=True, exist_ok=True)
        partial = dest / (self.PENDING + ".part")
        partial.write_text(json.dumps(record, indent=1) + "\n")
        partial.replace(dest / self.PENDING)
        if complete:
            (dest / self.PENDING).replace(dest / self.MARKER)
        else:
            (dest / self.MARKER).unlink(missing_ok=True)

    @staticmethod
    def git(dest: Path, *args: str) -> str | None:
        """The output of a read-only git command in the clone ``dest`` itself (None when it fails
        or ``dest`` is no clone); it writes no index refresh."""
        if not (dest / ".git").is_dir():
            return None
        result = subprocess.run(["git", "--no-optional-locks", "--git-dir=.git", *args],
                                cwd=dest, capture_output=True, text=True)
        return result.stdout.strip() if result.returncode == 0 else None

    def clone_state(self, dest: Path) -> str | None:
        """What keeps the clone in ``dest`` from having its pinned commit checked out; None when
        nothing does."""
        if not dest.exists():
            return "missing"
        head = self.git(dest, "rev-parse", "--verify", "--quiet", "HEAD")
        if head is None:
            return "incomplete (nothing checked out)"
        pin = self.COMMITS.get(dest.name, "HEAD")
        if pin not in ("HEAD", head):
            return f"stale pin (at {head[:12]}, pinned {pin[:12]})"
        return None

    def changed(self, dest: Path) -> bool:
        """Whether tracked files of the clone in ``dest`` differ from its HEAD in content (file
        modes aside, which copies of the data need not keep)."""
        status = self.git(dest, "-c", "core.fileMode=false", "status", "--porcelain=v2",
                          "--untracked-files=no")
        entries = [line.split(" ") for line in (status or "").splitlines()]
        return any(e[0] != "1" or e[1][1] != "." or e[6] != e[7] for e in entries)

    def checkout_problem(self, dest: Path, patterns: list[str] | None) -> str | None:
        """What keeps a clone from before markers from counting as fetched: changes to tracked
        files, or sparse-checkout patterns other than ``patterns`` (None: the whole tree)."""
        if self.changed(dest):
            return "local changes"
        listed = self.git(dest, "sparse-checkout", "list")
        if (None if listed is None else listed.splitlines()) != patterns:
            return "other sparse-checkout patterns"
        return None

    def clone(self, dest: Path, url: str, options: tuple[str, ...] = (), env=None) -> None:
        """Fetches the one commit of a repository the records were made from (COMMITS; the head
        of a repository not listed there) without checking it out, into a new clone or an
        existing one; a clone with changes to tracked files is left as it is."""
        if self.changed(dest):
            raise OSError(f"{dest.name} has local changes; left as it is")
        commit = self.COMMITS.get(dest.name, "HEAD")
        dest.mkdir(parents=True, exist_ok=True)
        for command in (["init", "--quiet"], ["config", "remote.origin.url", url],
                        ["fetch", "--quiet", "--depth", "1", *options, "origin", commit]):
            subprocess.run(["git", *command], cwd=dest, check=True, env=env)

    def repository_status(self, dest: Path, url: str, paths: list[str] | None) -> tuple[bool, str]:
        """Whether ``repository`` would fetch, and why."""
        state = self.clone_state(dest)
        if state is not None:
            return True, state
        record = {"url": url, "commit": self.COMMITS.get(dest.name, "HEAD"), "paths": paths}
        if self.marker(dest) == record:
            return False, self.COMPLETE
        if not self.unmarked(dest):
            return True, "incomplete (marked for another URL or paths, or the last fetch failed)"
        problem = self.checkout_problem(dest, paths)
        zips = [] if paths is None else [z for z in dest.rglob("*.zip")
                                         if ".git" not in z.relative_to(dest).parts]
        if problem is None and not all(z.with_suffix("").is_dir() for z in zips):
            problem = "a zip not unpacked"
        return (True, f"no marker; {problem}") if problem else (False, self.VERIFIED)

    def repository(self, dest: Path, url: str, paths: list[str] | None) -> None:
        """Shallow clone of the pinned commit; with ``paths`` only those are checked out and the
        zips among them unpacked. A clone left unfinished, at another commit or with other
        paths is fetched again in place."""
        fetch, state = self.repository_status(dest, url, paths)
        record = {"url": url, "commit": self.COMMITS.get(dest.name, "HEAD"), "paths": paths}
        if not fetch:
            if state == self.VERIFIED:
                self.mark(dest, record, complete=True)
            print(f"{dest.name} already present")
            return
        self.mark(dest, record)
        self.clone(dest, url, () if paths is None else ("--filter=blob:none",))
        sparse = ["disable"] if paths is None else ["set", "--no-cone", *paths]
        subprocess.run(["git", "sparse-checkout", *sparse], cwd=dest, check=True)
        subprocess.run(["git", "checkout", "--quiet", "FETCH_HEAD"], cwd=dest, check=True)
        if paths is not None:
            for archive in sorted(dest.rglob("*.zip")):
                self.unpack(archive, again=True)
        self.mark(dest, record, complete=True)

    @staticmethod
    def unpack(archive: Path, again: bool) -> None:
        """Unpacks a zip into the folder of its stem beside it, through a .part folder so that a
        cut unpacking leaves nothing under that name; an unpacked folder is kept unless
        ``again``."""
        folder = archive.with_suffix("")
        if folder.is_dir() and not again:
            return
        partial = folder.with_name(folder.name + ".part")
        shutil.rmtree(partial, ignore_errors=True)
        shutil.unpack_archive(archive, partial)
        if folder.is_dir():
            shutil.rmtree(folder)
        partial.rename(folder)

    def files_todo(self, dest: Path, urls: dict[str, str]) -> list[str]:
        """The paths of ``urls`` not yet fetched from their URL; in a folder from before markers
        a non-empty file counts as fetched."""
        if self.unmarked(dest):
            return [p for p in urls if not (dest / p).is_file() or not (dest / p).stat().st_size]
        known = self.progress(dest).get("files", {})
        return [p for p, url in urls.items() if known.get(p) != url or not (dest / p).is_file()]

    def files_status(self, dest: Path, urls: dict[str, str]) -> tuple[bool, str]:
        """Whether ``files`` would fetch, and why."""
        if not dest.exists():
            return True, "missing"
        todo = self.files_todo(dest, urls)
        if todo:
            more = ", ..." if len(todo) > 3 else ""
            return True, f"{len(todo)} of {len(urls)} files to fetch ({', '.join(todo[:3])}{more})"
        if self.unmarked(dest):
            return False, self.VERIFIED
        if (dest / self.MARKER).exists():
            return False, self.COMPLETE
        return False, "every file fetched; the next run writes the marker"

    def files(self, dest: Path, urls: dict[str, str]) -> None:
        """Download single files (relative path: URL) to .part names, renamed once complete,
        skipping those already fetched from the same URL; gateways are retried with a pause."""
        todo = self.files_todo(dest, urls)
        fetched = {} if self.unmarked(dest) else dict(self.progress(dest).get("files", {}))
        fetched |= {p: url for p, url in urls.items() if p not in todo}
        if not todo:
            if self.marker(dest) != {"files": fetched}:
                self.mark(dest, {"files": fetched}, complete=True)
            print(f"{dest.name}: {len(urls)} files")
            return
        self.mark(dest, {"files": fetched})
        for relative in todo:
            url, target = urls[relative], dest / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            partial = target.with_name(target.name + ".part")
            for attempt in range(1, self.retries + 1):
                try:
                    print(f"downloading {dest.name}/{relative}")
                    urllib.request.urlretrieve(url, partial)
                    partial.replace(target)
                    break
                except OSError as e:
                    print(f"  failed ({e}), attempt {attempt}/{self.retries}")
                    time.sleep(min(10 * attempt, 60))
            else:
                raise OSError(f"could not fetch {url}")
            fetched[relative] = url
            self.mark(dest, {"files": fetched})
            time.sleep(0.5)  # the gateways rate-limit bursts
        self.mark(dest, {"files": fetched}, complete=True)
        print(f"{dest.name}: {len(urls)} files")

    def archive_done(self, dest: Path, urls: list[str]) -> list[str]:
        """The archives of ``urls`` already unpacked into ``dest``: all of them for a non-empty
        folder from before markers."""
        if self.unmarked(dest):
            return list(urls) if any(dest.iterdir()) else []
        return [url for url in self.progress(dest).get("urls", []) if url in urls]

    def archive_status(self, dest: Path, urls: str | tuple[str, ...]) -> tuple[bool, str]:
        """Whether ``archive`` would fetch, and why."""
        urls = [urls] if isinstance(urls, str) else list(urls)
        if not dest.exists():
            return True, "missing"
        todo = len(urls) - len(self.archive_done(dest, urls))
        if todo:
            return True, f"{todo} of {len(urls)} archives to fetch"
        if self.unmarked(dest):
            return False, self.VERIFIED
        if (dest / self.MARKER).exists():
            return False, self.COMPLETE
        return False, "every archive unpacked; the next run writes the marker"

    def archive(self, dest: Path, urls: str | tuple[str, ...]) -> None:
        """Download one or more archives (zip, or .tar.gz by URL) and unpack them into ``dest``,
        once each."""
        urls = [urls] if isinstance(urls, str) else list(urls)
        done = self.archive_done(dest, urls)
        if len(done) == len(urls):
            if not (dest / self.MARKER).exists():
                self.mark(dest, {"urls": done}, complete=True)
            print(f"{dest.name} already present")
            return
        self.mark(dest, {"urls": done})
        for url in urls:
            if url in done:
                continue
            partial = dest.with_name(dest.name + ".archive.part")
            print(f"downloading {url}")
            if "cancerimagingarchive.net" in url:
                socket.setdefaulttimeout(self.TCIA_TIMEOUT)
            try:
                urllib.request.urlretrieve(url, partial)
            finally:
                socket.setdefaulttimeout(self.TIMEOUT)
            shutil.unpack_archive(partial, dest, "gztar" if ".tar.gz" in url else "zip")
            partial.unlink()
            done.append(url)
            self.mark(dest, {"urls": done})
        self.mark(dest, {"urls": done}, complete=True)
        print(f"{dest.name} unpacked")

    def rnmrtk_status(self, dest: Path) -> tuple[bool, str]:
        """Whether ``rnmrtk`` would write files, and how many."""
        missing = [n for n in self.RNMRTK_SOURCES if not (dest / f"{n}.sec").is_file()]
        if missing:
            return True, f"{len(missing)} of {len(self.RNMRTK_SOURCES)} files to write"
        return False, self.COMPLETE

    def rnmrtk(self, dest: Path) -> None:
        """RNMRTK files (.sec + .par) written by nmrglue's converter from nmrglue's Bruker
        samples (no public RNMRTK files exist); files already present are skipped."""
        import nmrglue as ng

        dest.mkdir(parents=True, exist_ok=True)
        for name in self.RNMRTK_SOURCES:
            target = dest / f"{name}.sec"
            if target.is_file():
                continue
            dic, data = ng.bruker.read(str(self.dest / "nmrglue" / name))
            converter = ng.convert.converter()
            converter.from_bruker(dic, data, ng.bruker.guess_udic(dic, data))
            ng.rnmrtk.write(str(target), *converter.to_rnmrtk(), overwrite=True)
        print(f"RNMRTK conversions in {dest}")

    def mrd_jobs(self, dest: Path) -> list[tuple[str, list[str], Path | None]]:
        """The MRD files to write: (name, arguments of the MRD tools, the file it is made from)."""
        jobs = [
            (name, ["-m", "mrd.tools.ismrmrd_to_mrd", "-d", str(self.dest / source), "-o"],
             self.dest / source)
            for name, source in self.MRD_CONVERSIONS.items()
        ]
        phantom = ["-m", "mrd.tools.phantom", "-c", "4", "-m", "32", "-r", "2", "-s", "2",
                   "-n", "0", "-C", "-K", "-o"]
        jobs += [
            ("phantom.mrd", phantom, None),
            ("phantom_recon.mrd", ["-m", "mrd.tools.stream_recon", "-i", str(dest / "phantom.mrd"),
                                   "-o"], dest / "phantom.mrd"),
            ("haste.mrd", ["-m", "mrd.tools.seq_to_mrd", "-i", str(dest / "haste.seq"), "-o"],
             dest / "haste.seq"),
        ]
        jobs += [
            (f"{stem}.ndjson", ["-c", self.MRD_NDJSON, str(dest / f"{stem}.mrd")],
             dest / f"{stem}.mrd")
            for stem in ("phantom", "phantom_recon", "haste")
        ]
        jobs.append(("simple_gre_noise_covariance.mrd",
                     ["-c", self.MRD_NOISE, str(dest / "simple_gre.mrd")], dest / "simple_gre.mrd"))
        return jobs

    def mrd_status(self, dest: Path) -> tuple[bool, str]:
        """Whether ``mrd`` would write files, and how many."""
        jobs = self.mrd_jobs(dest)
        missing = [name for name, _, _ in jobs if not (dest / name).is_file()]
        if missing:
            return True, f"{len(missing)} of {len(jobs)} files to write"
        return False, self.COMPLETE

    def mrd(self, dest: Path) -> None:
        """MRD files written by the MRD project's tools: conversions of fetched ISMRMRD files,
        a phantom (noise scans, trajectories) with its reconstruction, a Pulseq file, NDJSON
        copies and a noise covariance; files already present are skipped. The tools write
        groups in set order, which varies with Python's string hashing: a fixed hash seed makes
        every run write the same file."""
        python = ["uv", "run", "--no-project", "--quiet", "--with", self.MRD_PYTHON, "python"]
        env = dict(os.environ, PYTHONHASHSEED="0")
        dest.mkdir(parents=True, exist_ok=True)
        for name, args, source in self.mrd_jobs(dest):
            target = dest / name
            if target.is_file():
                continue
            if source is not None and not source.is_file():
                print(f"mrd/{name}: {source.name} not fetched, skipped")
                continue
            partial = target.with_name(name + ".part")
            print(f"writing mrd/{name}")
            subprocess.run(python + args + [str(partial)], check=True, env=env)
            partial.replace(target)
        print(f"MRD streams in {dest}")

    def zip_members_status(self, dest: Path, url: str, members: dict[str, str]) -> tuple[bool, str]:
        """Whether ``zip_members`` would extract members, and how many."""
        missing = [t for t in members if not (dest / t).is_file()]
        if missing:
            return True, f"{len(missing)} of {len(members)} members to extract"
        return False, self.COMPLETE

    def zip_members(self, dest: Path, url: str, members: dict[str, str]) -> None:
        """Extract single members of a zip archive without downloading the archive: the central
        directory and the members are read through HTTP range requests."""
        missing = {t: m for t, m in members.items() if not (dest / t).is_file()}
        if not missing:
            print(f"{dest.name}: {len(members)} files")
            return
        with zipfile.ZipFile(io.BufferedReader(RangeFile(url), buffer_size=1 << 20)) as zf:
            for target, member in missing.items():
                path = dest / target
                path.parent.mkdir(parents=True, exist_ok=True)
                partial = path.with_name(path.name + ".part")
                print(f"extracting {dest.name}/{target}")
                with zf.open(member) as source, open(partial, "wb") as out:
                    shutil.copyfileobj(source, out, 1 << 20)
                partial.replace(path)
        print(f"{dest.name}: {len(members)} files")

    def container_status(self, dest: Path, url: str, members: dict[str, str]
                         ) -> tuple[bool, str]:
        """Whether ``container`` would fetch, and why."""
        marker = self.marker(dest) or {}
        files = marker.get("files", {})
        present = all((dest / t).is_file() and (dest / t).stat().st_size == files[t]["size"]
                      for t in members if t in files)
        if marker.get("container") == url and set(files) == set(members) and present:
            return False, self.COMPLETE
        return True, ("incomplete or not marked (the next run compares the files with the "
                      "listing's sizes and CRC-32s)")

    def container(self, dest: Path, url: str, members: dict[str, str]) -> None:
        """Download members of a zip in an InvenioRDM record one by one, as the record's container
        serves them (no Content-Length: a cut transfer ends without an error), each kept only once
        its size and CRC-32 equal the container listing's, else fetched again; a file present but
        not marked is checked the same way."""
        if self.container_status(dest, url, members)[1] == self.COMPLETE:
            print(f"{dest.name}: {len(members)} files")
            return
        with urllib.request.urlopen(url) as resp:
            listing = {e["key"]: e for e in json.load(resp)["entries"]}
        marked = {"container": url, "files": {}}
        self.mark(dest, marked)
        for target, member in members.items():
            entry, path = listing[member], dest / target
            stated = {"size": entry["size"], "crc": entry["crc"]}
            if not (path.is_file() and self.crc_matches(path, stated)):
                path.parent.mkdir(parents=True, exist_ok=True)
                partial = path.with_name(path.name + ".part")
                for attempt in range(1, self.retries + 1):
                    print(f"downloading {dest.name}/{target}")
                    urllib.request.urlretrieve(entry["links"]["content"], partial)
                    if self.crc_matches(partial, stated):
                        break
                    print(f"  size or CRC-32 differs from the listing's, attempt {attempt}/"
                          f"{self.retries}")
                    time.sleep(min(10 * attempt, 60))
                else:
                    partial.unlink()
                    raise OSError(f"{target}: size or CRC-32 differs from the listing's")
                partial.replace(path)
            marked["files"][target] = stated
            self.mark(dest, marked)
        self.mark(dest, marked, complete=True)
        print(f"{dest.name}: {len(members)} files")

    @staticmethod
    def crc_matches(path: Path, stated: dict) -> bool:
        """``path`` has the ``stated`` size and CRC-32."""
        if path.stat().st_size != stated["size"]:
            return False
        crc = 0
        with open(path, "rb") as f:
            while chunk := f.read(1 << 20):
                crc = zlib.crc32(chunk, crc)
        return crc == stated["crc"]

    def nema_local(self, dest: Path) -> dict[str, str]:
        """The selected NEMA files present in ``dest`` and not empty, by their URLs."""
        urls = {}
        for folder, prefix in self.NEMA_FILES.items():
            local = urllib.parse.unquote(folder)
            for path in sorted((dest / local).glob(f"{prefix or ''}*")):
                if path.is_file() and path.stat().st_size and not path.name.startswith(".") \
                        and path.suffix != ".part":
                    urls[f"{local}/{path.name}"] = f"{self.NEMA}/{folder}/{path.name}"
        return urls

    def nema_status(self, dest: Path) -> tuple[bool, str]:
        """Whether ``nema`` would fetch, and why."""
        if not dest.exists():
            return True, "missing"
        marker = self.marker(dest)
        if marker is not None and self.nema_covers(marker["files"]) \
                and all((dest / p).is_file() for p in marker["files"]):
            return False, self.COMPLETE
        if not self.unmarked(dest):
            return True, "incomplete (another folder selected, or the last fetch failed)"
        if self.nema_covers(self.nema_local(dest)):
            return False, self.VERIFIED
        return True, "no marker; a folder holds no file"

    def nema_covers(self, paths) -> bool:
        """Whether ``paths`` hold a file of every selected NEMA folder."""
        return all(any(p.startswith(urllib.parse.unquote(f) + "/") for p in paths)
                   for f in self.NEMA_FILES)

    def nema(self, dest: Path) -> None:
        """Download the selected files of the NEMA FTP folders (once: the marker lists them),
        skipping those already present."""
        fetch, state = self.nema_status(dest)
        if not fetch:
            if state == self.VERIFIED:
                self.mark(dest, {"files": self.nema_local(dest)}, complete=True)
            print(f"{dest.name} already present")
            return
        urls = {}
        for folder, prefix in self.NEMA_FILES.items():
            with urllib.request.urlopen(f"{self.NEMA}/{folder}/") as resp:
                names = [line.split()[-1] for line in resp.read().decode().splitlines() if line]
            local = urllib.parse.unquote(folder)
            urls |= {f"{local}/{name}": f"{self.NEMA}/{folder}/{name}" for name in names
                     if not prefix or name.startswith(prefix)}
        self.files(dest, urls)
        print(f"NEMA spectroscopy DICOM in {dest}")

    def spec2nii_subset(self, dest: Path) -> list[str] | None:
        """The sparse-checkout patterns of the subset; None for the whole tree: with --all, or
        when a clone has the whole tree checked out already."""
        whole = self.git(dest, "rev-parse", "--verify", "--quiet", "HEAD") is not None \
            and self.git(dest, "sparse-checkout", "list") is None
        return None if self.everything or whole else [f"/{p}" for p in self.SUBSET]

    def spec2nii_status(self, dest: Path) -> tuple[bool, str]:
        """Whether ``spec2nii`` would fetch, and why."""
        state = self.clone_state(dest)
        if state is not None:
            return True, state
        subset = self.spec2nii_subset(dest)
        marker = self.marker(dest) or {}
        if marker.get("commit") == self.COMMITS.get(dest.name, "HEAD") \
                and marker.get("subset", ()) in (None, subset):
            return False, self.COMPLETE
        if not self.unmarked(dest):
            return True, "incomplete (another subset, or the last fetch did not finish)"
        problem = self.checkout_problem(dest, subset)
        if problem is None and self.lfs_pointers(dest):
            problem = "LFS objects not pulled"
        return (True, f"no marker; {problem}") if problem else (False, self.VERIFIED)

    def lfs_pointers(self, dest: Path) -> bool:
        """Whether a checked-out file of the clone in ``dest`` is still an LFS pointer (read from
        the files: git-lfs itself writes into .git)."""
        for name in (self.git(dest, "ls-files", "-z") or "").split("\0"):
            path = dest / name
            if name and path.is_file() and path.stat().st_size < 1024 \
                    and path.read_bytes().startswith(b"version https://git-lfs"):
                return True
        return False

    def spec2nii(self, dest: Path) -> None:
        """Clone the LFS pointers once, then pull the objects, waiting out the rate limit. A
        fresh clone of the subset checks out the subset's files only, so that no file is left
        as a pointer; with --all (or a clone that has it already) the whole tree is checked
        out."""
        fetch, state = self.spec2nii_status(dest)
        subset = self.spec2nii_subset(dest)
        record = {"url": self.SPEC2NII_URL, "commit": self.COMMITS.get(dest.name, "HEAD"),
                  "subset": subset}
        if not fetch:
            if state == self.VERIFIED:
                self.mark(dest, record, complete=True)
            print(f"spec2nii test data already present in {dest}")
            return
        env = {**os.environ, "GIT_LFS_SKIP_SMUDGE": "1"}
        sparse = ["git", "sparse-checkout"] + (
            ["disable"] if subset is None else ["set", "--no-cone", *subset])
        self.mark(dest, record)
        if self.clone_state(dest) is not None:
            print(f"cloning {self.SPEC2NII_URL} (pointers only)")
            self.clone(dest, self.SPEC2NII_URL, env=env)
            if subset is not None:
                subprocess.run(sparse, cwd=dest, check=True, env=env)
            subprocess.run(["git", "checkout", "--quiet", "FETCH_HEAD"], cwd=dest, check=True,
                           env=env)
        subprocess.run(sparse, cwd=dest, check=True, env=env)
        cmd = ["git", "lfs", "pull"]
        if subset is not None:
            cmd += ["--include", ",".join(self.SUBSET)]
        for attempt in range(1, self.retries + 1):
            print(f"git lfs pull (attempt {attempt}/{self.retries})")
            if subprocess.run(cmd, cwd=dest, env=env).returncode == 0:
                break
            pause = min(60 * attempt, 300)
            print(f"LFS pull failed (rate limit?), waiting {pause}s")
            time.sleep(pause)
        else:
            raise OSError("LFS pull kept failing; rerun later, downloads resume where they stopped")
        left = subprocess.run(
            ["git", "lfs", "ls-files"], cwd=dest, capture_output=True, text=True
        ).stdout.count(" - ")
        self.mark(dest, record, complete=True)
        print(f"spec2nii test data in {dest}; {left} objects still pointers")

    @staticmethod
    def matches(path: Path, stated: dict, checksum: bool) -> bool:
        """``path`` has the ``stated`` size and, with ``checksum``, the stated checksum (in
        Zenodo's form, algorithm:digest)."""
        if path.stat().st_size != stated["size"]:
            return False
        if not checksum:
            return True
        algorithm, _, digest = stated["checksum"].partition(":")
        with open(path, "rb") as f:
            return hashlib.file_digest(f, algorithm).hexdigest() == digest

    def zenodo_status(self, dest: Path, record: str, keys: tuple[str, ...] | None
                      ) -> tuple[bool, str]:
        """Whether ``zenodo`` would fetch, and why; a folder from before markers can only be
        compared with the record online, which the next run does (metadata only)."""
        if not dest.exists():
            return True, "missing"
        marker = self.marker(dest) or {}
        files = marker.get("files", {})
        wanted = all(k in files for k in keys) if keys is not None else (
            marker.get("all") or not self.everything)
        present = all((dest / k).is_file() and (dest / k).stat().st_size == f["size"]
                      and (not k.endswith(".zip") or (dest / k).with_suffix("").is_dir())
                      for k, f in files.items())
        if marker.get("record") == record and wanted and present:
            return False, self.COMPLETE
        if not self.unmarked(dest):
            return True, "incomplete (other files marked, or the last fetch did not finish)"
        missing = [k for k in keys or () if not (dest / k).is_file()]
        if missing:
            return True, f"no marker; {', '.join(missing)} missing"
        return False, ("present, no marker yet (the next run compares the files with the "
                       "record's sizes and MD5 checksums, metadata only)")

    def zenodo(self, dest: Path, record: str, keys: tuple[str, ...] | None) -> None:
        """Download the named files of a Zenodo record (all of them up to the size limit when
        ``keys`` is None) to .part names, renamed once size and checksum equal the record's;
        zip archives are unpacked. A file present but not marked is checked the same way (one
        over MD5_LIMIT by its size only)."""
        _, state = self.zenodo_status(dest, record, keys)
        if state == self.COMPLETE:
            print(f"Zenodo record {record} in {dest}")
            return
        with urllib.request.urlopen(f"https://zenodo.org/api/records/{record}") as resp:
            entries = json.load(resp)["files"]
        progress = {} if self.unmarked(dest) else self.progress(dest)
        known = progress.get("files", {}) if progress.get("record") == record else {}
        marked = {"record": record, "all": self.everything, "files": dict(known)}
        self.mark(dest, marked)
        for entry in entries:
            if keys is None:
                if not self.everything and entry["size"] > self.ZENODO_SMALL_LIMIT:
                    continue
            elif entry["key"] not in keys:
                continue
            key, target = entry["key"], dest / entry["key"]
            stated = {"size": entry["size"], "checksum": entry["checksum"]}
            checksum = known.get(key) != stated
            if checksum and target.is_file() and stated["size"] > self.MD5_LIMIT:
                print(f"{key}: over {self.MD5_LIMIT / 1e9:.0f} GB, compared by its size only")
                checksum = False
            fresh = not (target.is_file() and self.matches(target, stated, checksum))
            if fresh:
                print(f"downloading {key} ({entry['size'] / 1e6:.1f} MB)")
                partial = target.with_name(target.name + ".part")
                urllib.request.urlretrieve(entry["links"]["self"], partial)
                if not self.matches(partial, stated, True):
                    partial.unlink()
                    raise OSError(f"{key}: size or checksum differs from the record's")
                partial.replace(target)
            if target.suffix == ".zip":
                self.unpack(target, again=fresh)
            marked["files"][key] = stated
            self.mark(dest, marked)
        self.mark(dest, marked, complete=True)
        print(f"Zenodo record {record} in {dest}")

    def dataverse_status(self, dest: Path, server: str, doi: str, wanted: tuple[str, ...]
                         ) -> tuple[bool, str]:
        """Whether ``dataverse`` would fetch, and why."""
        if not dest.exists():
            return True, "missing"
        marker = self.marker(dest) or {}
        files = marker.get("files", {})
        present = all((dest / k).is_file() and (dest / k).stat().st_size == f["size"]
                      for k, f in files.items())
        if marker.get("dataset") == doi and marker.get("wanted") == list(wanted) and files \
                and present:
            return False, self.COMPLETE
        return True, ("incomplete or not marked (the next run compares the files with the "
                      "dataset's sizes and MD5 checksums)")

    def dataverse(self, dest: Path, server: str, doi: str, wanted: tuple[str, ...]) -> None:
        """Download the files of a Dataverse dataset whose path starts with one of ``wanted``
        to .part names, renamed once size and MD5 equal the dataset's; a file present but not
        marked is checked the same way."""
        _, state = self.dataverse_status(dest, server, doi, wanted)
        if state == self.COMPLETE:
            print(f"Dataverse dataset {doi} in {dest}")
            return
        with urllib.request.urlopen(
                f"{server}/api/datasets/:persistentId/?persistentId={doi}") as resp:
            entries = json.load(resp)["data"]["latestVersion"]["files"]
        progress = {} if self.unmarked(dest) else self.progress(dest)
        known = progress.get("files", {}) if progress.get("dataset") == doi else {}
        marked = {"dataset": doi, "wanted": list(wanted), "files": dict(known)}
        self.mark(dest, marked)
        for entry in entries:
            data = entry["dataFile"]
            key = "/".join(filter(None, (entry.get("directoryLabel"), data["filename"])))
            if not key.startswith(wanted):
                continue
            target = dest / key
            stated = {"size": data["filesize"], "checksum": f"md5:{data['md5']}"}
            if not (target.is_file() and self.matches(target, stated, known.get(key) != stated)):
                print(f"downloading {key} ({stated['size'] / 1e6:.1f} MB)")
                target.parent.mkdir(parents=True, exist_ok=True)
                partial = target.with_name(target.name + ".part")
                urllib.request.urlretrieve(f"{server}/api/access/datafile/{data['id']}", partial)
                if not self.matches(partial, stated, True):
                    partial.unlink()
                    raise OSError(f"{key}: size or checksum differs from the dataset's")
                partial.replace(target)
            marked["files"][key] = stated
            self.mark(dest, marked)
        self.mark(dest, marked, complete=True)
        print(f"Dataverse dataset {doi} in {dest}")


#**************************************************************************************************#
#                                            RangeFile                                             #
#**************************************************************************************************#
#                                                                                                  #
# A remote file as a seekable read-only stream; every read is one HTTP range request.              #
#                                                                                                  #
#**************************************************************************************************#
class RangeFile(io.RawIOBase):
    def __init__(self, url: str):
        with urllib.request.urlopen(urllib.request.Request(url, method="HEAD")) as response:
            self.size = int(response.headers["Content-Length"])
            self.url = response.url
        self.position = 0

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.position

    def seek(self, offset: int, whence: int = 0) -> int:
        base = {0: 0, 1: self.position, 2: self.size}[whence]
        self.position = base + offset
        return self.position

    def readinto(self, buffer) -> int:
        count = min(len(buffer), self.size - self.position)
        if count <= 0:
            return 0
        span = f"bytes={self.position}-{self.position + count - 1}"
        request = urllib.request.Request(self.url, headers={"Range": span})
        with urllib.request.urlopen(request) as response:
            data = response.read()
        buffer[: len(data)] = data
        self.position += len(data)
        return len(data)


#**************************************************************************************************#
#                                               main                                               #
#**************************************************************************************************#
#                                                                                                  #
# Command line: --all for everything, --dest for another target folder, --check to report what     #
# each source holds without fetching or writing anything.                                          #
#                                                                                                  #
#**************************************************************************************************#
def main() -> int:
    parser = argparse.ArgumentParser(description="Fetch the public test data into tests/data.")
    parser.add_argument("--all", action="store_true", help="fetch everything, not the subset")
    parser.add_argument(
        "--dest", type=Path, default=Path(__file__).resolve().parents[1] / "tests" / "data"
    )
    parser.add_argument("--retries", type=int, default=8)
    parser.add_argument("--check", action="store_true",
                        help="report what each source holds; fetch nothing (no network)")
    args = parser.parse_args()
    fetcher = DataFetcher(args.dest, args.all, args.retries)
    if args.check:
        return fetcher.check()
    fetcher.run()
    return 0


if __name__ == "__main__":
    sys.exit(main())
