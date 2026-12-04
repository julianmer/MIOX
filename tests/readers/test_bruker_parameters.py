####################################################################################################
#                                    test_bruker_parameters.py                                     #
####################################################################################################
#                                                                                                  #
# Authors: J. P. Merkofer (j.p.merkofer@tue.nl)                                                    #
#                                                                                                  #
# Created: 04/12/26                                                                                #
#                                                                                                  #
# Purpose: ParaVision parameter files parsed by BrukerParameters: each rule of the value syntax on #
#          a written file, and values of the public samples as their files state them.             #
#                                                                                                  #
####################################################################################################


#*************#
#   imports   #
#*************#
from __future__ import annotations

import pytest

# own
import miox
from miox.readers.base import ReaderError
from miox.readers.bruker_parameters import BrukerParameters

BRUKER = "spec2nii_test_data/bruker"
HEAD = "##TITLE=Parameter List, ParaVision 6.0.1\n##JCAMPDX=4.24\n##DATATYPE=Parameter Values\n"


def _read(tmp_path, body: str, head: str = HEAD) -> dict:
    path = tmp_path / "method"
    path.write_text(head + body + "##END=\n")
    return BrukerParameters().read(path)


def _sample(public_data, relative: str) -> dict:
    path = public_data / BRUKER / relative
    if not path.is_file():
        pytest.skip("file not fetched")
    return BrukerParameters().read(path)


def test_header_entries_are_text_and_comments_left_out(tmp_path):
    parameters = _read(tmp_path, "$$ a comment\n##$PVM_EchoTime=21\n$$ @vis= PVM_EchoTime\n")
    assert parameters == {"TITLE": "Parameter List, ParaVision 6.0.1", "JCAMPDX": "4.24",
                          "DATATYPE": "Parameter Values", "PVM_EchoTime": 21}


def test_numbers_and_words(tmp_path):
    parameters = _read(tmp_path, "##$A=21\n##$B=-0.5\n##$C=1e3\n##$D=Yes\n##$E=\n"
                                 "##$F=( 3 )\n1 2 3\n##$G=( 3 )\n1 2.5 3\n##$H=( 2 )\nOn Off\n")
    assert parameters["A"] == 21 and isinstance(parameters["A"], int)
    assert parameters["B"] == -0.5
    assert parameters["C"] == 1000.0 and isinstance(parameters["C"], float)
    assert parameters["D"] == "Yes"
    assert parameters["E"] == ""
    assert parameters["F"] == [1, 2, 3]
    assert parameters["G"] == [1.0, 2.5, 3.0]
    assert parameters["H"] == ["On", "Off"]


def test_array_size_nests_numbers(tmp_path):
    parameters = _read(tmp_path, "##$A=( 2, 3 )\n1 2 3 \n4 5 6\n##$B=( 1 )\n7\n##$C=( 1, 3 )\n"
                                 "6 2 2\n##$D=( 4, 1 )\n0 0 0 0\n##$E=( 2, 2 )\n1 2 3\n")
    assert parameters["A"] == [[1, 2, 3], [4, 5, 6]]
    assert parameters["B"] == 7
    assert parameters["C"] == [[6, 2, 2]]
    assert parameters["D"] == [[0], [0], [0], [0]]
    assert parameters["E"] == [1, 2, 3]  # not the stated count: left as written


def test_strings_keep_brackets_and_read_escapes(tmp_path):
    parameters = _read(tmp_path, "##$A=( 65 )\n<PRESS>\n##$B=( 2, 65 )\n<one> <two words>\n"
                                 "##$C=( 2048 )\n<a\\>b\\<c>\n##$D=( 2048 )\n<\\\nsecond line>\n"
                                 "##$E=( 2048 )\n<wrapped \ntext>\n##$F=( 16 )\n<>\n")
    assert parameters["A"] == "<PRESS>"
    assert parameters["B"] == ["<one>", "<two words>"]
    assert parameters["C"] == "<a>b<c>"
    assert parameters["D"] == "<\nsecond line>"
    assert parameters["E"] == "<wrapped text>"
    assert parameters["F"] == "<>"


def test_structs(tmp_path):
    parameters = _read(tmp_path, "##$A=(<gauss.exc>, 0.5, 90, Yes, 3 4 5, <a, b> <c>)\n"
                                 "##$B=( 2 )\n(6, <FG_ECHO>, <>, 0, 1) (5, <FG_SLICE>, <>, \n"
                                 "1, 2)\n##$C=( 1 )\n(((1 0 0, 0 0 0), 6 2 2), 1, No)\n"
                                 "##$D=( <MRI_Default> , <MRI Default> )\n")
    assert parameters["A"] == ["<gauss.exc>", 0.5, 90, "Yes", [3, 4, 5], ["<a, b>", "<c>"]]
    assert parameters["B"] == [[6, "<FG_ECHO>", "<>", 0, 1], [5, "<FG_SLICE>", "<>", 1, 2]]
    assert parameters["C"] == [[[[1, 0, 0], [0, 0, 0]], [6, 2, 2]], 1, "No"]
    assert parameters["D"] == ["<MRI_Default>", "<MRI Default>"]


def test_repeats_are_written_out(tmp_path):
    parameters = _read(tmp_path, "##$A=( 8 )\n548 500.5 @6*(0)\n##$B=( 4 )\n@4*(0)\n"
                                 "##$C=(<p>, 1, 0 100 @3*(0))\n##$D=( 2, 2 )\n@2*(1) @2*(2)\n")
    assert parameters["A"] == [548.0, 500.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    assert parameters["B"] == [0, 0, 0, 0]
    assert parameters["C"] == ["<p>", 1, [0, 100, 0, 0, 0]]
    assert parameters["D"] == [[1, 1], [2, 2]]


def test_a_value_outside_the_rules_is_kept_as_text(tmp_path):
    parameters = _read(tmp_path, "##$A=( 65 )\n<no end\n##$B=(1, 2\n##$C=3\n")
    assert parameters["A"] == "<no end"
    assert parameters["B"] == "(1, 2"
    assert parameters["C"] == 3


def test_no_parameter_file_is_refused(tmp_path):
    with pytest.raises(ReaderError, match="no ParaVision parameter file"):
        _read(tmp_path, "size 11842\n", head="version https://git-lfs.github.com/spec/v1\n")


def test_method_values_as_the_file_states_them(public_data):
    method = _sample(public_data, "PV-360.3.5/7/method")
    assert method["Method"] == "<User:cl_STELASER_PA_35>"
    assert method["PVM_EchoTime"] == 21
    assert method["AverageList"] == 1
    assert method["SpoilerDuration"] == [[0.9, 0.45]]
    assert method["PVM_VoxArrSize"] == [[6, 2, 2]]
    assert method["PVM_ArrayPhasePerObject"] == [[0], [0], [0], [0]]
    assert method["PVM_ExportHandler"] == [
        ["<BRUKER_PARIMPORT_VOXELGEO>", "<>", "<Voxel Geometry>"],
        ["<BRUKER_PARIMPORT_OVS>", "<>", "<OVS>"],
        ["<BRUKER_PARIMPORT_WATERSUPPRESSION>", "<>", "<Water Suppression>"]]
    assert method["PVM_VoxelGeoCub"] == [
        [[[0.999992119369502, -0.0039700376433565, 1.72254642419883e-16,
           0.0039700376433565, 0.999992119369502, -8.32667268468867e-17,
           -7.0361801982788e-17, -5.69191243228295e-18, 0.999999999999999],
          [-0.275486530222867, 1.30985153528108, -0.656241671926587], [0, 0, 0]],
         [6, 2, 2], ["<+1;first pulse>", "<+2;second pulse>", "<+3;third pulse>"], 0],
        1, 1, 1, 2, 0, "No"]


def test_repeats_inside_an_array_of_a_sample(public_data):
    acqp = _sample(public_data, "PV-360.1.1/12/acqp")
    assert acqp["P"] == [548.0, 500.0, 3026.48377849622, 3026.48377849622, 12384.6153846154] \
        + [0.0] * 59
    assert acqp["L"] == [0] * 32


def test_escaped_characters_of_a_sample(public_data):
    reco = _sample(public_data, "PV-6.0.1/1/pdata/1/reco")
    assert len(reco["RecoStageEdges"]) == 19
    assert reco["RecoStageEdges"][:3] == [["<input>", 0, "<Q->S>"], ["<compute>", 0, "<Q0->CAST0>"],
                                          ["<compute>", 0, "<CAST0->Z0>"]]
    subject = _sample(public_data, "PV-6.0.1/subject")
    assert subject["SUBJECT_study_adj_config"] == ["<MRI_Default>", "<MRI Default>"]


def test_a_study_description_of_one_line_break_states_nothing(public_data):
    # the vendor's DICOM export of this scan (pdata/1/dicom) has no StudyDescription either
    visu = _sample(public_data, "PV-6.0.1/1/pdata/1/visu_pars")
    assert visu["VisuStudyDescription"] == "<\n>"
    for image in miox.load(public_data / BRUKER / "PV-6.0.1/1/pdata/1/2dseq"):
        assert "StudyDescription" not in image.meta
