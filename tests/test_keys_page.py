####################################################################################################
#                                        test_keys_page.py                                         #
####################################################################################################
#                                                                                                  #
# Authors: J. P. Merkofer (j.p.merkofer@tue.nl)                                                    #
#                                                                                                  #
# Created: 30/12/26                                                                                #
#                                                                                                  #
# Purpose: The page of the standard keys, docs/keys.md, is what scripts/build_keys.py writes       #
#          from the key table.                                                                     #
#                                                                                                  #
####################################################################################################

#*************#
#   imports   #
#*************#
from __future__ import annotations

import importlib.util
from pathlib import Path

SCRIPT = Path(__file__).parents[1] / "scripts" / "build_keys.py"
_spec = importlib.util.spec_from_file_location("build_keys", SCRIPT)
build_keys = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(build_keys)


def test_keys_page_is_current():
    """A key added to the table or changed in it is on the page: rerun scripts/build_keys.py."""
    page = build_keys.KeysPage()
    assert page.PAGE.read_text(encoding="utf-8") == page.text()


def test_types_in_words():
    kind = build_keys.KeysPage.kind
    assert kind((float,)) == "float"
    assert kind((list, float)) == "list of float"
    assert kind(((float, int),)) == "float or int"
    assert kind((list, list, (float, int))) == "list of list of float or int"
    assert kind((list,)) == "list"
