####################################################################################################
#                                           test_keys.py                                           #
####################################################################################################
#                                                                                                  #
# Authors: J. P. Merkofer (j.p.merkofer@tue.nl)                                                    #
#                                                                                                  #
# Created: 01/10/26                                                                                #
#                                                                                                  #
# Purpose: Key table tests: the standard keys are present with their units.                        #
#                                                                                                  #
####################################################################################################


#*************#
#   imports   #
#*************#

# own
from miox.meta import KeyTable


def test_standard_keys_present():
    keys = KeyTable()
    assert keys.nifti_mrs_version >= (0, 11)
    assert "DIM_COIL" in keys.dim_tags
    for name in ("SpectrometerFrequency", "ResonantNucleus", "EchoTime", "SpectralWidth"):
        assert name in keys
    assert keys["EchoTime"].unit == "s"
    assert keys["SpectrometerFrequency"].origin == "nifti-mrs:required"
