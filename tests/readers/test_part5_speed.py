####################################################################################################
#                                       test_part5_speed.py                                        #
####################################################################################################
#                                                                                                  #
# Authors: J. P. Merkofer (j.p.merkofer@tue.nl)                                                    #
#                                                                                                  #
# Created: 02/12/26                                                                                #
#                                                                                                  #
# Purpose: The vectorised readers give what their per-item loops gave: the MIRA decoder of Philips #
#          .raw files against the decoder that reads one group at a time.                          #
#                                                                                                  #
####################################################################################################


#*************#
#   imports   #
#*************#
from __future__ import annotations

import numpy as np
import pytest

# own
from miox.readers.philips_raw_lab import MiraDecoder

#**************************************************************************************************#
#                                           MIRA decoder                                           #
#**************************************************************************************************#
POWERS = {n: 1 << np.arange(n - 1, -1, -1, dtype=np.int64) for n in range(1, 33)}


def _chunk_by_group(coded: np.ndarray, n: int) -> np.ndarray:
    """The decoder that reads one group of up to 16 values at a time."""
    padded = np.concatenate([coded, np.zeros(-len(coded) % 4 + 4, dtype=np.uint8)])
    bits = np.unpackbits(padded.view("<u4").byteswap().view(np.uint8))
    out = np.zeros(n, dtype=np.int64)
    pos = idx = 0
    while idx < n:
        resolution = int(bits[pos : pos + 5] @ POWERS[5])
        shift = int(bits[pos + 5 : pos + 10] @ POWERS[5])
        pos += 10
        count = min(16, n - idx)
        if resolution:
            values = bits[pos : pos + count * resolution].reshape(count, resolution)
            values = values @ POWERS[resolution]
            negative = values >= 1 << (resolution - 1)
            values = np.where(negative, values - (1 << resolution), values)
            pos += count * resolution
        else:
            values = np.zeros(count, dtype=np.int64)
        out[idx : idx + count] = (values << shift) + (1 << shift >> 1)
        idx += count
    return out


def test_mira_chunks_equal_the_group_loop():
    """Random bytes long enough for any resolution, alone and decoded together."""
    rng = np.random.default_rng(5)
    coded, counts = [], []
    for _ in range(200):
        n = int(rng.integers(0, 100))
        size = -(-n // 16) * (10 + 16 * 31) // 8 + int(rng.integers(0, 9))
        coded.append(rng.integers(0, 256, size, dtype=np.uint8))
        counts.append(n)
    together = MiraDecoder.chunks(coded, counts)
    for c, n, values in zip(coded, counts, together, strict=True):
        expected = _chunk_by_group(c, n)
        assert MiraDecoder.chunk(c, n).tolist() == expected.tolist()
        assert values.tolist() == expected.tolist()


def test_mira_chunk_past_its_bytes():
    """Groups that run past the coded bytes are an error in both decoders."""
    for size in range(0, 16, 4):
        coded = np.full(size, 0xFF, dtype=np.uint8)  # resolution 31 in every group header
        with pytest.raises(ValueError):
            _chunk_by_group(coded, 64)
        with pytest.raises(ValueError):
            MiraDecoder.chunk(coded, 64)
