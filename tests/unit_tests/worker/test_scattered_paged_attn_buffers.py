# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Decode block buffers without contiguous PA: every entry is checked against the definition, element by element."""

from types import SimpleNamespace

import pytest
import torch

from vllm_gaudi.v1.worker.hpu_model_runner import HPUModelRunner


@pytest.mark.parametrize("force_non_contiguous", [False, True])
@pytest.mark.parametrize("tables,slots", [
    ([[5, 9, 2], [7], [4, 4]], [130, 0, 127, 11]),
    ([[3, 8]] * 4 + [[3, 8, 1]], [255, 128, 129, 200, 0, 0]),
    ([[], [6, 7], []], [3, 4, 5]),
    ([], [0]),
])
def test_scattered_buffers(tables, slots, force_non_contiguous):
    block_size, bucket, pad_block = 128, 16, 99
    runner = SimpleNamespace(attn_block_size=block_size,
                             use_contiguous_pa=force_non_contiguous,
                             _PAD_BLOCK_ID=pad_block,
                             model_config=SimpleNamespace(dtype=torch.bfloat16),
                             bucketing_manager=SimpleNamespace(find_decode_bucket=lambda bs, n: (bs, 1, bucket)),
                             get_dp_padding=lambda n: 0)
    out = HPUModelRunner.get_habana_paged_attn_buffers(runner,
                                                       tables, [[s] for s in slots],
                                                       len(slots),
                                                       force_non_contiguous=force_non_contiguous,
                                                       with_block_ends=True)
    want = []
    for row, table in enumerate(tables):
        last = slots[row] % block_size + 1
        for i, block in enumerate(table):
            left = len(table) - 1 - i
            want.append((block, row, block_size if left else last, left * block_size + last))
    want += [(pad_block, -1, 1, 1)] * (bucket - len(want))
    assert [t.dtype for t in out] == [torch.int64, torch.int64, torch.bfloat16, torch.int32]
    assert list(zip(*(t.tolist() for t in out))) == want
