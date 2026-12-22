# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Router-score gradients from the expert side, without the expert output.

For one route, the expert output is ``h3 = W2 @ h2`` and the loss sees ``score * h3``.
With ``g`` the gradient of the reduced output, both forms are the same number:

    d_score = <h3, g>                 h3 [D] would have to be recomputed
    d_score = <h2, W2^T @ (score * g)> / score
            = <h2, grad_h2> / score   h2 [F] and grad_h2 [F] are there anyway

Example (2 GPUs, route (t=5, k=1) served by GPU 1):

    GPU 0   publishes score * g in its combine row (5, 1)
    GPU 1   reads the row for its W2 gradient
            writes <h2, grad_h2> into the row's first 4 bytes
    barrier
    GPU 0   reads the 4 bytes and divides by the score
"""

import torch
import triton
import triton.language as tl

from .._environment import num_sms_per_device
from .broadcast_n_reduction import _to_tl_dtype, _triton_broadcast_and_scale

# Stands in for a score of exactly 0: its route gradient would carry no information.
_MIN_SCORE = 2.0**-60


def publish_route_grads(
    grad_output_TD: torch.Tensor,
    scores_TK: torch.Tensor,
    expert_ids_TK: torch.Tensor,
    *,
    out_TKD: torch.Tensor,
) -> torch.Tensor:
    """Write every route's ``score * grad_output`` to ``out_TKD``; return the scores."""
    T, K, D = out_TKD.shape
    scale_TK = torch.where(scores_TK == 0, _MIN_SCORE, scores_TK).to(torch.float32)
    # One token per tile: up to 1,024 elements of D, for its K routes together.
    block_d = min(1 << ((8192 // K).bit_length() - 1), 1024)
    num_ctas = num_sms_per_device() * 32
    _triton_broadcast_and_scale[(num_ctas, 1, 1)](
        grad_output_TD,
        scale_TK,
        expert_ids_TK,
        out_TKD,  # x is only read for dscale, which is off
        out_TKD,
        None,  # dscale_ptr
        None,  # activation_buffer_ptr
        None,  # conditional_execution_ptr
        None,  # x_buffer_ptr
        None,  # x_buffer_offset_ptr
        None,  # x_buffer_condition_ptr
        T,
        K,
        D,
        BLOCK_SIZE_T=1,
        BLOCK_SIZE_D=block_d,
        DTYPE=_to_tl_dtype(grad_output_TD.dtype),
        X_DTYPE=_to_tl_dtype(out_TKD.dtype),
        NUM_CTA=num_ctas,
        X_DX_MAY_ALIAS=False,
        READ_X_FROM_BUFFER=False,
        HAS_EXPERT_IDS=True,
        BLOCK_K=triton.next_power_of_2(K),
    )
    return scale_TK


@triton.jit
def _triton_scatter_score_grads(
    activation_buffer_ptr,
    h2_offset_ptr,
    grad_h2_offset_ptr,
    peer_row_ptrs_ptr,
    num_rows_ptr,
    F: tl.constexpr,
    BLOCK_F: tl.constexpr,
    BLOCK_M: tl.constexpr,
    NUM_CTA: tl.constexpr,
    DTYPE: tl.constexpr,
):
    num_rows = tl.load(num_rows_ptr).to(tl.int64)
    h2_ptr = (activation_buffer_ptr + tl.load(h2_offset_ptr).to(tl.int64)).to(
        tl.pointer_type(DTYPE)
    )
    grad_h2_ptr = (activation_buffer_ptr + tl.load(grad_h2_offset_ptr).to(tl.int64)).to(
        tl.pointer_type(DTYPE)
    )

    num_tiles = tl.cdiv(num_rows, BLOCK_M)
    num_tiles_per_cta = tl.cdiv(num_tiles, NUM_CTA)
    first_tile = tl.program_id(0).to(tl.int64) * num_tiles_per_cta
    for tile in tl.range(first_tile, min(first_tile + num_tiles_per_cta, num_tiles)):
        rows = tile * BLOCK_M + tl.arange(0, BLOCK_M)
        in_range = rows < num_rows
        # Padding rows between experts have no source route: their pointer is 0.
        peer_rows = tl.load(peer_row_ptrs_ptr + rows, mask=in_range, other=0)
        has_route = peer_rows != 0

        dot = tl.zeros((BLOCK_M,), dtype=tl.float32)
        for start_f in tl.range(0, F, BLOCK_F):
            block_f = start_f + tl.arange(0, BLOCK_F)[None, :]
            offsets = rows[:, None] * F + block_f
            mask = has_route[:, None] & (block_f < F)
            h2 = tl.load(h2_ptr + offsets, mask=mask, other=0.0)
            grad_h2 = tl.load(grad_h2_ptr + offsets, mask=mask, other=0.0)
            dot += tl.sum(h2.to(tl.float32) * grad_h2.to(tl.float32), axis=1)
        tl.store(peer_rows.to(tl.pointer_type(tl.float32)), dot, mask=has_route)


def scatter_score_grads(
    *,
    activation_buffer: torch.Tensor,
    h2_offset: torch.Tensor,
    grad_h2_offset: torch.Tensor,
    peer_row_ptrs_M: torch.Tensor,
    num_recv_rows_1: torch.Tensor,
    feature_dim: int,
    dtype: torch.dtype,
) -> None:
    """Write each received row's ``<h2, grad_h2>`` into its source row's first 4 bytes.

    Call it after the W2 gradient GEMM read those rows. Each row has one reader and one
    writer, this GPU, so no barrier is needed in between.
    """
    num_ctas = num_sms_per_device() * 32
    _triton_scatter_score_grads[(num_ctas, 1, 1)](
        activation_buffer,
        h2_offset,
        grad_h2_offset,
        peer_row_ptrs_M,
        num_recv_rows_1,
        F=feature_dim,
        BLOCK_F=min(triton.next_power_of_2(feature_dim), 1024),
        BLOCK_M=8,
        NUM_CTA=num_ctas,
        DTYPE=_to_tl_dtype(dtype),
    )


def read_score_grads(
    published_TKD: torch.Tensor,
    scale_TK: torch.Tensor,
    expert_ids_TK: torch.Tensor,
    *,
    output_dtype: torch.dtype,
) -> torch.Tensor:
    """Turn what ``scatter_score_grads`` wrote into score gradients, after a barrier."""
    dot_TK = published_TKD.view(torch.float32)[:, :, 0]
    return torch.where(expert_ids_TK >= 0, dot_TK / scale_TK, 0.0).to(output_dtype)
