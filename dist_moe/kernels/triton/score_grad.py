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
    GPU 1   reads the row for W2 DGRAD, which computes grad_h2
            writes <h2, grad_h2> into the row's first 4 bytes
    barrier
    GPU 0   reads the 4 bytes and divides by the score
"""

import torch
import triton
import triton.language as tl

from .._environment import num_sms_per_device
from .broadcast_n_reduction import _to_tl_dtype, broadcast_and_scale

# A route with a smaller score could publish zeros, and its score gradient <h3, g> could
# not be recovered from them. It is published with 2^-60 instead, which adds only
# ~1e-18 * g to the other gradients.
_MIN_SCORE = 2.0**-60


def publish_route_grads(
    grad_output_TD: torch.Tensor,
    scores_TK: torch.Tensor,
    expert_ids_TK: torch.Tensor,
    *,
    out_TKD: torch.Tensor,
) -> torch.Tensor:
    """Write every route's ``scale * grad_output`` to ``out_TKD`` and return ``scale``.

    Args:
        grad_output_TD: Gradient of the reduced output, contiguous, in ``out_TKD``'s
            dtype.
        scores_TK: Router scores, BF16 or float32.
        expert_ids_TK: Global expert IDs. Rows of ``-1`` routes are written as zeros.
        out_TKD: This rank's combine rows, ``[T, K, D]``.

    Returns:
        Float32 ``[T, K]``: each route's score, or ``_MIN_SCORE`` where the score is
        closer to 0 than that. Pass it to ``read_score_grads``, which divides by it.
    """
    # Detached: with create_graph=True, the later division would record a wrong graph.
    scale_TK = scores_TK.detach().to(torch.float32)
    scale_TK = torch.where(scale_TK.abs() < _MIN_SCORE, _MIN_SCORE, scale_TK)
    broadcast_and_scale(
        dy=grad_output_TD,
        scale=scale_TK,
        x=None,
        expert_ids=expert_ids_TK,
        dx=out_TKD,
    )
    return scale_TK


@triton.jit
def _triton_scatter_score_grads(
    activation_buffer_ptr,
    h2_offset_ptr,
    grad_h2_offset_ptr,
    scatter_ptrs_ptr,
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
        rows = tile.to(tl.int64) * BLOCK_M + tl.arange(0, BLOCK_M)
        in_range = rows < num_rows
        # Padding rows between experts have no source route: their pointer is 0.
        peer_rows = tl.load(scatter_ptrs_ptr + rows, mask=in_range, other=0)
        has_route = peer_rows != 0

        dot = tl.zeros((BLOCK_M,), dtype=tl.float32)
        for start_f in tl.range(0, F, BLOCK_F):
            block_f = start_f + tl.arange(0, BLOCK_F)[None, :]
            offsets = rows[:, None] * F + block_f
            mask = has_route[:, None] & (block_f < F)
            h2 = tl.load(h2_ptr + offsets, mask=mask, other=0.0)
            grad_h2 = tl.load(grad_h2_ptr + offsets, mask=mask, other=0.0)
            dot += tl.sum(h2.to(tl.float32) * grad_h2.to(tl.float32), axis=1)

        # The float32 store is aligned: hidden_dim % 64 == 0, so a BF16 row starts at
        # a multiple of 128 bytes.
        tl.store(peer_rows.to(tl.pointer_type(tl.float32)), dot, mask=has_route)


def scatter_score_grads(
    *,
    activation_buffer: torch.Tensor,
    h2_offset: torch.Tensor,
    grad_h2_offset: torch.Tensor,
    scatter_ptrs_M: torch.Tensor,
    num_recv_rows_1: torch.Tensor,
    feature_dim: int,
    dtype: torch.dtype,
) -> None:
    """Write each received row's ``<h2, grad_h2>`` into its source row's first 4 bytes.

    Call it after W2 DGRAD (``dist_grouped_gemm_dgrad_dispatch``) has read those rows.
    Each row has one reader and one writer, this GPU, so no barrier is needed in between.

    Args:
        activation_buffer: uint8 buffer that holds ``h2`` and ``grad_h2``.
        h2_offset: int64 ``[1]`` byte offset of ``h2`` ``[rows, feature_dim]``.
        grad_h2_offset: int64 ``[1]`` byte offset of ``grad_h2`` ``[rows, feature_dim]``.
        scatter_ptrs_M: int64 address of each received row's source row; 0 for a
            padding row.
        num_recv_rows_1: int32 ``[1]`` number of received rows.
        feature_dim: Expert hidden width ``F``.
        dtype: Element dtype of ``h2`` and ``grad_h2``.
    """
    num_ctas = num_sms_per_device() * 32
    _triton_scatter_score_grads[(num_ctas, 1, 1)](
        activation_buffer,
        h2_offset,
        grad_h2_offset,
        scatter_ptrs_M,
        num_recv_rows_1,
        F=feature_dim,
        BLOCK_F=min(triton.next_power_of_2(feature_dim), 1024),
        BLOCK_M=8,
        NUM_CTA=num_ctas,
        DTYPE=_to_tl_dtype(dtype),
    )


def read_score_grads(
    published_TKD: torch.Tensor,
    published_scale_TK: torch.Tensor,
    expert_ids_TK: torch.Tensor,
    *,
    output_dtype: torch.dtype,
) -> torch.Tensor:
    """Turn what ``scatter_score_grads`` wrote into score gradients.

    Call it after a barrier that follows every rank's ``scatter_score_grads``.

    Args:
        published_TKD: This rank's combine rows, the ``out_TKD`` of ``publish_route_grads``.
        published_scale_TK: What ``publish_route_grads`` returned.
        expert_ids_TK: Global expert IDs.
        output_dtype: Dtype of the router scores.

    Returns:
        Score gradients ``[T, K]``; 0 for ``-1`` routes.
    """
    dot_TK = published_TKD.view(torch.float32)[:, :, 0]
    return torch.where(expert_ids_TK >= 0, dot_TK / published_scale_TK, 0.0).to(
        output_dtype
    )
