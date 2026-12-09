"""Stand-in for `torch_scatter.scatter` (sum / mean), which BasicPBC uses to pool pixels over a region.

torch_scatter has no wheel for recent torch releases.  When the package is missing,
export_assignments.py registers this module in its place; the paper's BasicPBC numbers were
produced with it.  Empty bins give 0, as in torch_scatter.
"""
import torch


def scatter(src, index, dim=-1, out=None, dim_size=None, reduce="sum"):
    dim = dim % src.dim()
    index = index.long()
    if dim_size is None:
        dim_size = int(index.max()) + 1 if index.numel() else 0
    shape = [1] * src.dim()
    shape[dim] = -1
    out_shape = list(src.shape)
    out_shape[dim] = dim_size
    return torch.zeros(out_shape, dtype=src.dtype, device=src.device).scatter_reduce(
        dim, index.view(shape).expand_as(src), src, reduce="mean" if reduce == "mean" else "sum", include_self=False)
