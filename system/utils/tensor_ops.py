"""Rolling update tensors and mode-wise low-rank projections for FedIHSC."""

import torch

from system.config import HISTORY, UPDATE_GAP


def append_update(history, key, update):
    """Stack updates along the last axis, merging the two spatial axes."""
    x = update.detach()
    if x.ndim == 4:
        x = x.view(x.size(0), x.size(1), -1)
    x = x.unsqueeze(-1)
    if key in history:
        x = torch.cat([history[key], x], dim=-1)
    history[key] = x[..., -HISTORY:]


def unfold(x, mode):
    return x.movedim(mode, 0).reshape(x.shape[mode], -1)


def mode_product(x, matrix, mode):
    front = x.movedim(mode, 0)
    result = matrix @ front.reshape(front.shape[0], -1)
    return result.reshape(matrix.shape[0], *front.shape[1:]).movedim(0, mode)


def project(x, factors):
    for mode, basis in enumerate(factors):
        x = mode_product(x, basis.T, mode)
    for mode, basis in enumerate(factors):
        x = mode_product(x, basis, mode)
    return x


def incremental_svd(a, basis, singular, rank):
    """Update a mode basis with the current history unfolding."""
    coordinates = basis.T @ a
    residual = a - basis @ coordinates
    q, r = torch.linalg.qr(residual, mode="reduced")
    row_norms = torch.linalg.norm(r, dim=1)
    keep = row_norms > 1e-10 * row_norms.max().clamp(min=1.0)
    q, r = q[:, keep], r[keep, :]
    top = torch.cat([torch.diag(singular), coordinates], dim=1)
    bottom = torch.cat([r.new_zeros((r.shape[0], basis.shape[1])), r], dim=1)
    small = torch.cat([top, bottom], dim=0)
    u, s, _ = torch.linalg.svd(small, full_matrices=False)
    idx = torch.arange(min(rank, u.shape[1]), device=u.device)
    return torch.cat([basis, q], dim=1) @ u[:, idx], s[idx]


class LowRankProjector:
    """Keep one set of mode factors and singular values per weight tensor."""

    def __init__(self, ranks):
        self.ranks = ranks
        self.factors = {}
        self.singular = {}

    def estimate(self, key, history, round_index, *, client=False):
        if history.ndim == 2:
            return history[..., -1].detach()
        ranks = self.ranks[key]
        initialize = key not in self.factors
        if initialize:
            self.factors[key], self.singular[key] = [], []
            for mode, rank in enumerate(ranks):
                u, s, _ = torch.linalg.svd(unfold(history, mode), full_matrices=False)
                self.factors[key].append(u[:, :rank])
                self.singular[key].append(s[:rank])
        elif round_index % UPDATE_GAP == 0:
            for mode, rank in enumerate(ranks):
                u, s = incremental_svd(
                    unfold(history, mode),
                    self.factors[key][mode],
                    self.singular[key][mode],
                    rank,
                )
                self.factors[key][mode] = u
                self.singular[key][mode] = s

        # Preserve the original client's first full-window reconstruction.
        if initialize and client:
            result = project(history, self.factors[key])[..., -1]
        else:
            result = project(history[..., -1], self.factors[key])
        if history.ndim == 4:
            result = result.view(result.size(0), result.size(1), 5, 5)
        return result.detach()
