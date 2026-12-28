"""Spherical k-means for packed binary ECFP4, with optional size constraints."""
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import torch
from torch.nn.functional import normalize


@contextmanager
def _tf32(device):
    """Match the study's CUDA scoring mode without changing the caller's settings."""
    if device.type == "cpu":
        yield
        return
    previous = torch.get_float32_matmul_precision()
    try:
        torch.set_float32_matmul_precision("high")
        yield
    finally:
        torch.set_float32_matmul_precision(previous)


def _unit(packed, device):
    x = torch.as_tensor(packed, device=device)
    shifts = torch.arange(7, -1, -1, dtype=torch.uint8, device=device)
    bits = ((x[:, :, None] >> shifts) & 1).flatten(1).float()
    return bits / bits.sum(1, keepdim=True).clamp_min_(1).sqrt_()


def _bounds(n, k, lo=0.5, hi=1.5):
    if n < k:
        raise ValueError("Need at least one row per cluster")
    return max(min(2, n // k), int(lo * n / k)), int(np.ceil(hi * n / k))


def _check_packed(packed):
    if packed.dtype != np.uint8 or packed.shape[1:] != (256,):
        raise ValueError("Expected packed uint8 ECFP4 of shape (n, 256)")


def _winners(ids, sims, prices):
    # Bound temporary score matrices even with 20M training rows.
    labels = torch.empty(len(ids), device=prices.device, dtype=torch.long)
    for s in range(0, len(ids), 2_000_000):
        idx = ids[s:s + 2_000_000]
        best = (sims[s:s + len(idx)] - prices[idx]).argmax(1, keepdim=True)
        labels[s:s + len(idx)] = idx.gather(1, best).flatten()
    return labels


def _ascent(ids, sims, prices, bounds, steps):
    """Adjust prices on a fixed shortlist, keeping the least violated iterate."""
    lower, upper = bounds
    # A cluster missing from the shortlist must wait for the next full scan.
    floor, ceiling = prices - 0.06, prices + 0.5
    best, violation = prices, float("inf")
    for t in range(steps):
        counts = torch.bincount(_winners(ids, sims, prices), minlength=len(prices)).float()
        excess = (counts - upper).clamp_min(0).sum()
        deficit = (lower - counts).clamp_min(0).sum()
        error = int(torch.maximum(excess, deficit))
        if error < violation:
            best, violation = prices, error
        if error == 0:
            break
        step = 0.02 / (1 + t / 100) / (len(ids) / len(prices))
        prices = ((prices + step * (counts - upper)).clamp_min(0)
                  + (prices + step * (counts - lower)).clamp_max(0))
        prices = prices.clamp(floor, ceiling)
    return best, t == 0 and violation == 0


class SphericalKMeans:
    """Fit on independent samples of packed ECFP4 (uint8, 256 bytes per row).

    By default, fit one sample and assign each molecule to its nearest centre
    by cosine similarity. Use balanced=True with a separate calibration sample
    and call repair on all predictions for hard size bounds. Each sample needs
    at least 200 rows per cluster.
    """

    def __init__(
        self, k: int, *, balanced: bool | None = None, device="auto", seed=0, verbose=False
    ):
        if k < 1 or device not in ("auto", "cpu", "gpu"):
            raise ValueError("Expected positive k and device 'auto', 'cpu' or 'gpu'")
        if device == "gpu" and not torch.cuda.is_available():
            raise RuntimeError("GPU requested but CUDA is unavailable")
        gpu = device == "gpu" or (device == "auto" and torch.cuda.is_available())
        self.device = torch.device("cuda" if gpu else "cpu")
        self.k = k
        # In 0.4, passing two samples was the only fit signature.
        self._balance_option = balanced
        self.balanced = bool(balanced)
        self.seed = seed
        self.verbose = verbose
        self._tile = max(1, min(16384, 200_000_000 // k))

    def _scan(self, packed, *, shortlist=False, similarities=False):
        """Full search, returning raw cosines alongside the priced winners."""
        width = min(24, self.k) if shortlist else 1
        ids = torch.empty((len(packed), width), device=self.device, dtype=torch.int32)
        sims = torch.empty_like(ids, dtype=torch.float32) if shortlist or similarities else None
        for s in range(0, len(packed), self._tile):
            x = _unit(packed[s:s + self._tile], self.device)
            scores = x @ self.centers.T
            if self.balanced:
                scores -= self.prices
            if shortlist:
                values, idx = scores.topk(width, dim=1)
                sims[s:s + len(x)] = values + self.prices[idx]
            else:
                idx = scores.max(1, keepdim=True).indices
                if similarities:
                    sims[s:s + len(x), 0] = (x * self.centers[idx[:, 0]]).sum(1)
            ids[s:s + len(x)] = idx
            del scores
        return ids, sims

    def _update(self, packed, labels, rng=None):
        sums = torch.zeros_like(self.centers)
        for s in range(0, len(packed), self._tile):
            x = _unit(packed[s:s + self._tile], self.device)
            sums.index_add_(0, labels[s:s + len(x)], x)
        counts = torch.bincount(labels, minlength=self.k)
        empty = counts == 0
        if rng is not None:
            sums /= counts.clamp_min(1)[:, None]
            if empty.any():
                rows = np.sort(rng.choice(len(packed), int(empty.sum()), replace=False))
                sums[empty] = _unit(packed[rows], self.device)
        else:
            sums[empty] = self.centers[empty]
        self.centers = normalize(sums, dim=1)

    def fit(self, train: np.ndarray, calibration: np.ndarray | None = None):
        """Run 15 spherical Lloyd updates.

        Passing a second sample enables balancing for compatibility with 0.4.
        Explicit balanced=True requires that sample and adds six priced updates
        and calibration. Explicit balanced=False accepts only the training set.
        """
        balanced = self._balance_option
        if balanced is None:
            balanced = calibration is not None
        if balanced and calibration is None:
            raise ValueError("balanced=True requires a separate calibration sample")
        if not balanced and calibration is not None:
            raise ValueError("Remove calibration or set balanced=True")
        samples = (train, calibration) if balanced else (train,)
        for sample in samples:
            if len(sample) < 200 * self.k:
                raise ValueError(f"Each sample must have at least {200 * self.k:,} rows")
            _check_packed(sample)
        if balanced and np.shares_memory(train, calibration):
            raise ValueError("Fit and calibration require disjoint samples")
        self.balanced = balanced
        rng = np.random.default_rng(self.seed)
        rows = np.sort(rng.choice(len(train), self.k, replace=False))
        self.centers = _unit(train[rows], self.device)
        self.prices = torch.zeros(self.k, device=self.device, dtype=torch.float32)
        with _tf32(self.device):
            for i in range(15):
                ids, _ = self._scan(train)
                self._update(train, ids[:, 0].long(), rng)
                if self.verbose:
                    print(f"Lloyd {i + 1}/15", flush=True)
            if not balanced:
                return self
            bounds = _bounds(len(train), self.k)
            for i in range(6):
                ids, sims = self._scan(train, shortlist=True)
                self.prices, _ = _ascent(ids, sims, self.prices, bounds, 150)
                self._update(train, _winners(ids, sims, self.prices))
                del ids, sims
                if self.verbose:
                    print(f"Priced {i + 1}/6", flush=True)

            bounds = _bounds(len(calibration), self.k, 0.65, 1.35)
            for i in range(5):
                ids, sims = self._scan(calibration, shortlist=True)
                self.prices, converged = _ascent(ids, sims, self.prices, bounds, 200)
                del ids, sims
                if self.verbose:
                    print(f"Calibration {i + 1}/5", flush=True)
                if converged:
                    break
        return self

    def predict(self, packed: np.ndarray, *, return_similarity=False):
        """Return int32 labels and optionally the cosine to each assigned center."""
        _check_packed(packed)
        with _tf32(self.device):
            ids, sims = self._scan(packed, similarities=return_similarity)
        labels = ids[:, 0].cpu().numpy()
        if return_similarity:
            return labels, sims[:, 0].cpu().numpy()
        return labels

    def save(self, path: str | Path):
        """Store the actual float32 scoring parameters, independent of device."""
        with open(path, "wb") as f:
            np.savez(
                f,
                centers=self.centers.cpu().numpy(),
                prices=self.prices.cpu().numpy(),
                balanced=self.balanced,
            )

    @classmethod
    def load(cls, path: str | Path, *, device="auto"):
        with np.load(path) as params:
            # Legacy models always ran repair, even if all prices were zero.
            model = cls(
                len(params["prices"]), device=device, balanced=bool(params.get("balanced", True))
            )
            model.centers = torch.as_tensor(params["centers"], device=model.device)
            model.prices = torch.as_tensor(params["prices"], device=model.device)
        return model

    def _overflow(self, labels, sizes, upper, fetch):
        """Rank members of oversized clusters by loss to a center with room."""
        for rows in _members(labels, sizes > upper):
            rows = rows[sizes[labels[rows]] > upper]
            if not len(rows):
                continue
            room = torch.as_tensor(sizes < upper, device=self.device)
            width = min(16, int(room.sum()))
            packed = fetch(rows)
            loss = np.empty((len(rows), width), np.float32)
            dst = np.empty((len(rows), width), np.int32)
            for s in range(0, len(rows), self._tile):
                x = _unit(packed[s:s + self._tile], self.device)
                sl = slice(s, s + len(x))
                src = torch.as_tensor(labels[rows[sl]], device=self.device)
                scores = x @ self.centers.T
                current = scores.gather(1, src.long()[:, None])
                scores[:, ~room] = -torch.inf
                values, ids = scores.topk(width, dim=1)
                loss[sl] = (current - values).cpu().numpy()
                dst[sl] = ids.cpu().numpy()
                del scores
            yield rows, dst, loss

    def _deficit(self, labels, sizes, lower, fetch):
        """Stream donors against deficit centers, bounding the global candidate list."""
        targets = np.flatnonzero(sizes < lower)
        capacity = min(4 * int(lower - sizes.min()), 1_000_000 // len(targets))
        capacity = max(1, capacity)
        centers = self.centers[torch.as_tensor(targets, device=self.device)]
        best = torch.full((capacity, len(targets)), torch.inf, device=self.device)
        indices = torch.full_like(best, -1, dtype=torch.long)
        for rows in _members(labels, sizes > lower):
            packed = fetch(rows)
            for s in range(0, len(rows), 16384):
                batch = rows[s:s + 16384]
                x = _unit(packed[s:s + len(batch)], self.device)
                src = torch.as_tensor(labels[batch], device=self.device)
                current = (x * self.centers[src]).sum(1)
                row_ids = torch.as_tensor(batch, device=self.device)
                for j in range(0, len(targets), 4096):
                    sl = slice(j, j + 4096)
                    loss = current[:, None] - x @ centers[sl].T
                    values, pos = loss.topk(min(capacity, len(x)), dim=0, largest=False)
                    merged = torch.cat((best[:, sl], values))
                    candidates = torch.cat((indices[:, sl], row_ids[pos]))
                    best[:, sl], keep = merged.topk(capacity, dim=0, largest=False)
                    indices[:, sl] = candidates.gather(0, keep)
        return indices.cpu().numpy(), targets, best.cpu().numpy()

    def repair(self, labels: np.ndarray, fetch, representatives=None):
        """Repair int32 labels in place and return certified counts and representative rows.

        fetch(sorted_row_indices) must reproduce those packed rows in order.
        Pass a Representatives tracker from prediction to avoid rescanning all
        fingerprints. Only incoming members and lost representatives need review.
        """
        lower, upper = _bounds(len(labels), self.k)
        sizes = _histogram(labels, self.k)
        reps = representatives or Representatives(self.k)

        def move(rows, destinations, losses, limit):
            moved = []
            for i in np.argsort(losses, axis=None, kind="stable"):
                row, dst = int(rows.flat[i]), int(destinations.flat[i])
                if row < 0:
                    continue
                src = labels[row]
                if sizes[src] > limit and sizes[dst] < limit:
                    labels[row] = dst
                    sizes[src] -= 1
                    sizes[dst] += 1
                    moved.append(row)
            if moved and representatives is not None:
                self._review(np.sort(moved), labels, fetch, reps)

        # Refresh after collisions exhaust a shortlist. Each pass makes progress
        # because the two sets of eligible clusters are disjoint and nonempty.
        while sizes.max() > upper:
            for rows, dst, loss in self._overflow(labels, sizes, upper, fetch):
                move(np.broadcast_to(rows[:, None], dst.shape), dst, loss, upper)
                if sizes.max() <= upper:
                    break
        while sizes.min() < lower:
            rows, targets, loss = self._deficit(labels, sizes, lower, fetch)
            move(rows, np.broadcast_to(targets, rows.shape), loss, lower)

        check = _histogram(labels, self.k)
        if check.min() < lower or check.max() > upper or not np.array_equal(check, sizes):
            raise RuntimeError("Final labels failed the cluster size check")
        missing = (reps.rows < 0) | (labels[reps.rows] != np.arange(self.k))
        if missing.any():
            reps.best[missing] = -np.inf
            for rows in _members(labels, missing):
                self._review(rows, labels, fetch, reps)
        return check, reps.rows

    def _review(self, rows, labels, fetch, reps):
        packed = fetch(rows)
        for s in range(0, len(rows), 16384):
            batch = rows[s:s + 16384]
            x = _unit(packed[s:s + len(batch)], self.device)
            src = torch.as_tensor(labels[batch], device=self.device)
            similarities = (x * self.centers[src]).sum(1).cpu().numpy()
            reps.update(batch, labels[batch], similarities)


class Representatives:
    """Keep a single highest-cosine member per cluster across prediction batches."""

    def __init__(self, k):
        self.rows = np.full(k, -1, np.int64)
        self.best = np.full(k, -np.inf, np.float32)

    def update(self, rows, labels, similarities):
        np.maximum.at(self.best, labels, similarities)
        keep = similarities == self.best[labels]
        self.rows[labels[keep]] = rows[keep]


def _histogram(labels, k):
    # np.bincount on the entire int32 memmap would allocate an N-row int64 copy.
    counts = np.zeros(k, np.int64)
    for s in range(0, len(labels), 1_000_000):
        counts += np.bincount(labels[s:s + 1_000_000], minlength=k)
    return counts


def _members(labels, eligible, chunk=200_000):
    """Buffer sparse selections in row order, with 64-bit global offsets."""
    pending = []
    count = 0
    for s in range(0, len(labels), chunk):
        rows = np.flatnonzero(eligible[labels[s:s + chunk]]) + s
        if len(rows):
            pending.append(rows)
            count += len(rows)
        if count >= chunk:
            yield np.concatenate(pending)
            pending, count = [], 0
    if pending:
        yield np.concatenate(pending)
