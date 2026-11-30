# Donor-aware checks for single-cell states: mixing, held-out-donor transfer, pseudobulk markers.
import numpy as np
from scipy import stats
from sklearn.decomposition import PCA
from sklearn.neighbors import KNeighborsClassifier, NearestNeighbors


def embed(X, n_pcs=20, seed=0):
    Z = (X - X.mean(0)) / (X.std(0) + 1e-9)
    return PCA(n_components=n_pcs, random_state=seed).fit_transform(Z)


def center_by_donor(pcs, donor):
    """Crude stand-in for Harmony: remove each donor's mean in PC space."""
    out = pcs.copy()
    for d in np.unique(donor):
        out[donor == d] -= pcs[donor == d].mean(0)
    return out


def local_donor_entropy(pcs, donor, k=30):
    """Per cell: entropy of donor labels among its k neighbours, scaled to 0 (one donor) .. 1 (even mix)."""
    idx = NearestNeighbors(n_neighbors=k + 1).fit(pcs).kneighbors(pcs, return_distance=False)[:, 1:]
    donors = np.unique(donor)
    p = np.stack([(donor[idx] == d).mean(1) for d in donors], axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        h = -np.nansum(np.where(p > 0, p * np.log(p), 0), axis=1)
    return h / np.log(len(donors))


def leave_one_donor_out(pcs, labels, donor, k=15):
    """Train on all donors but one, predict the held-out donor's cells. Returns predictions per cell."""
    pred = np.empty(len(labels), dtype=labels.dtype)
    for d in np.unique(donor):
        tr, te = donor != d, donor == d
        pred[te] = KNeighborsClassifier(n_neighbors=k).fit(pcs[tr], labels[tr]).predict(pcs[te])
    return pred


def cell_level_markers(X, in_state, top=20):
    """Every cell as a replicate: Welch t-test state vs rest. What most marker tables do."""
    t = stats.ttest_ind(X[in_state], X[~in_state], equal_var=False).statistic
    return np.argsort(-t)[:top]


def pseudobulk_markers(X, in_state, donor, top=20, min_cells=10):
    """Donor as the replicate: per-donor mean difference (state - rest), then a one-sample t-test
    across donors. Genes that are high in one donor only can't win."""
    diffs = [X[in_state & (donor == d)].mean(0) - X[~in_state & (donor == d)].mean(0)
             for d in np.unique(donor) if (in_state & (donor == d)).sum() >= min_cells]
    if len(diffs) < 2:
        return np.array([], dtype=int), len(diffs)
    t = stats.ttest_1samp(np.array(diffs), 0).statistic
    return np.argsort(-np.nan_to_num(t, nan=-np.inf))[:top], len(diffs)
