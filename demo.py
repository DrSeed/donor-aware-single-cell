# Self-contained demo: memory-B-cell-like states in 4 donors, one state carried mostly by one donor.
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from donor_checks import (embed, center_by_donor, local_donor_entropy, leave_one_donor_out,
                          cell_level_markers, pseudobulk_markers)

STATES = ["classical", "atypical", "activated", "class-switched", "IgM-memory", "IFN-high"]


def simulate(n_per_donor=1500, n_donors=4, seed=8):
    rng = np.random.default_rng(seed)
    n_state_genes, n_donor_genes, n_bg = 15, 12, 160
    G = len(STATES) * n_state_genes + n_donors * n_donor_genes + n_bg
    state_prof = np.zeros((len(STATES), G))
    for s in range(len(STATES)):
        state_prof[s, s * n_state_genes:(s + 1) * n_state_genes] = rng.uniform(0.25, 0.6, n_state_genes)
    state_prof[5] *= 0.7                                   # the IFN state is weakly specific
    donor_prof = np.zeros((n_donors, G))
    off = len(STATES) * n_state_genes
    for d in range(n_donors):
        donor_prof[d, off + d * n_donor_genes: off + (d + 1) * n_donor_genes] = rng.uniform(0.4, 0.8, n_donor_genes)
        donor_prof[d] += rng.normal(0, 0.06, G)           # genotype / batch differences on every gene
    props = np.array([[0.35, 0.15, 0.15, 0.2, 0.14, 0.01]] * n_donors)
    props[2] = [0.30, 0.15, 0.13, 0.18, 0.14, 0.10]       # donor 3 carries almost all IFN-high cells
    X, state, donor = [], [], []
    for d in range(n_donors):
        s = rng.choice(len(STATES), n_per_donor, p=props[d] / props[d].sum())
        X.append(state_prof[s] + donor_prof[d] + rng.normal(0, 0.8, (n_per_donor, G)))
        state.append(s); donor.append(np.full(n_per_donor, d))
    is_donor_gene = np.zeros(G, bool); is_donor_gene[off:off + n_donors * n_donor_genes] = True
    return np.vstack(X), np.concatenate(state), np.concatenate(donor), is_donor_gene, n_state_genes


def main():
    os.makedirs("figures", exist_ok=True)
    os.makedirs("results", exist_ok=True)
    X, state, donor, is_donor_gene, nsg = simulate()
    pcs = embed(X)
    corrected = center_by_donor(pcs, donor)
    h_raw, h_cor = local_donor_entropy(pcs, donor), local_donor_entropy(corrected, donor)

    pred = leave_one_donor_out(corrected, state, donor)
    rows = []
    for s, name in enumerate(STATES):
        m = state == s
        own = np.zeros_like(is_donor_gene); own[s * nsg:(s + 1) * nsg] = True
        cl = cell_level_markers(X, m)
        pb, n_donors_used = pseudobulk_markers(X, m, donor)
        rows.append({"state": name, "cells": int(m.sum()),
                     "share_from_top_donor": round(np.bincount(donor[m]).max() / m.sum(), 2),
                     "held_out_donor_recall": round((pred[m] == s).mean(), 3),
                     "cell_level_top20_true_markers": int(own[cl].sum()),
                     "pseudobulk_top20_true_markers": int(own[pb].sum()) if len(pb) else None,
                     "cell_level_top20_donor_genes": int(is_donor_gene[cl].sum()),
                     "pseudobulk_top20_donor_genes": int(is_donor_gene[pb].sum()) if len(pb) else None,
                     "donors_with_10plus_cells": n_donors_used})
    table = pd.DataFrame(rows)
    table.to_csv("results/summary.csv", index=False)
    pd.DataFrame({"metric": ["mean local donor entropy, uncorrected", "mean local donor entropy, donor-centred"],
                  "value": [round(h_raw.mean(), 3), round(h_cor.mean(), 3)]}).to_csv("results/donor_mixing.csv", index=False)

    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    bins = np.linspace(0, 1, 31)
    axes[0].hist(h_raw, bins=bins, alpha=0.7, color="#c44e52", label=f"uncorrected (mean {h_raw.mean():.2f})")
    axes[0].hist(h_cor, bins=bins, alpha=0.7, color="#4c72b0", label=f"donor-centred (mean {h_cor.mean():.2f})")
    axes[0].set_xlabel("local donor entropy (0 = neighbours from one donor, 1 = even mix)")
    axes[0].set_ylabel("cells")
    axes[0].set_title("Step 1: are donors mixed?")
    axes[0].legend(fontsize=8)

    c = ["#c44e52" if s == "IFN-high" else "#4c72b0" for s in table.state]
    axes[1].bar(table.state, 100 * table.held_out_donor_recall, color=c)
    for i, (r, sh) in enumerate(zip(table.held_out_donor_recall, table.share_from_top_donor)):
        axes[1].text(i, 100 * r + 1.5, f"{100 * r:.0f}%\n({100 * sh:.0f}% one donor)", ha="center", fontsize=8)
    axes[1].set_ylim(0, 115)
    axes[1].set_ylabel("% of a held-out donor's cells recovered")
    axes[1].set_title("Step 2: does each state transfer to a new donor?")
    axes[1].tick_params(axis="x", rotation=20)

    x = np.arange(len(table))
    axes[2].bar(x - 0.2, table.cell_level_top20_donor_genes, 0.4, color="#c44e52", label="cells as replicates")
    axes[2].bar(x + 0.2, table.pseudobulk_top20_donor_genes, 0.4, color="#4c72b0", label="donors as replicates (pseudobulk)")
    axes[2].set_xticks(x, table.state, rotation=20)
    axes[2].set_ylabel("donor-specific genes among the top 20 'markers'")
    axes[2].set_title("Step 3: are the markers about the state or the donor?")
    axes[2].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig("figures/demo.png", dpi=120)
    print(table.to_string(index=False))
    print(f"donor entropy {h_raw.mean():.3f} -> {h_cor.mean():.3f}")


if __name__ == "__main__":
    main()
