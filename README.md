# Donor-Aware Single-Cell Checks

> Your rare "IFN-high" state is 73% one patient. Its marker list is 40% that patient's genotype.

## Demo Output

![Demo](figures/demo.png)

Produced by `demo.py` from simulated memory-B-cell-like data: 4 donors, 6 states, 6,000 cells. One donor carries most of a weakly specific interferon state. Left: whether donors mix. Middle: whether each state is recovered in a donor the classifier never saw. Right: whether the top markers describe the state or the donor.

## Why This Exists

Single-cell papers report states and marker lists as if every cell were an independent sample. They aren't. Cells from one donor share genotype, sample handling and batch.

Zhang et al. (*Funct. Integr. Genomics* 2026) reanalysed 14,414 memory B cells from four untreated rheumatoid arthritis donors with donor-aware checks:
- Harmony raised local donor entropy from 0.51 to 0.91.
- Held-out-donor label transfer reached only 66–70% accuracy.
- A rare interferon state turned out to be weakly specific and sensitive to QC.

Their conclusion: transcriptional *programmes* recur across donors more reliably than cluster *boundaries*. This repo packages those checks so you can run them on your own clusters.

## The Three Checks

1. **Local donor entropy.** For each cell, the entropy of donor labels among its 30 nearest neighbours: 0 means one donor, 1 means an even mix. Computed before and after a simple per-donor centring (a crude stand-in for Harmony).
2. **Leave-one-donor-out transfer.** Train a kNN classifier on three donors and predict the fourth. A state that is real across donors should transfer.
3. **Pseudobulk vs cell-level markers.** Cell-level t-tests treat thousands of cells as replicates. The pseudobulk version averages within each donor and tests the *donor-level* differences, so a gene high in one donor only can't top the list.

## What the Demo Shows

| Check | Result |
|-------|--------|
| Mean local donor entropy | 0.37 → 0.96 after centring |
| Held-out-donor recall, five common states | 48–88% (partial transfer, as in the paper) |
| Held-out-donor recall, IFN-high | 0.5% |
| Donor-genotype genes in IFN-high's top 20 markers | **8** cell-level vs **3** pseudobulk |
| The same, for common states | 0–3 with either method |

## When NOT to Use This

- **One donor.** None of these checks are possible. Say so in the paper.
- **States that truly occur in one donor only** (a clonal expansion, a tumour). Donor-specificity is then the finding, not an artefact. Validate it another way.
- **As a correction method.** Per-donor centring is a diagnostic. If donors differ in state composition, centring removes some real biology too, as Harmony can.

## The Uncomfortable Truth

With four donors, a pseudobulk test has three degrees of freedom. Many published "markers" would not survive. That is the point: the effective sample size of a single-cell study is the number of donors, not the number of cells.

## Further Reading

- Zhang C. et al. "Donor-aware integrative single-cell analysis distinguishes consistent memory B-cell programmes from donor-sensitive state boundaries in untreated rheumatoid arthritis." Functional & Integrative Genomics (2026). doi:10.1007/s10142-026-02071-z
- Squair J. W. et al. "Confronting false discoveries in single-cell differential expression." Nature Communications (2021).
- Korsunsky I. et al. "Fast, sensitive and accurate integration of single-cell data with Harmony." Nature Methods (2019).
- Zimmerman K. D., Espeland M. A. & Langefeld C. D. "A practical solution to pseudoreplication bias in single-cell studies." Nature Communications (2021).
