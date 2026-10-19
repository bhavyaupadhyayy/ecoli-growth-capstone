# Genes, Traits & Environment: predicting E. coli growth rate

UC Irvine MDS capstone, Fall 2026. Advisor: Professor Wayne Hayes.

We predict E. coli growth rate from gene expression and growth conditions, building on Ran Wei's genes → traits ← environment matrix model (2022) and later work by Anna Dupree (Fall 2022) and Aden Huey (Winter/Spring 2026).

## Repo layout

| Folder | What's in it |
| --- | --- |
| `refit/` | Python refit of Ran's model with alternating ridge least squares, evaluation, outlier analysis (Sayan Andrews, Oct 2026) |
| `data/` | Put `Merged_Data_5.csv` here. **Not committed** (see below) |
| `docs/` | Notes, write-ups and decisions |

## Getting started

1. Get `Merged_Data_5.csv` from Ran's repo: https://github.com/RanWei1987/E_coli_Evolution and place it in `data/`.
2. Install: `pip install numpy pandas scikit-learn scipy matplotlib`
3. Run: `python3 refit/evaluate.py data/Merged_Data_5.csv` (add `mg1655` for MG1655 only). About 20 minutes per run.

See `refit/README.md` for every script.

## Working together

- Work on a branch, open a pull request, and get one teammate to review before merging into `main`.
- Don't commit data files; they're ignored by `.gitignore`.
- When a result goes into a slide or report, note the commit it came from.

## Related

- Ran Wei's original code: https://github.com/RanWei1987/E_coli_Evolution
- Lab server copy of past work: `/extra/wayne2/preserve/ahuey1/E_coli_Evolution`
