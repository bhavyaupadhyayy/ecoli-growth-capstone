"""Week 8 add-on: is the BEST setting real, after trying many settings?
We tried several models x gene counts and then looked at the best r. Shuffling growth and taking the best r over the
same menu (ridge and ALS with the top 10/25/50/100 genes) shows how high the best r gets by chance alone.
Usage: python3 scripts/week8_best_of_menu.py [--perms 100]   (about 15 min)  ->  results/week8/best_of_menu.json
"""
import sys, json, argparse, numpy as np
sys.argv, extra = [sys.argv[0], "--fast", "--perms", "0"], sys.argv[1:]   # reuse week8_genes.py pieces without rerunning it
ap = argparse.ArgumentParser(); ap.add_argument("--perms", type=int, default=100); A2 = ap.parse_args(extra)
import importlib.util, pathlib, builtins
src = pathlib.Path(__file__).with_name("week8_genes.py").read_text()
head = src.split("# ---------------- 1) models x number of genes")[0]          # data loading + helper functions only
exec(compile(head, "week8_genes.py", "exec"))

menu = [(m, n) for m in ["ridge", "ALS"] for n in [10, 25, 50, 100]]
real = {f"{m}, {n} genes": r_of(yb, run(m, n)) for m, n in menu}
best_real = max(real.values()); print("real r per setting:", {k: round(v, 3) for k, v in real.items()}, "best:", round(best_real, 3))
strains = np.unique(gb); s_idx = np.searchsorted(strains, gb)
s_label = pd.Series(ly).groupby(gb).mean().reindex(strains).values
best_null = []
for i in range(A2.perms):
    L = s_label[np.random.default_rng(5000 + i).permutation(len(strains))][s_idx]
    best_null.append(max(r_of(np.exp(L), run(m, n, labels=L)) for m, n in menu))
    if (i + 1) % 10 == 0: print(f"{i + 1} shuffles done", flush=True)
best_null = np.array(best_null); p = float((1 + np.sum(best_null >= best_real)) / (1 + len(best_null)))
out = dict(menu=[f"{m}, {n} genes" for m, n in menu], real={k: round(v, 3) for k, v in real.items()}, best_real=round(best_real, 3),
           perms=len(best_null), null_best_mean=round(float(best_null.mean()), 3), null_best_95th=round(float(np.quantile(best_null, .95)), 3),
           p_value=round(p, 3), null_best=[round(float(v), 3) for v in best_null])
json.dump(out, open(OUT / "best_of_menu.json", "w"), indent=1)
print(f"best real r {best_real:.3f}; best-of-menu by chance: mean {out['null_best_mean']}, 95th pct {out['null_best_95th']}; p = {p:.3f}")
