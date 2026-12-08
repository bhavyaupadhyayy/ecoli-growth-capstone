"""Do our Baumstark models ever predict below 0.4/h on TRAINING strains (vs unseen)? Same 10 groups as week8_genes.py.
Usage: python3 scripts/week8_training_lows.py   (seconds)"""
import sys, numpy as np
sys.argv = [sys.argv[0], "--fast", "--perms", "0"]
from pathlib import Path
src = (Path(__file__).with_name("week8_genes.py")).read_text().split("# ---------------- 1) models x number of genes")[0]
exec(compile(src, "week8_genes.py", "exec"))
from model import BilinearALS
real_low = yb < 0.4
print(f"{real_low.sum()} of 255 Baumstark samples grow below 0.4/h\n")
def check(name, fitpred):
    tr_low_hits, tr_low_n, te_low_hits, te_low_n, tr_min, te_min = 0, 0, 0, 0, 9, 9
    for tr, te in FOLDS:
        ptr, pte = fitpred(tr, te)
        tr_low_n += real_low[tr].sum(); tr_low_hits += (ptr[real_low[tr]] < 0.4).sum(); tr_min = min(tr_min, ptr.min())
        te_low_n += real_low[te].sum(); te_low_hits += (pte[real_low[te]] < 0.4).sum(); te_min = min(te_min, pte.min())
    print(f"{name:<34} training: {tr_low_hits}/{tr_low_n} below-0.4 samples predicted below 0.4 (lowest {tr_min:.3f}) | "
          f"unseen: {te_low_hits}/{te_low_n} (lowest {te_min:.3f})")
def als(n, lam):
    def f(tr, te):
        c = top_genes(Xb[tr], ly[tr], n); E = np.zeros((len(tr), 0))
        m = BilinearALS(k=1, lam_g=lam, n_iter=100).fit(Xb[tr][:, c], E, yb[tr])
        return m.predict(Xb[tr][:, c], E), m.predict(Xb[te][:, c], np.zeros((len(te), 0)))
    return f
def ridge(n):
    def f(tr, te):
        c = top_genes(Xb[tr], ly[tr], n)
        p_te = fit_predict("ridge", Xb[tr][:, c], ly[tr], gb[tr], Xb[te][:, c])
        p_tr = fit_predict("ridge", Xb[tr][:, c], ly[tr], gb[tr], Xb[tr][:, c])
        return p_tr, p_te
    return f
check("ALS, all genes (default penalty)", als(None, 10.0))
check("ALS, all genes, weak penalty 0.01", als(None, 0.01))
check("ALS, top 50 genes", als(50, 10.0))
check("ridge, top 25 genes", ridge(25))
