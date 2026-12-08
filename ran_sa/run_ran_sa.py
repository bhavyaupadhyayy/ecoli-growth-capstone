"""Run Ran Wei's simulated annealing (C++ port in ran_sa.cpp) on a subset of the data, with the same held-out
experiment folds as our ALS refit, and summarize held-out predictions.

  python ran_sa/run_ran_sa.py --subset baumstark --traits 1 --iter 10000000 --jobs 4
  python ran_sa/run_ran_sa.py --subset baumstark --traits 1 --iter 1000000000 --jobs 10   # the "days of CPU" run
  python ran_sa/run_ran_sa.py --summarize ran_sa/runs/<run_name>                            # summarize (also works mid-run)

--iter is moves per cycle (Ran used 10,000,000; his code runs 2 cycles). Each fold writes a checkpoint of its
predictions every --ckpt moves, so a long run can be stopped at any time and summarized.
"""
import argparse, os, sys, json, struct, subprocess, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np, pandas as pd
from sklearn.model_selection import GroupKFold, LeaveOneGroupOut
HERE = Path(__file__).resolve().parent; ROOT = HERE.parent

def ran_preprocess(d):
    """Exactly what Ran's pipeline ran (Run_shell_C.R -> Main_new_C_par.R): raw expression and raw strain/medium/treatment
    columns between the Start/End markers, NA -> 0, transposed to features x samples. No filtering, no scaling, no constant row."""
    c = list(d.columns)
    blk = lambda a, b: d.iloc[:, c.index(a) + 1:c.index(b)].apply(pd.to_numeric, errors="coerce").fillna(0)
    X = blk("Gene_Start", "Gene_End").values.T
    Y = pd.concat([blk("Strain_Start", "Strain_End"), blk("Medium_Start", "Medium_End"), blk("Treatment_Start", "Treatment_End")], axis=1).values.T
    return X, Y, np.ones(X.shape[1], bool)

def write_fold(path, X, Y, g, tr, te):
    with open(path, "wb") as f:
        f.write(struct.pack("4i", X.shape[0], Y.shape[0], len(tr), len(te)))
        for a in [X[:, tr], Y[:, tr], g[tr], X[:, te], Y[:, te], g[te]]: f.write(np.ascontiguousarray(a, dtype=np.float64).tobytes())
        f.write(np.asarray(tr, dtype=np.int32).tobytes()); f.write(np.asarray(te, dtype=np.int32).tobytes())

def summarize(run):
    run = Path(run); rows = []
    for p in sorted(q for q in run.glob("fold*_pred.csv") if q.name.count("_") == 1):   # skip foldNN_als_pred.csv
        t = pd.read_csv(p); t["fold"] = p.name.split("_")[0]; rows.append(t)
    if not rows: print("no predictions yet"); return None
    t = pd.concat(rows); te = t[t.set == "test"]; tr = t[t.set == "train"]
    def stats(df):
        p = df.predicted.values; y = df.actual.values; ok = p > 0
        out = np.where(ok, np.maximum(p, y) / np.where(ok, np.minimum(p, y), 1), np.inf) > 1.5
        r = float(np.corrcoef(y, p)[0, 1]) if np.std(p) > 0 else 0.0
        return dict(n=int(len(y)), r=round(r, 3), outliers=int(out.sum()), negative_predictions=int((~ok).sum()), pred_min=round(float(p.min()), 3), pred_max=round(float(p.max()), 3))
    res = dict(folds_reporting=int(te.fold.nunique()), stages=sorted(te.stage.unique().tolist()), test=stats(te), train=stats(tr))
    als = sorted(run.glob("fold*_als_pred.csv"))
    if als:   # the ALS starting point on its own (before any annealing)
        ta = pd.concat([pd.read_csv(q) for q in als]); res["als_start_test"] = stats(ta[ta.set == "test"]); res["als_start_train"] = stats(ta[ta.set == "train"])
    json.dump(res, open(run / "summary.json", "w"), indent=1); print(json.dumps(res, indent=1))
    te.to_csv(run / "test_predictions.csv", index=False)
    try:
        import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(6, 5.5)); p = np.clip(te.predicted.values, 0.05, None)
        ax.scatter(te.actual, p, s=16, c="#2F6F64", alpha=.8); lim = (0.05, 2)
        ax.plot(lim, lim, "k-", lw=1); ax.plot(lim, [v * 1.5 for v in lim], "--", c="gray", lw=.8); ax.plot(lim, [v / 1.5 for v in lim], "--", c="gray", lw=.8)
        ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(lim); ax.set_ylim(lim)
        ax.set_xlabel("Actual growth rate (per hour)"); ax.set_ylabel("Predicted growth rate (per hour)")
        cfg = json.load(open(run / "config.json"))
        ax.set_title(f"Ran's annealing, {cfg['subset']}, {cfg['traits']} trait(s), {cfg['iter']:,} moves/cycle\nheld-out experiments: r = {res['test']['r']:.2f}, outliers = {res['test']['outliers']}/{res['test']['n']}", fontsize=10)
        plt.tight_layout(); plt.savefig(run / "scatter.png", dpi=130)
    except Exception as e: print("plot skipped:", e)
    return res

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--subset", default="baumstark", choices=["baumstark", "mg1655", "mg1655_no_baumstark", "gse1121", "all"])
    ap.add_argument("--traits", type=int, default=1); ap.add_argument("--iter", type=int, default=10_000_000)
    ap.add_argument("--seed", type=int, default=5); ap.add_argument("--jobs", type=int, default=os.cpu_count())
    ap.add_argument("--folds", default="10", help="'10' = 10-fold by experiment (same as our ALS); 'loo' = leave one experiment out (Ran's setup)")
    ap.add_argument("--ckpt", type=int, default=5_000_000); ap.add_argument("--name", default=None); ap.add_argument("--summarize", default=None)
    ap.add_argument("--init", default="random", choices=["random", "als"], help="'als' = start the annealing from the ALS solution of Ran's exact form (Prof. Hayes, 11/2)")
    ap.add_argument("--pbad-start", type=float, default=None, help="pBad target for the starting temperature (Ran: 0.98). With --init als use ~0.1-0.4")
    ap.add_argument("--fold", type=int, default=None, help="run only this fold (0-based), e.g. one Slurm array task per fold; summarize later with --summarize")
    a = ap.parse_args()
    if a.summarize: summarize(a.summarize); return
    exe = HERE / "ran_sa"
    if not exe.exists() or exe.stat().st_mtime < (HERE / "ran_sa.cpp").stat().st_mtime:
        subprocess.run(["g++", "-O3", "-std=c++17", "-o", str(exe), str(HERE / "ran_sa.cpp")], check=True)
    d = pd.read_csv(ROOT / "data" / "Merged_Data_5.csv", low_memory=False)
    lab = d["GEO.accession"].astype(str); strain = d["Strain"].astype(str)
    sel = {"baumstark": lab.str.startswith("Baum"), "mg1655": strain == "MG1655", "mg1655_no_baumstark": (strain == "MG1655") & ~lab.str.startswith("Baum"),
           "gse1121": lab == "GSE1121", "all": pd.Series(True, index=d.index)}[a.subset]
    d = d[sel.values].reset_index(drop=True)
    X, Y, keep = ran_preprocess(d); d = d[keep].reset_index(drop=True); g = d["Growth.rate..1.h."].astype(float).values; exp = d["Experiment"].values
    splitter = LeaveOneGroupOut() if a.folds == "loo" else GroupKFold(int(a.folds))
    folds = list(splitter.split(X.T, g, exp))
    name = a.name or f"{a.subset}_k{a.traits}_iter{a.iter}_seed{a.seed}"; run = HERE / "runs" / name; run.mkdir(parents=True, exist_ok=True)
    if not (run / "config.json").exists() or a.fold is None:
        json.dump(dict(subset=a.subset, traits=a.traits, iter=a.iter, seed=a.seed, folds=a.folds, init=a.init, pbad_start=a.pbad_start, samples=int(len(g)), genes=int(X.shape[0]),
                       conditions=int(Y.shape[0]), started=time.strftime("%Y-%m-%d %H:%M")), open(run / "config.json", "w"), indent=1)
    print(f"{a.subset}: {len(g)} samples, {X.shape[0]} genes, {Y.shape[0]} conditions (no constant, as in Ran's par pipeline), {len(folds)} folds -> {run}")
    def job(f):
        tr, te = folds[f]; fb = run / f"fold{f:02d}.bin"; write_fold(fb, X, Y, g, tr, te)
        extra = []
        if a.init == "als":   # fit ALS (Ran's exact form) on this fold's training data only, then start the annealing from it
            import als_ran_form as A
            G, E, rel = A.fit_cv(X[:, tr].T, Y[:, tr].T, g[tr], exp[tr], K=a.traits)
            ini = run / f"fold{f:02d}_als_init.txt"; A.write_init(ini, G, E)
            with open(run / f"fold{f:02d}_als_pred.csv", "w") as fo:
                fo.write("row,set,actual,predicted,stage\n")
                for nm, ix in [("train", tr), ("test", te)]:
                    for i, pv in zip(ix, A.predict(G, E, X[:, ix].T, Y[:, ix].T)): fo.write(f"{i},{nm},{g[i]},{pv},als\n")
            extra += ["--init", str(ini)]
        if a.pbad_start is not None: extra += ["--pbad-start", str(a.pbad_start)]
        subprocess.run([str(exe), str(fb), str(a.traits), str(a.iter), str(a.seed * 1000 + f), str(run / f"fold{f:02d}"), str(max(a.iter // 20, 1000)), str(a.ckpt)] + extra, check=True)
        fb.unlink(); return f
    todo = [a.fold] if a.fold is not None else range(len(folds))
    with ThreadPoolExecutor(a.jobs) as ex:
        for f in ex.map(job, todo): print(f"fold {f} done", flush=True)
    if a.fold is None: summarize(run)

if __name__ == "__main__": main()
