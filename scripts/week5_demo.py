"""Week 5 quick demo (seconds): prints every Week 5 number (Ran's annealing). Add --plots to open the figures."""
import json, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; r = json.load(open(ROOT / "results/week5/week5_results.json"))
def table(t, d):
    print("\n" + t + "\n" + "-" * len(t))
    for k, v in d.items(): print(f"  {k:<38} r = {v['r']:5.2f}   within 1.5x {v['within_1_5x']:4.0%}   outliers {v['outliers']:>3}/{v['n']}   predictions {v['pred_min']:.2f}-{v['pred_max']:.2f}")
table("1. Baumstark, held-out experiments (same 10 folds for every method)", r["baumstark"])
print("\n  Same, averaged per experiment (85), with 95% range over experiments:")
for k, v in r.get("baumstark_experiment_level", {}).items(): print(f"    {k:<36} r = {v['r']:5.2f}   range {v['range95'][0]:.2f} to {v['range95'][1]:.2f}")
print("\n2. Baumstark, training samples (the ones the annealing saw):")
for k, v in r["baumstark_training_fit"].items(): print(f"  our copy, {k:>4} moves/cycle: r = {v['r']:.2f}, within 1.5x {v['within_1_5x']:.0%}")
if "baumstark_original_code" in r: print(f"  Ran's original code, 10M: r = {r['baumstark_original_code']['train_r']:.2f}")
table("3. Other MG1655 labs (Baumstark set aside), held-out experiments", r["other_labs"])
print("  inside each lab (r):"); [print(f"    {k}: {v}") for k, v in r["other_labs_within_lab"].items()]
if "--plots" in sys.argv:
    import matplotlib.pyplot as plt, matplotlib.image as mpimg
    for f in ["week5_sa_baumstark", "week5_sa_longer", "week5_sa_other_labs"]:
        im = mpimg.imread(ROOT / "figures" / f"{f}.png"); plt.figure(figsize=(im.shape[1] / 130, im.shape[0] / 130)); plt.imshow(im); plt.axis("off"); plt.title(f)
    plt.show()
