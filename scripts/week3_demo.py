"""Week 3 quick demo (a few seconds): prints the single-lab results and pops up the scatterplots.
Usage: python scripts/week3_demo.py        (add --plots to open the figures)"""
import json, sys, statistics
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; r = json.load(open(ROOT / "results/week3/week3_results.json"))
def table(title, d):
    print("\n" + title + "\n" + "-" * len(title))
    for k, v in d.items(): print(f"  {k:<52} r = {v['r']:6.2f}   outliers {v['outliers']:>3}/{v['n']}   predictions {v['pred_min']:.2f} to {v['pred_max']:.2f}")
i = r["baumstark_info"]
print(f"Baumstark: {i['samples']} samples, {i['strains']} rewired strains ({i['promoters']} promoters x {i['genes']} driven genes), {i['distinct_growth']} distinct growth values")
table("1. Baumstark alone (held-out strains)", r["baumstark"])
sg = r["baumstark_single_gene"]; print(f"  best single gene: {sg['best_gene']} |r| = {sg['best_abs_r']}  (chance reaches {sg['chance_95pct']} in 5% of shuffles)")
z = [v for _, v in r["baumstark_driven_gene_z"]]; print(f"  driven gene raised in its own strains: {sum(v > 0 for v in z)} of {len(z)} genes, typical +{statistics.median(z):.1f} SD")
print("\nGSE33147 growth by stage:", r["gse33147_info"]["growth_by_stage"])
table("2. GSE33147 alone (held-out experiments)", r["gse33147"])
table("3. Lab as an input (MG1655, held-out experiments)", r["lab_input"]); print("  within-lab r:", r["lab_input_within_lab_r"])
t = r["train_baumstark_test_others"]; table("4. Trained on Baumstark, tested on other MG1655 labs", {"Genes only": t["genes_only"]})
if "--plots" in sys.argv:
    import matplotlib.pyplot as plt, matplotlib.image as mpimg
    for f in ["week3_baumstark", "week3_gse33147", "week3_lab_input", "week3_train_baumstark_test_others"]:
        im = mpimg.imread(ROOT / "figures" / f"{f}.png"); plt.figure(figsize=(im.shape[1] / 130, im.shape[0] / 130)); plt.imshow(im); plt.axis("off"); plt.title(f)
    plt.show()
