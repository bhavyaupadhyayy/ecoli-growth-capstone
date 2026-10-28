"""Week 4 quick demo (seconds): prints every Week 4 number. Add --plots to open the figures."""
import json, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; r = json.load(open(ROOT / "results/week4/week4_results.json"))
def table(t, d):
    print("\n" + t + "\n" + "-" * len(t))
    for k, v in d.items(): print(f"  {k:<36} r = {v['r']:5.2f}   outliers {v['outliers']:>3}/{v['n']}")
print("Labs (MG1655, no Baumstark):", ", ".join(f"{l['lab']} {l['n']} samples/{l["distinct"]} value{"s" if l["distinct"] != 1 else ""}" for l in r["no_baumstark_labs"]))
table("1. MG1655 without Baumstark (held-out experiments)", r["no_baumstark"])
print("  inside each lab (r):", {k: v for k, v in r["no_baumstark_within_lab"]["Ran's model"].items()}, "(Ran's model)")
table("2. GSE1121: 7 strains x oxygen (held-out experiments)", r["gse1121"])
print("  inside each oxygen condition (r):", r["gse1121_within_oxygen"])
print("  deleted gene's own activity in its knockout (SD vs lab):", r["gse1121_deleted_gene_z"])
e = r["gse33147_evolution"]
print("\n3. GSE33147 evolution: genes changed >2x:", e["changed_2x"], "| lactate vs glycerol change correlation", e["fc_correlation"])
print("  down >2x on both sugars (lactate, glycerol, share of populations agreeing):", e["shared_down_2x"][:10])
print("  up on both:", e["shared_up_2x"], "| lactate only up:", e["lactate_only_up"][:5], "| glycerol only up:", e["glycerol_only_up"][:5])
if "--plots" in sys.argv:
    import matplotlib.pyplot as plt, matplotlib.image as mpimg
    for f in ["week4_labs_growth_values", "week4_no_baumstark", "week4_gse1121", "week4_evolution_genes", "week4_evolution_timecourse"]:
        im = mpimg.imread(ROOT / "figures" / f"{f}.png"); plt.figure(figsize=(im.shape[1] / 130, im.shape[0] / 130)); plt.imshow(im); plt.axis("off"); plt.title(f)
    plt.show()
