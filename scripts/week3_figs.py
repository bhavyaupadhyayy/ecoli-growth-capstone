"""Two small figures for the Week 3 deck, from results/week3/week3_results.json."""
import json, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; r = json.load(open(ROOT / "results/week3/week3_results.json"))
z = sorted(r["baumstark_driven_gene_z"], key=lambda t: t[1])
fig, ax = plt.subplots(figsize=(7, 4.6)); ax.barh([a for a, _ in z], [b for _, b in z], color=["#E08A2C" if b < 0 else "#2F6F64" for _, b in z])
ax.axvline(0, c="k", lw=.8); ax.set_xlabel("Expression of the driven gene in its own strains\n(standard deviations above the lab average)")
ax.set_title("Baumstark sanity check: the gene each strain drives is raised in that strain", fontsize=10); plt.tight_layout(); plt.savefig(ROOT / "figures/week3_baumstark_driven_gene.png", dpi=130); plt.close()
st = r["gse33147_info"]["growth_by_stage"]; order = ["ancestor (WT)", "20days evolved", "44days evolved", "60days evolved"]
fig, ax = plt.subplots(figsize=(6.4, 4.2)); ax.bar([o.replace(" evolved", "\nevolved") for o in order], [st[o] for o in order], color=["#E08A2C", "#2F6F64", "#2F6F64", "#2F6F64"])
for i, o in enumerate(order): ax.text(i, st[o] + 0.01, f"{st[o]:.2f}", ha="center", fontsize=10)
ax.set_ylabel("Average growth rate (per hour)"); ax.set_ylim(0, 0.7); ax.set_title("GSE33147: growth more than doubles after evolving on lactate or glycerol", fontsize=10)
plt.tight_layout(); plt.savefig(ROOT / "figures/week3_gse33147_stages.png", dpi=130); plt.close()
