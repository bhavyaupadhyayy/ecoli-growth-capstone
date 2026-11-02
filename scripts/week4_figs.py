"""Small Week 4 figure: samples per lab and how many different growth values each lab reports (MG1655, Baumstark set aside)."""
import json, sys, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / "src")); from labcolors import color
labs = json.load(open(ROOT / "results/week4/week4_results.json"))["no_baumstark_labs"]
fig, ax = plt.subplots(figsize=(8, 4.6))
names = [l["lab"] for l in labs][::-1]; n = [l["n"] for l in labs][::-1]; dv = [l["distinct"] for l in labs][::-1]
ax.barh(names, n, color=[color(x) for x in names])
for i, (v, d) in enumerate(zip(n, dv)):
    ax.text(v + 1.5, i, f"{d} growth value{'s' if d != 1 else ''}", va="center", fontsize=9, fontweight="bold" if d > 2 else "normal")
ax.set_xlabel("Samples"); ax.set_xlim(0, 125); ax.set_title("MG1655 labs without Baumstark: samples, and how many different growth values each reports", fontsize=10)
plt.tight_layout(); plt.savefig(ROOT / "figures/week4_labs_growth_values.png", dpi=130); plt.close()
