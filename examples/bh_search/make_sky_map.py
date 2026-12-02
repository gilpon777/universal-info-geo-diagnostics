import csv, json, math
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

NUM = {4373996966286538240:1,4370422312249022848:2,4375405814342089344:3,4370723823251080832:4,
4373686556112920192:5,4373465352415301632:6,4374096880110414080:7,4373878115952155776:8,
4370289481799067008:9,4373814997114111744:10,4370722517581033088:11,4370246910083179136:12,
4375290679157690368:13}
res = json.load(open("dr4_inputs_results_2026-12-03.json"))
labels = {int(k): v["label"] for k, v in res["results"].items()}
prov = {int(k): v for k, v in res["provenance"].items()}
rows = {}
for r in csv.DictReader(open("dr4_data/q4_gaia_source.csv")):
    rows[NUM[int(r["source_id"])]] = (float(r["ra"]), float(r["dec"]))
style = {"BH候補": ("#d62728", "o"), "BH非支持": ("#4a6fa5", "s"), "判定保留": ("#e0a800", "^"), "判定保留（入力不足）": ("#888888", "x")}
legend_names = {"BH候補": "BH candidate", "BH非支持": "BH not supported", "判定保留": "Hold", "判定保留（入力不足）": "Hold (input pending)"}
fig, ax = plt.subplots(figsize=(8.5, 6.5))
for n in range(1, 14):
    ra, dec = rows[n]
    lab = labels[n]
    c, m = style.get(lab, ("#333333", "o"))
    f95 = prov[n].get("f95_MC")
    size = 320 if f95 is None else max(90, 130 * (math.log10(f95[1]) + 2.2))
    ax.scatter([ra], [dec], s=size, c=c, marker=m, edgecolors="k", linewidths=0.6, zorder=3)
    ax.annotate(f"#{n}", (ra, dec), textcoords="offset points", xytext=(7, 6), fontsize=10, fontweight="bold")
ax.invert_xaxis()
ax.set_xlabel("RA (deg)"); ax.set_ylabel("Dec (deg)")
ax.set_title("Gaia DR4 frozen-rule check: 13 pre-registered BH candidates\n(marker size ~ f upper bound; #5/#10 held: acceleration unchecked)", fontsize=10)
from matplotlib.lines import Line2D
ax.legend(handles=[Line2D([0],[0], marker=m, color="w", markerfacecolor=c, markeredgecolor="k", markersize=11, label=legend_names[l]) for l,(c,m) in style.items()], loc="best", fontsize=9)
ax.grid(alpha=0.3)
plt.tight_layout(); plt.savefig("dr4_sky_map_2026-12-03.png", dpi=150)
print("saved dr4_sky_map_2026-12-03.png")
