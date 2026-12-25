#!/usr/bin/env python3
"""Cross-dataset tables and figures for Section 4. Run after run_verification.sh:

    uv run --no-sync python reports/data_quality/analyze.py

Coverage counts come from the store queries in results/<dataset>/*.csv. They are recounted here from the parquet
files and must agree. Everything else (sensitivity, sampling estimates, duplicates) is computed here, not by the tool.
"""
import csv
import itertools
import hashlib
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Rectangle

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
NAMES = ["baseline", "position", "lighting", "language", "combined"]
BOX = {  # public evaluation ranges, eval/cup_stacking_eval.py
    "blue_cup": ((8.8, 9.0), (6.38, 6.58)),
    "pink_cup": ((9.0, 9.2), (6.38, 6.58)),
    "rect_light": ((2500.0, 8000.0), (3000.0, 6500.0)),
}
K, MIN_CELL, MIN_REF = 3, 3, 10  # as in my_specs/cup_stacking
rng = np.random.default_rng(0)


def load(name):
    root = ROOT / f"datasets/Remy0903/franka_cup_stacking_v2_{name}"
    t = pa.concat_tables([pq.read_table(p) for p in sorted(root.glob("data/**/*.parquet"))])
    first = t.column("frame_index").to_numpy() == 0
    col = lambda c: np.array(t.column(c).to_pylist())
    tasks = pq.read_table(root / "meta/tasks.parquet").to_pydict()
    text = dict(zip(tasks["task_index"], tasks.get("task") or tasks["__index_level_0__"]))
    return {
        "blue_cup": col("object_position.blue_cup")[first][:, :2],
        "pink_cup": col("object_position.pink_cup")[first][:, :2],
        "rect_light": col("lighting.rect_light")[first],
        "color": np.array(["object" in text[i] for i in t.column("task_index").to_numpy()[first]]),
        "motion": np.hstack([col("action"), col("observation.state")]),
        "frames": len(t),
    }


def integrity(name):
    """Checks behind section 4.1, on every frame."""
    root = ROOT / f"datasets/Remy0903/franka_cup_stacking_v2_{name}"
    info = json.loads((root / "meta/info.json").read_text())
    t = pa.concat_tables([pq.read_table(p) for p in sorted(root.glob("data/**/*.parquet"))])
    ep, fr = (t.column(c).to_numpy() for c in ("episode_index", "frame_index"))
    val = {c: np.array(t.column(c).to_pylist(), float) for c in t.column_names if c.startswith(("object_", "lighting.", "action", "observation.state"))}
    blue, pink = val["object_position.blue_cup"], val["object_position.pink_cup"]
    last = np.array([np.flatnonzero(ep == e)[-1] for e in np.unique(ep)])
    off = (blue - pink)[last]
    success = (np.abs(off[:, :2]) <= 0.02).all(1) & (off[:, 2] >= 0.08) & (off[:, 2] <= 0.10)  # eval success term
    slide = lambda a: 1000 * np.linalg.norm(a[fr == 40] - a[fr == 0], axis=1).mean()
    return [name, info["codebase_version"], info["fps"],
            info["total_episodes"] == len(last) and info["total_frames"] == len(t),
            all((fr[ep == e] == np.arange((ep == e).sum())).all() for e in np.unique(ep)),
            all(np.isfinite(v).all() for v in val.values()) and not any(t.column(c).null_count for c in t.column_names),
            all(np.ptp(v, axis=0).max() == 0 for c, v in val.items() if c.startswith("object_color")),
            f"{success.sum()}/{len(last)}", f"{slide(blue):.1f}", f"{slide(pink):.1f}"]


def cells(xy, box, k, tol=0.0):
    """Cell (i, j) per row, -1 when outside. tol: accept points this far outside, into the border cell."""
    lo, hi = np.array(box).T
    ij = np.floor((xy - lo) / (hi - lo) * k + 1e-9).astype(int)
    out = ((xy < lo - tol) | (xy > hi + tol)).any(1)
    ij = np.clip(ij, 0, k - 1)
    ij[out] = -1
    return ij


def grid(xy, box, k=K, tol=0.0):
    g = np.zeros((k, k), int)
    for i, j in cells(xy, box, k, tol):
        if i >= 0:
            g[j, i] += 1
    return g


def tool_counts(name):
    d = HERE / "results" / name
    g = {k: np.zeros((K, K), int) for k in BOX}
    for r in csv.DictReader(open(d / "cell_counts.csv")):
        g[r["object"]][int(r["j"]), int(r["i"])] = int(r["episodes"])
    for r in csv.DictReader(open(d / "lighting_cells.csv")):
        g["rect_light"][int(r["j"]), int(r["i"])] = int(r["n"])
    refs = {r["phrase"]: int(r["n"]) for r in csv.DictReader(open(d / "references.csv"))}
    return g, refs


def sample_eval(n):
    """Conditions as the public eval file draws them (uniform; cups closer than 11 cm redrawn up to 5 times)."""
    u = lambda key, m: rng.uniform(*np.array(BOX[key]).T, (m, 2))
    b, p = u("blue_cup", n), u("pink_cup", n)
    for _ in range(5):
        bad = np.linalg.norm(b - p, axis=1) < 0.11
        b[bad], p[bad] = u("blue_cup", bad.sum()), u("pink_cup", bad.sum())
    return {"blue_cup": b, "pink_cup": p, "rect_light": u("rect_light", n), "color": rng.random(n) < 0.5}


def covered(g, xy, key):
    ij = cells(xy, BOX[key], K)
    return (ij[:, 0] >= 0) & (g[ij[:, 1], ij[:, 0]] >= MIN_CELL)


def write(name, header, rows):
    with open(HERE / "tables" / f"{name}.csv", "w", newline="") as f:
        csv.writer(f).writerows([header, *rows])
    print(f"\n{name}\n" + "\n".join(" | ".join(map(str, r)) for r in [header, *rows]))


(HERE / "tables").mkdir(exist_ok=True)
(HERE / "figures").mkdir(exist_ok=True)
D = {n: load(n) for n in NAMES}
G, REF = {}, {}
for n in NAMES:
    G[n], REF[n] = tool_counts(n)
    for key in BOX:
        assert (G[n][key] == grid(D[n][key], BOX[key])).all(), (n, key, "recount differs from the tool")
    assert REF[n]["blue object"] == REF[n]["pink object"] == D[n]["color"].sum()
    assert REF[n]["blue cup"] == REF[n]["pink cup"] == (~D[n]["color"]).sum()
print("recount agrees with the verification tool for all datasets")

write("integrity", ["dataset", "format", "fps", "counts match metadata", "frames contiguous", "no missing/non-finite", "colors constant", "last frame is success", "blue cup slide mm (frame 0-40)", "pink cup slide mm"], [integrity(n) for n in NAMES])

ok = lambda g: int((g >= MIN_CELL).sum())
write("coverage_summary", ["dataset", "episodes", "frames", "blue_cup cells/9", "pink_cup cells/9", "lighting cells/9", "name wording", "color wording", "wordings seen/2"],
      [[n, len(D[n]["color"]), D[n]["frames"], *(ok(G[n][k]) for k in BOX), REF[n]["blue cup"], REF[n]["blue object"], sum(REF[n][p] >= MIN_REF for p in ("blue cup", "blue object"))] for n in NAMES])

N = 200_000
E = sample_eval(N)
rows = []
for n in NAMES:
    pose = covered(G[n]["blue_cup"], E["blue_cup"], "blue_cup") & covered(G[n]["pink_cup"], E["pink_cup"], "pink_cup")
    light = covered(G[n]["rect_light"], E["rect_light"], "rect_light")
    word = np.where(E["color"], REF[n]["blue object"] >= MIN_REF, REF[n]["blue cup"] >= MIN_REF)
    rows.append([n, *(f"{100 * m.mean():.1f}" for m in (pose, light, word, pose & light & word))])
write("expected_eval_coverage", ["dataset", "pose %", "lighting %", "wording %", "all axes %"], rows)

rows = []
for n, key in [(n, k) for n in ("baseline", "position", "lighting") for k in BOX]:
    for k, tol in ((2, 0), (3, 0), (4, 0), (3, 1)):
        t = 0.005 * tol if key != "rect_light" else 0
        g = grid(D[n][key], BOX[key], k, t)
        rows.append([n, key, f"{k}x{k}" + (" +5mm" if tol else ""), *(f"{(g >= m).sum()}/{k * k}" for m in (1, 2, 3, 5))])
write("sensitivity", ["dataset", "factor", "grid", "min 1", "min 2", "min 3", "min 5"], rows)

rows = []
for a, b in itertools.combinations(NAMES, 2):
    same = lambda k: D[a][k].shape == D[b][k].shape and bool((D[a][k] == D[b][k]).all())
    rows.append([a, b, *("same" if same(k) else "differs" for k in ("motion", "blue_cup", "pink_cup", "rect_light", "color"))])
write("dataset_overlap", ["a", "b", "actions+states", "blue start", "pink start", "lighting", "wording"], rows)

def fingerprints(name):
    """One hash per episode over all actions and joint states."""
    root = ROOT / f"datasets/Remy0903/franka_cup_stacking_v2_{name}"
    ep = np.concatenate([pq.read_table(p, columns=["episode_index"]).column(0).to_numpy() for p in sorted(root.glob("data/**/*.parquet"))])
    return [hashlib.sha256(D[name]["motion"][ep == e].astype("<f4").tobytes()).hexdigest() for e in np.unique(ep)]


FP = {n: fingerprints(n) for n in NAMES}
write("trajectory_groups", ["pool", "episodes", "distinct trajectories"],
      [[" + ".join(p), sum(len(FP[n]) for n in p), len({h for n in p for h in FP[n]})] for p in (NAMES[:1], ["baseline", "lighting", "language"], ["position", "combined"], NAMES)])

rows, deficit = [], []
for n in NAMES:
    need = {}
    for key in BOX:
        lo, hi = np.array(BOX[key]).T
        s = (hi - lo) / K
        need[key] = int(np.maximum(0, MIN_CELL - G[n][key]).sum())
        for j, i in itertools.product(range(K), range(K)):
            if G[n][key][j, i] < MIN_CELL:
                q = "{:.0f}" if key == "rect_light" else "{:.3f}"
                rows.append([n, key, i, j, *(q.format(v) for v in (lo[0] + i * s[0], lo[0] + (i + 1) * s[0], lo[1] + j * s[1], lo[1] + (j + 1) * s[1])), G[n][key][j, i], MIN_CELL - G[n][key][j, i]])
    need["wording"] = sum(max(0, MIN_REF - REF[n][p]) for p in ("blue cup", "blue object"))
    deficit.append([n, *need.values(), max(need.values())])
write("missing_cells", ["dataset", "factor", "i", "j", "x/intensity from", "x/intensity to", "y/kelvin from", "y/kelvin to", "episodes", "additional needed"], rows)
write("additional_episodes", ["dataset", "blue_cup", "pink_cup", "lighting", "wording", "lower bound (one episode can serve every factor)"], deficit)

T = 20_000  # how often would 50 random episodes meet the pose spec? (evaluation sampling, no settling)
s = sample_eval(T * 50)
hits = {}
for key in ("blue_cup", "pink_cup", "rect_light"):
    ij = cells(s[key], BOX[key], K)
    flat = np.repeat(np.arange(T), 50) * K * K + ij[:, 1] * K + ij[:, 0]
    hits[key] = np.bincount(flat, minlength=T * K * K).reshape(T, -1).min(1) >= MIN_CELL
write("random_sampling_chance", ["requirement", "chance that 50 random episodes meet it (%)"],
      [*([k, f"{100 * v.mean():.0f}"] for k, v in hits.items()), ["both cups", f"{100 * (hits['blue_cup'] & hits['pink_cup']).mean():.0f}"], ["all three", f"{100 * np.logical_and.reduce(list(hits.values())).mean():.0f}"]])

rows = []
for key in BOX:
    lo, hi = np.array(BOX[key]).T
    for j, i in itertools.product(range(K), range(K)):
        c, s = G["combined"][key][j, i], (hi - lo) / K
        if c < 5:
            rows.append([key, i, j, *(f"{v:.4g}" if key == "rect_light" else f"{v:.3f}" for v in (lo[0] + i * s[0], lo[0] + (i + 1) * s[0], lo[1] + j * s[1], lo[1] + (j + 1) * s[1])), c, max(0, 3 - c), 5 - c])
write("combined_thin_cells", ["factor", "i", "j", "x/intensity from", "x/intensity to", "y/kelvin from", "y/kelvin to", "episodes", "needed for 3", "needed for 5"], rows)

c = D["combined"]
joint = {tuple(a) + tuple(b) for a, b in zip(cells(c["blue_cup"], BOX["blue_cup"], K), cells(c["rect_light"], BOX["rect_light"], K)) if a[0] >= 0}
write("combined_joint_cells", ["blue-cup cell x lighting cell combinations present", "of"], [[len(joint), 81]])

for a, b in (("baseline", "position"), ("lighting", "combined")):
    x, y = ({tuple(v) for v in D[n]["rect_light"]} for n in (a, b))
    print(f"light settings shared by {a} and {b}: {len(x & y)} of 50")

rng = np.random.default_rng(1)  # own seed, so that changes above do not move this estimate
rows = []  # how many full-range top-up episodes until every cell of the combined set has >= 5
for extra in (0, 10, 20, 30, 40, 50):
    hit = 0
    for _ in range(10_000):
        s = sample_eval(extra) if extra else None
        g = {k: G["combined"][k] + (grid(s[k], BOX[k]) if extra else 0) for k in BOX}
        g["blue_cup"][2, 2] += 3
        g["pink_cup"][1, 0] += 3
        hit += all((v >= 5).all() for v in g.values())
    rows.append([extra, f"{100 * hit / 10_000:.0f}"])
write("topup_probability", ["full-range episodes after batches A and B", "chance that every cell has >= 5 (%)"], rows)

# ---- figures ----
INK, INK2 = "#191919", "#666666"
plt.rcParams.update({"font.size": 9, "text.color": INK, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2, "axes.edgecolor": "#c8c8c8", "font.family": "DejaVu Sans"})
RAMP = LinearSegmentedColormap.from_list("blue", ["#ffffff", "#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"])
VMAX, WARN = 20, "#dc3c3d"


def heat(ax, g, need):
    ny, nx = g.shape
    ax.pcolormesh(np.minimum(g, VMAX), cmap=RAMP, vmin=0, vmax=VMAX, edgecolors="white", linewidth=2)
    for j, i in itertools.product(range(ny), range(nx)):
        low = g[j, i] < need
        if low:
            ax.add_patch(Rectangle((i + .06, j + .06), .88, .88, fill=False, ec=WARN, lw=1.3))
        ax.text(i + .5, j + .5, f"{g[j, i]}" + ("*" if low else ""), ha="center", va="center", color="white" if g[j, i] >= 11 else INK)
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)


fig, axes = plt.subplots(4, 5, figsize=(11, 9), gridspec_kw={"height_ratios": [3, 3, 3, 1.1], "hspace": .42, "wspace": .12})
labels = {"blue_cup": "Blue cup start\ny (m)", "pink_cup": "Pink cup start\ny (m)", "rect_light": "Lighting\ncolor temp. (K)"}
for col, n in enumerate(NAMES):
    for row, key in enumerate(BOX):
        ax = axes[row, col]
        heat(ax, G[n][key], MIN_CELL)
        (x0, x1), (y0, y1) = BOX[key]
        fmt = "{:.0f}" if key == "rect_light" else "{:.2f}"
        ax.set_xticks([0, 3], [fmt.format(x0), fmt.format(x1)])
        ax.set_yticks([0, 3], [fmt.format(y0), fmt.format(y1)] if col == 0 else ["", ""])
        for lab, ha in zip(ax.get_xticklabels(), ("left", "right")):
            lab.set_ha(ha)
        for lab, va in zip(ax.get_yticklabels(), ("bottom", "top")):
            lab.set_va(va)
        ax.set_xlabel("intensity" if key == "rect_light" else "x (m)", labelpad=-7)
        if col == 0:
            ax.set_ylabel(labels[key], color=INK, labelpad=0)
    axes[0, col].set_title(n, fontweight="bold", fontsize=11)
    ax = axes[3, col]
    heat(ax, np.array([[REF[n]["blue cup"], REF[n]["blue object"]]]), MIN_REF)
    ax.set_xticks([.5, 1.5], ["by name", "by color"])
    ax.set_yticks([])
    if col == 0:
        ax.set_ylabel("Wording", color=INK, rotation=90, labelpad=22)
fig.suptitle("Episodes per cell of the public evaluation range (50 episodes per dataset)", x=.07, ha="left", y=.965, fontsize=12.5)
fig.text(.07, .035, f"Darker = more episodes (color stops at {VMAX}). Red outline and * = below the requirement: {MIN_CELL} per position or lighting cell, {MIN_REF} per wording.", color=INK2)
fig.subplots_adjust(left=.07, right=.99, top=.905, bottom=.1)
fig.savefig(HERE / "figures/fig1_coverage_all_datasets.png", dpi=200)

fig, axes = plt.subplots(1, 3, figsize=(11, 4.4), gridspec_kw={"width_ratios": [1, 1, .85], "wspace": .3})
for ax, n, title in ((axes[0], "baseline", "Cup starts: baseline\n(= lighting, language)"), (axes[1], "position", "Cup starts: position\n(= combined)")):
    for key, color, mk, lab in (("blue_cup", "#257de0", "o", "blue cup"), ("pink_cup", "#f47230", "^", "pink cup")):
        (x0, x1), (y0, y1) = BOX[key]
        ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, ec=color, lw=1.2, ls="--"))
        ax.scatter(*D[n][key].T, s=34, c=color, marker=mk, ec="white", lw=.8, label=lab, zorder=3)
    ax.set(xlim=(8.78, 9.22), ylim=(6.36, 6.60), xlabel="x (m)", ylabel="y (m)", aspect="equal")
    ax.set_title(title, loc="left", fontsize=10.5)
    ax.legend(loc="upper center", bbox_to_anchor=(.5, -.24), ncol=2, frameon=False)
ax = axes[2]
(x0, x1), (y0, y1) = BOX["rect_light"]
ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, ec=INK2, lw=1.2, ls="--"))
for n, color, mk, lab in (("baseline", "#257de0", "o", "baseline (same in language)"), ("lighting", "#f47230", "^", "lighting")):
    ax.scatter(*D[n]["rect_light"].T, s=34, c=color, marker=mk, ec="white", lw=.8, label=lab, zorder=3)
ax.set(xlim=(2200, 8300), ylim=(2800, 6700), xlabel="intensity", ylabel="color temperature (K)")
ax.set_title("Light per episode", loc="left", fontsize=10.5)
ax.legend(loc="upper center", bbox_to_anchor=(.5, -.16), frameon=False)
for ax in axes:
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(color="#efefef", lw=.7)
fig.suptitle("Start conditions of each episode; dashed = public evaluation range", x=.06, ha="left", fontsize=12.5)
fig.subplots_adjust(left=.06, right=.985, top=.84, bottom=.28)
fig.savefig(HERE / "figures/fig2_start_conditions.png", dpi=200)
