#!/usr/bin/env python3
"""Check Section 4 against its sources: evaluation file, specs, tables, figures and git. Exits 1 on the first failure."""
import ast
import csv
import re
import subprocess
from pathlib import Path

from PIL import Image
from rdflib import Graph, Namespace

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
CP = Namespace("http://taica.course/cp/ontology#")
md = (HERE / "section4_data_quality.md").read_text()
plain = md.replace("**", "")
table = lambda n: list(csv.DictReader(open(HERE / f"tables/{n}.csv")))
done = []


def check(what, condition):
    if not condition:
        raise SystemExit(f"FAILED: {what}")
    done.append(what)


# Specs equal the evaluation file.
src = (ROOT / "eval/cup_stacking_eval.py").read_text()
g = Graph()
for f in (ROOT / "my_specs/cup_stacking").glob("*.ttl"):
    g.parse(f)
num = lambda s, p: float(g.value(s, CP[p]))
for cup in ("blue_cup", "pink_cup"):
    x, y = map(float, re.search(rf'{cup}: RigidObjectCfg.*?pos=\(([\d.]+), ([\d.]+)', src, re.S).groups())
    rng = ast.literal_eval(re.search(rf'"{cup}": (\{{\s*"x".*?\}})', src, re.S)[1])
    req = next(r for r in g.subjects(CP.minEpisodesPerCell) if (o := g.value(r, CP.hasTaskObject)) and str(g.value(o, CP.name)) == cup)
    area = g.value(req, CP.hasAreaConfiguration)
    for axis, c in (("X", x), ("Y", y)):
        for end, d in zip(("Min", "Max"), rng[axis.lower()]):
            check(f"{cup} area{axis}{end}", abs(num(area, f"area{axis}{end}") - (c + d)) < 1e-9)
light = next(g.subjects(CP.lightName))
for key, prop in (("intensity_range", "intensity"), ("color_temperature_range", "colorTemperature")):
    lo, hi = ast.literal_eval(re.search(rf"{key}=(\([^)]*\))", src)[1])
    check(key, (num(light, prop + "Min"), num(light, prop + "Max")) == (lo, hi))
refs = ast.literal_eval(re.search(r"object_references.*?= (\{.*?\n    \})", src, re.S)[1])
check("phrases", {str(o) for o in g.objects(None, CP.phrase)} == {p for v in refs.values() for p in v.values()})

# Every number in the tables of the report.
share = {r["dataset"]: r["all axes %"] for r in table("expected_eval_coverage")}
for r in table("coverage_summary"):
    v = list(r.values())
    check(f"{v[0]} coverage row", f"| {v[0]} | {v[3]}/9 | {v[4]}/9 | {v[5]}/9 | {v[8]}/2 ({v[6]} / {v[7]}) | {share[v[0]]} % |" in plain)
    check(f"{v[0]} size", re.search(rf"^\| {v[0]} \|.*\| {v[1]} \| {int(v[2]):,} \|$", plain, re.M))
for r in table("integrity"):
    v = list(r.values())
    check(f"{v[0]} integrity", v[1] == "v3.0" and v[2] == "60" and set(v[3:7]) == {"True"} and v[7] == "50/50")
miss = [r for r in table("missing_cells") if r["dataset"] == "combined"]
check("same gaps in position", [list(r.values())[1:] for r in miss] == [list(r.values())[1:] for r in table("missing_cells") if r["dataset"] == "position" and r["factor"] != "rect_light"])
check("two gaps", len(miss) == 2)
for r in miss:
    v = list(r.values())
    check(f"gap {v[1]}", f"| {v[1][:4]} | {v[4]}–{v[5]} | {v[6]}–{v[7]} | {v[8]} | {v[9]} |" in plain)
groups = [(r["episodes"], r["distinct trajectories"]) for r in table("trajectory_groups")]
check("trajectory groups", groups == [("50", "50"), ("150", "50"), ("100", "50"), ("250", "100")])
bound = {r["dataset"]: int(list(r.values())[-1]) for r in table("additional_episodes")}
check("lower bounds", bound == {"baseline": 24, "position": 22, "lighting": 24, "language": 24, "combined": 1})
check("random sampling 8 %", table("random_sampling_chance")[-1]["chance that 50 random episodes meet it (%)"] == "8")
check("87 % after 50 more", list(table("topup_probability")[-1].values()) == ["50", "87"])
check("33 of 81", list(table("combined_joint_cells")[0].values()) == ["33", "81"])
check("expected covered runs", round(float(share["combined"]) / 2) == 41 and all(float(share[n]) / 2 < 2.5 for n in share if n != "combined"))
s = {(r["dataset"], r["factor"], r["grid"]): r for r in table("sensitivity")}
check("minimum of 5", [s["position", c, "3x3"]["min 5"] for c in ("blue_cup", "pink_cup")] == ["4/9", "6/9"])
check("5 mm tolerance", [s["position", c, "3x3 +5mm"]["min 3"] for c in ("blue_cup", "pink_cup")] == ["9/9", "8/9"])
check("baseline gaps at every grid and minimum", all(any(eval(s["baseline", f, k][m]) < 1 for f in ("blue_cup", "pink_cup", "rect_light")) for k in ("2x2", "3x3", "4x4") for m in ("min 1", "min 2", "min 3", "min 5")))
px = {(r["dataset"], r["camera"]): float(r["mean pixel difference to paired set"] or 0) for r in table("camera_images")}
check("camera differences", [f"{px[k]:.1f}" for k in (("lighting", "front"), ("lighting", "wrist"), ("language", "front"))] == ["5.8", "1.5", "0.8"] and round(px["language", "wrist"] + 1e-9, 1) in (1.0, 1.1))

# Links, images, git.
for doc in ("section4_data_quality.md", "README.md"):
    text = (HERE / doc).read_text()
    for link in re.findall(r"\]\((?!http)([^)#]+)\)", text):
        check(f"{doc} -> {link}", (HERE / link).is_file())
    for path in re.findall(r"reports/data_quality/[\w./]+\.(?:sh|py)", text):
        check(f"{doc} -> {path}", (ROOT / path).is_file())
for image in [*HERE.glob("figures/*"), *HERE.glob("video_check/*"), *HERE.glob("results/*/figures/*")]:
    Image.open(image).verify()
check("images readable", len(list(HERE.glob("results/*/figures/*.png"))) == 15)
git = lambda *a: subprocess.run(["git", "-C", str(ROOT), *a], capture_output=True, text=True, check=True).stdout.split("\n")
changed = {line for line in git("diff", "--name-only", "origin/main") + git("ls-files", "--others", "--exclude-standard") if line}
check("only our own folders differ from origin/main", all(p.startswith(("my_specs/cup_stacking/", "reports/data_quality/")) for p in changed))
print(f"{len(done)} checks passed; section 4 has {len(re.sub(r'[|*#`-]', ' ', md).split())} words")
