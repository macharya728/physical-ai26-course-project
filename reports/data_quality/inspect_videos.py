#!/usr/bin/env python3
"""Camera frames for visual inspection, read by seeking in the published videos (no full download).

    uv run --no-sync --with av,pillow python reports/data_quality/inspect_videos.py finals <dataset> [front|wrist]
    uv run --no-sync --with av,pillow python reports/data_quality/inspect_videos.py strip <dataset> <episode> [...]
    uv run --no-sync --with av,pillow python reports/data_quality/inspect_videos.py pixels
    uv run --no-sync --with av,pillow python reports/data_quality/inspect_videos.py figure

figure: figures/fig3_camera_frames.jpg. pixels: brightness and tint of all first frames -> tables/camera_images.csv. finals: last frame of all 50 episodes. strip: 8 moments of each episode, front above wrist. Output: video_check/
"""
import csv
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import av
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from PIL import Image, ImageDraw

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
REV = dict(line.split() for line in (HERE / "download.sh").read_text().splitlines() if len(line.split()) == 2 and len(line.split()[1]) == 40)
W, H = 320, 240


def episodes(name):
    root = ROOT / f"datasets/Remy0903/franka_cup_stacking_v2_{name}/meta/episodes"
    t = pa.concat_tables([pq.read_table(p) for p in sorted(root.glob("**/*.parquet"))])
    return t.select([c for c in t.column_names if c.startswith("videos/") or c in ("episode_index", "length", "tasks")]).to_pylist()


class Video:
    """Frames of one camera of one dataset, by episode and frame index."""

    def __init__(self, name, cam):
        self.name, self.key, self.open = name, f"observation.images.{cam}", {}

    def frame(self, ep, index):
        for attempt in range(4):  # a dropped connection ends the stream early: reopen and retry
            try:
                image = self._read(ep, index)
            except av.FFmpegError:
                image = None
            if image is not None:
                return image
            self.open.clear()
        raise RuntimeError(f"{self.name} {self.key}: no frame {index} of episode {ep['episode_index']}")

    def _read(self, ep, index):
        k = f"videos/{self.key}/"
        f = ep[k + "file_index"]
        if f not in self.open:
            url = f"https://huggingface.co/datasets/Remy0903/franka_cup_stacking_v2_{self.name}/resolve/{REV[self.name]}/videos/{self.key}/chunk-000/file-{f:03d}.mp4"
            self.open[f] = av.open(url, options={"seekable": "1", "multiple_requests": "1"})
        c = self.open[f]
        s = c.streams.video[0]
        t = ep[k + "from_timestamp"] + index / 60
        c.seek(max(0, int((t - 0.001) / s.time_base)), stream=s)
        for fr in c.decode(s):
            if fr.time >= t - 1 / 120:
                assert abs(fr.time - t) < 1 / 60, (fr.time, t)
                return fr.to_image()


def sheet(images, labels, cols, path, crop=False):
    rows = -(-len(images) // cols)
    out = Image.new("RGB", (cols * W, rows * H))
    for n, (im, lab) in enumerate(zip(images, labels)):
        im = im.crop((130, 140, 390, 335)).resize((W, H)) if crop else im.resize((W, H))
        ImageDraw.Draw(im).text((5, 4), lab, fill="white", stroke_width=2, stroke_fill="black", font_size=20)
        out.paste(im, (n % cols * W, n // cols * H))
    path.parent.mkdir(exist_ok=True)
    out.save(path, quality=85)
    print(path)


def pixels(names=("baseline", "position", "lighting", "language", "combined")):
    """First frame of every episode: brightness and red/blue ratio per dataset, and difference between paired datasets."""
    jobs = [(n, c) for n in names for c in ("front", "wrist")]

    def read(job):
        v = Video(*job)
        return np.stack([np.asarray(v.frame(e, 0).resize((W, H)), float) for e in episodes(job[0])])

    with ThreadPoolExecutor(len(jobs)) as pool:
        img = dict(zip(jobs, pool.map(read, jobs)))
    with open(HERE / "tables/camera_images.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["dataset", "camera", "brightness min", "brightness max", "red/blue min", "red/blue max", "mean pixel difference to paired set", "paired set"])
        for (n, c), a in img.items():
            light, tint = a.mean((1, 2, 3)), a[..., 0].mean((1, 2)) / a[..., 2].mean((1, 2))
            pair = {"lighting": "baseline", "language": "baseline", "combined": "position"}.get(n)
            w.writerow([n, c, *(f"{x:.1f}" for x in (light.min(), light.max())), *(f"{x:.2f}" for x in (tint.min(), tint.max())),
                        f"{np.abs(a - img[pair, c]).mean():.2f}" if pair else "", pair or ""])
    print((HERE / "tables/camera_images.csv").read_text())


def figure():
    """Figure 4.2: one demonstration in both cameras, and the lighting extremes."""
    ep = episodes("baseline")[0]
    t = pq.read_table(ROOT / "datasets/Remy0903/franka_cup_stacking_v2_lighting/data", columns=["episode_index", "frame_index", "lighting.rect_light"])
    light = np.array(t.column(2).to_pylist())[t.column(1).to_numpy() == 0]
    picks = [("dimmest", light[:, 0].argmin()), ("brightest", light[:, 0].argmax()), ("warmest", light[:, 1].argmin()), ("coolest", light[:, 1].argmax())]
    idx = [0, round(.43 * ep["length"]), round(.71 * ep["length"]), ep["length"] - 1]
    front, wrist, lit = Video("baseline", "front"), Video("baseline", "wrist"), Video("lighting", "front")
    leps = episodes("lighting")
    ims = [front.frame(ep, i).crop((130, 60, 450, 300)) for i in idx] + [wrist.frame(ep, i) for i in idx] + [lit.frame(leps[int(n)], 0) for _, n in picks]
    labels = [f"front {i / 60:.1f} s" for i in idx] + [f"wrist {i / 60:.1f} s" for i in idx] + [f"{w}: {light[n][0]:.0f}, {light[n][1]:.0f} K" for w, n in picks]
    sheet(ims, labels, 4, HERE / "figures/fig3_camera_frames.jpg")


if sys.argv[1] == "figure":
    figure()
    sys.exit()
if sys.argv[1] == "pixels":
    pixels()
    sys.exit()
mode, name, *rest = sys.argv[1:]
eps = episodes(name)
if mode == "finals":
    cam = rest[0] if rest else "front"
    v = Video(name, cam)
    sheet([v.frame(e, e["length"] - 1) for e in eps], [str(e["episode_index"]) for e in eps], 10, HERE / f"video_check/finals_{name}_{cam}.jpg", crop=cam == "front")
elif mode == "strip":
    cams = {c: Video(name, c) for c in ("front", "wrist")}
    for n in map(int, rest):
        idx = [round(q * (eps[n]["length"] - 1) / 7) for q in range(8)]
        sheet([v.frame(eps[n], i) for v in cams.values() for i in idx], [f"{c} {i / 60:.1f}s" for c in cams for i in idx], 8, HERE / f"video_check/strip_{name}_ep{n:02d}.jpg")
