"""Deterministic bright-region detection; no model, centroid, or IoU."""
from __future__ import annotations

import argparse
import json
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import cv2
import numpy as np


@dataclass(frozen=True)
class Config:
    low: int = 120
    high: int = 180
    min_area: int = 4
    min_strong: int = 2
    close_size: int = 0
    select: str = "all"

    def validate(self):
        if not 1 <= self.low <= self.high <= 255:
            raise ValueError("Require 1 <= low <= high <= 255 for 8-bit input")
        if self.min_area < 1 or self.min_strong < 1:
            raise ValueError("Minimum area and strong-pixel count must be positive")
        if self.close_size < 0 or (self.close_size != 0 and self.close_size % 2 == 0):
            raise ValueError("close_size must be 0 or a positive odd integer")
        if self.select not in ("all", "brightest"):
            raise ValueError("select must be all or brightest")


def detect(gray: np.ndarray, cfg: Config = Config()):
    """Return regions and accepted foreground mask. Box endpoints are inclusive.

    Closing affects connectivity only. Area, brightness and box bounds are
    measured from real >= low pixels, never from synthetic closing pixels.
    The input is not modified; non-contiguous row strides are supported.
    """
    cfg.validate()
    if gray.ndim != 2 or gray.dtype != np.uint8 or gray.size == 0:
        raise ValueError("Expected a nonempty 2-D uint8 grayscale frame")
    low_mask = (gray >= cfg.low).astype(np.uint8)
    support = low_mask
    if cfg.close_size > 1:
        support = cv2.morphologyEx(
            low_mask, cv2.MORPH_CLOSE,
            np.ones((cfg.close_size, cfg.close_size), np.uint8),
        )
    n, labels = cv2.connectedComponents(support, connectivity=8, ltype=cv2.CV_32S)
    ys, xs = np.nonzero(low_mask)
    ids = labels[ys, xs]
    non_background = ids != 0
    ys, xs, ids = ys[non_background], xs[non_background], ids[non_background]
    values = gray[ys, xs]
    areas = np.bincount(ids, minlength=n)
    strong = np.bincount(ids[values >= cfg.high], minlength=n)
    sums = np.bincount(ids, weights=values, minlength=n).astype(np.int64)
    peaks = np.zeros(n, dtype=np.uint8)
    xmin = np.full(n, gray.shape[1], dtype=np.int32)
    ymin = np.full(n, gray.shape[0], dtype=np.int32)
    xmax = np.full(n, -1, dtype=np.int32)
    ymax = np.full(n, -1, dtype=np.int32)
    np.maximum.at(peaks, ids, values)
    np.minimum.at(xmin, ids, xs)
    np.minimum.at(ymin, ids, ys)
    np.maximum.at(xmax, ids, xs)
    np.maximum.at(ymax, ids, ys)
    accepted = np.flatnonzero((areas >= cfg.min_area) & (strong >= cfg.min_strong))
    regions = []
    for label in accepted:
        if label == 0:
            continue
        regions.append({
            "label": int(label),
            "bbox_xyxy": [int(xmin[label]), int(ymin[label]), int(xmax[label]), int(ymax[label])],
            "area": int(areas[label]), "strong_count": int(strong[label]),
            "peak": int(peaks[label]), "sum_gray": int(sums[label]),
        })
    regions.sort(key=lambda r: (-r["peak"], -r["sum_gray"], -r["area"],
                                r["bbox_xyxy"][0], r["bbox_xyxy"][1]))
    if cfg.select == "brightest":
        regions = regions[:1]
    keep = np.zeros(n, dtype=np.uint8)
    for region in regions:
        keep[region["label"]] = 255
    accepted_mask = keep[labels] & (low_mask * 255)
    return regions, accepted_mask


def letterbox(gray: np.ndarray, size: int = 640):
    """Fit the whole source into a square without cropping or stretching."""
    h, w = gray.shape
    scale = min(size / w, size / h)
    nw, nh = max(1, int(w * scale + 0.5)), max(1, int(h * scale + 0.5))
    ox, oy = (size - nw) // 2, (size - nh) // 2
    frame = np.zeros((size, size), dtype=np.uint8)
    interpolation = cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR
    frame[oy:oy + nh, ox:ox + nw] = cv2.resize(gray, (nw, nh), interpolation=interpolation)
    transform = {"source_width": w, "source_height": h, "resized_width": nw,
                 "resized_height": nh, "offset_x": ox, "offset_y": oy}
    return frame, transform


def source_box(box, transform):
    """Approximate inverse mapping, outward rounded; not a native-resolution detection."""
    t = transform
    sx = t["source_width"] / t["resized_width"]
    sy = t["source_height"] / t["resized_height"]
    x1, y1, x2, y2 = box
    return [max(0, math.floor((x1 - t["offset_x"]) * sx)),
            max(0, math.floor((y1 - t["offset_y"]) * sy)),
            min(t["source_width"] - 1, math.ceil((x2 + 1 - t["offset_x"]) * sx) - 1),
            min(t["source_height"] - 1, math.ceil((y2 + 1 - t["offset_y"]) * sy) - 1)]


def write_image(path: Path, data: np.ndarray):
    ok, encoded = cv2.imencode(path.suffix, data)
    if not ok:
        raise RuntimeError(f"Cannot encode {path}")
    encoded.tofile(str(path))


def annotate(frame, regions):
    view = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
    for index, region in enumerate(regions, 1):
        x1, y1, x2, y2 = region["bbox_xyxy"]
        cv2.rectangle(view, (x1, y1), (x2, y2), (60, 255, 80), 1)
        cv2.putText(view, f"{index}: {x2-x1+1}x{y2-y1+1}",
                    (max(0, x1-5), max(12, y1-7)), cv2.FONT_HERSHEY_SIMPLEX,
                    0.4, (60, 255, 80), 1, cv2.LINE_AA)
    return view


def make_panel(name, frame, mask, regions):
    panel = np.full((800, 480, 3), (28, 24, 22), dtype=np.uint8)
    def label(text, xy, scale=0.55, color=(230, 230, 230)):
        cv2.putText(panel, text, xy, cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1, cv2.LINE_AA)
    label(f"{name} | 640 x 640 | {len(regions)} region(s)", (12, 26))
    panel[40:520] = cv2.resize(annotate(frame, regions), (480, 480), interpolation=cv2.INTER_AREA)
    label("Target crop (nearest)", (12, 544), 0.5)
    label("Accepted pixels", (252, 544), 0.5)
    if regions:
        x1, y1, x2, y2 = regions[0]["bbox_xyxy"]
        side = max(32, x2-x1+17, y2-y1+17)
        # This crop positioning is presentation only, not target-center detection.
        left, top = max(0, x1-8), max(0, y1-8)
        right, bottom = min(frame.shape[1], left+side), min(frame.shape[0], top+side)
        crop = frame[top:bottom, left:right]
        binary = mask[top:bottom, left:right]
        panel[556:780, 8:232] = cv2.cvtColor(cv2.resize(crop, (224, 224), interpolation=cv2.INTER_NEAREST), cv2.COLOR_GRAY2BGR)
        panel[556:780, 248:472] = cv2.cvtColor(cv2.resize(binary, (224, 224), interpolation=cv2.INTER_NEAREST), cv2.COLOR_GRAY2BGR)
        label(f"box=({x1},{y1})-({x2},{y2}) area={regions[0]['area']}", (12, 795), 0.42)
    return panel


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("images", nargs="*", default=["hw1.jpg", "hw2.jpg", "hw3.jpg"])
    parser.add_argument("--out", default="results")
    parser.add_argument("--low", type=int, default=120)
    parser.add_argument("--high", type=int, default=180)
    parser.add_argument("--min-area", type=int, default=4)
    parser.add_argument("--min-strong", type=int, default=2)
    parser.add_argument("--close-size", type=int, default=0)
    parser.add_argument("--select", choices=("all", "brightest"), default="all")
    parser.add_argument("--repeat", type=int, default=20, help="Detector-only timing repeats; 0 disables")
    args = parser.parse_args()
    cfg = Config(args.low, args.high, args.min_area, args.min_strong, args.close_size, args.select)
    cfg.validate()
    if args.repeat < 0:
        parser.error("--repeat must be nonnegative")
    cv2.setNumThreads(1)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    report = {"config": asdict(cfg), "opencv_version": cv2.__version__,
              "coordinates": "zero-based, inclusive xyxy, 640x640 letterboxed frame",
              "timing_note": "Current host, Python detector only; NOT an RK3588 benchmark",
              "images": []}
    panels = []
    for filename in args.images:
        path = Path(filename)
        gray = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
        if gray is None:
            raise ValueError(f"Cannot read {path}")
        frame, transform = letterbox(gray)
        regions, mask = detect(frame, cfg)
        times = []
        for _ in range(args.repeat):
            start = time.perf_counter()
            detect(frame, cfg)
            times.append((time.perf_counter()-start)*1000)
        for region in regions:
            region["source_bbox_approx_xyxy"] = source_box(region["bbox_xyxy"], transform)
        row = {"file": path.name, "transform": transform, "peak_640": int(frame.max()),
               "regions": regions}
        if times:
            row["host_detector_ms"] = {"p50": float(np.percentile(times, 50)),
                                       "p95": float(np.percentile(times, 95))}
        report["images"].append(row)
        write_image(out / f"{path.stem}_640_gray.png", frame)
        write_image(out / f"{path.stem}_mask.png", mask)
        write_image(out / f"{path.stem}_detected.png", annotate(frame, regions))
        panels.append(make_panel(path.name, frame, mask, regions))
        print(json.dumps(row, ensure_ascii=False))
    write_image(out / "comparison.png", np.concatenate(panels, axis=1))
    (out / "detections.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
