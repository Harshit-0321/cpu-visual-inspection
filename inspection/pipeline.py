"""The steps behind the CLI: fit, calibrate, scratch sanity check and held-out evaluation."""
from __future__ import annotations

import json
import platform
import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from . import detectors
from .config import resolve
from .data import category_dir, data_source, load_splits, read_image, read_mask
from .metrics import StreamingPixelAP, image_auroc
from .preprocess import foreground_mask
from .scoring import FLAG, PASS, REVIEW, compute_cutoffs
from .viz import example_figure, heatmap_overlay, save_png


# ---------------------------------------------------------------------------
# Where things are written. Real and synthetic runs never share a folder.
# ---------------------------------------------------------------------------
@dataclass
class Workspace:
    config: dict
    data_root: Path
    source: str          # "mvtec_ad" or "synthetic"

    @classmethod
    def create(cls, config: dict, data_root: str | Path) -> "Workspace":
        return cls(config=config, data_root=Path(data_root), source=data_source(data_root))

    @property
    def artifacts(self) -> Path:
        return resolve(self.config["artifacts_dir"]) / self.source

    @property
    def splits_csv(self) -> Path:
        return self.artifacts / "splits.csv"

    @property
    def models_dir(self) -> Path:
        return self.artifacts / "models"

    @property
    def reports(self) -> Path:
        return resolve(self.config["reports_dir"]) / self.source

    @property
    def outputs(self) -> Path:
        return resolve(self.config["outputs_dir"]) / self.source

    @property
    def label(self) -> str:
        return "SYNTHETIC DATA - workflow check, not a benchmark" if self.source == "synthetic" else "MVTec AD capsule (real data)"

    def splits(self) -> pd.DataFrame:
        if not self.splits_csv.exists():
            raise FileNotFoundError(f"{self.splits_csv} not found. Run 'inspect-data' first.")
        return load_splits(self.splits_csv)

    def subset(self, name: str) -> pd.DataFrame:
        df = self.splits()
        return df[df["subset"] == name].sort_values("image_id").reset_index(drop=True)

    def path(self, relpath: str) -> Path:
        return category_dir(self.data_root, self.config["category"]) / relpath


# ---------------------------------------------------------------------------
# Fit: build the reference image / memory bank from FIT images only
# ---------------------------------------------------------------------------
def fit(ws: Workspace, method: str) -> dict:
    rows = ws.subset("fit")
    det = detectors.build(method, ws.config)
    t0 = time.perf_counter()
    if method == "ensemble":   # no images of its own: combines already fitted + calibrated members
        det.fit([], models_dir=ws.models_dir)
    else:
        images = [read_image(ws.path(p)) for p in rows["relpath"]]
        t0 = time.perf_counter()
        det.fit(images, image_ids=list(rows["image_id"]))
    det.fit_info["fit_seconds"] = round(time.perf_counter() - t0, 2)
    det.fit_info["data_source"] = ws.source
    det.save(ws.models_dir / method)
    return det.fit_info


# ---------------------------------------------------------------------------
# Calibrate: score held-out GOOD validation images, choose cutoffs, freeze them
# ---------------------------------------------------------------------------
def calibrate(ws: Workspace, method: str) -> dict:
    if method == "ensemble":   # (re)assemble from the members' current frozen cutoffs
        fit(ws, method)
    det = detectors.load(method, ws.models_dir)
    rows = ws.subset("val")
    scores, max_map = [], 0.0
    for p in rows["relpath"]:
        res = det.inspect(read_image(ws.path(p)))
        scores.append(res.score)
        max_map = max(max_map, float(res.anomaly_map[res.valid_mask].max()))
    c = ws.config["cutoffs"]
    cutoffs = compute_cutoffs(scores, c["review_percentile"], c["flag_percentile"])
    # Heatmap colours: 0 = blue, the largest value ever seen on a good validation image = red.
    det.set_cutoffs(cutoffs, display_range=[0.0, max_map])
    det.fit_info["calibrated_on"] = f"{len(scores)} validation images ({ws.source})"
    det.save(ws.models_dir / method)

    ws.reports.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"image_id": rows["image_id"], "model": method, "score": scores}).to_csv(
        ws.reports / f"validation_scores_{method}.csv", index=False
    )
    return {"cutoffs": cutoffs.as_dict(), "display_range": det.display_range, "val_scores": scores, "version": det.version}


# ---------------------------------------------------------------------------
# Scratch sanity check (uses a validation image, never a test image)
# ---------------------------------------------------------------------------
def add_synthetic_scratch(bgr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Draw a thin light diagonal line on the orange half of the capsule. Returns (image, edited-pixel mask)."""
    mask_fg, _ = foreground_mask(bgr)
    ys, xs = np.nonzero(mask_fg)
    x0, x1, y0, y1 = xs.min(), xs.max(), ys.min(), ys.max()
    w, h = x1 - x0, y1 - y0
    p1 = (int(x0 + 0.62 * w), int(y0 + 0.25 * h))
    p2 = (int(x0 + 0.72 * w), int(y0 + 0.65 * h))
    out = bgr.copy()
    cv2.line(out, p1, p2, (225, 225, 225), 3, cv2.LINE_AA)
    edited = np.zeros(bgr.shape[:2], np.uint8)
    cv2.line(edited, p1, p2, 255, 3)
    return out, edited > 0


def sanity_scratch(ws: Workspace, methods: list[str]) -> dict:
    row = ws.subset("val").iloc[0]
    good = read_image(ws.path(row["relpath"]))
    scratched, edited = add_synthetic_scratch(good)
    near = cv2.dilate(edited.astype(np.uint8), np.ones((31, 31), np.uint8)) > 0  # within ~15 px of the line
    results = {"image_id": row["image_id"], "methods": {}}
    for m in methods:
        det = detectors.load(m, ws.models_dir)
        r_good, r_scr = det.inspect(good), det.inspect(scratched)
        full = r_scr.map_in_original()
        peak_y, peak_x = np.unravel_index(np.argmax(full), full.shape)
        crop_region = np.zeros_like(near)
        t = r_scr.transform
        crop_region[max(t.y0, 0) : t.y0 + t.crop_h, max(t.x0, 0) : t.x0 + t.crop_w] = True
        top = full >= np.quantile(full[crop_region], 0.99)  # hottest 1% of the crop
        top &= crop_region
        info = {
            "score_good": r_good.score,
            "score_scratched": r_scr.score,
            "scored_higher": bool(r_scr.score > r_good.score),
            "peak_xy": [int(peak_x), int(peak_y)],
            "peak_within_15px_of_scratch": bool(near[peak_y, peak_x]),
            "hottest_1pct_pixels_near_scratch": float((top & near).sum() / max(top.sum(), 1)),
            "recommendation_good": det.recommend(r_good.score) if det.cutoffs else "not calibrated",
            "recommendation_scratched": det.recommend(r_scr.score) if det.cutoffs else "not calibrated",
        }
        results["methods"][m] = info
        rng = det.display_range or [0.0, float(max(r_good.anomaly_map.max(), r_scr.anomaly_map.max()))]
        save_png(ws.outputs / "sanity" / f"scratch_{m}.png", np.hstack([
            heatmap_overlay(good, r_good.map_in_original(), rng),
            heatmap_overlay(scratched, full, rng),
        ]))
    ws.reports.mkdir(parents=True, exist_ok=True)
    (ws.reports / "sanity_scratch.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    return results


# ---------------------------------------------------------------------------
# Photo-quality gate: reference from FIT images, then measured on validation and test conditions
# ---------------------------------------------------------------------------
def fit_quality(ws: Workspace) -> dict:
    from . import quality
    rows = ws.subset("fit")
    ref = quality.reference([read_image(ws.path(p)) for p in rows["relpath"]])
    quality.save_reference(ref, ws.models_dir / "quality_reference.json")
    return ref


def quality_report(ws: Workspace) -> dict:
    """How often the gate asks for a retake, per subset and stress condition. Detector scores are not involved."""
    from . import quality
    ref = quality.load_reference(ws.models_dir / "quality_reference.json") or fit_quality(ws)
    qs = ws.config["quality"]
    out = {"reference": ref, "settings": qs, "results": {}}
    sets = [("validation (good)", ws.subset("val"), None)]
    test = ws.subset("test")
    sets += [(f"test / {c}", test, spec) for c, spec in
             [("clean", None)] + list(ws.config["evaluation"]["stress_tests"].items())]
    for name, rows, spec in sets:
        flagged = {"good": [0, 0], "defect": [0, 0]}
        reasons: dict[str, int] = {}
        for _, r in rows.iterrows():
            q = quality.check(perturb(read_image(ws.path(r["relpath"])), spec), ref, qs)
            k = "defect" if r["is_anomalous"] else "good"
            flagged[k][1] += 1
            if not q["ok"]:
                flagged[k][0] += 1
                for i in q["issues"]:
                    key = i.split(".")[0]
                    reasons[key] = reasons.get(key, 0) + 1
        out["results"][name] = {"retake_good": flagged["good"], "retake_defect": flagged["defect"], "reasons": reasons}
    ws.reports.mkdir(parents=True, exist_ok=True)
    (ws.reports / "quality_gate.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    L = ["# Photo-quality gate", "",
         f"Reference from {ref['n_images']} fit images: sharpness min {ref['sharpness']['min']:.1f}, "
         f"background brightness {ref['brightness']['min']:.1f}-{ref['brightness']['max']:.1f}. "
         f"Retake if sharpness < {qs['sharpness_ratio_min']} x min, or brightness outside the range +/- {qs['brightness_margin']:.0%}.",
         "", "| images | good photos asked to retake | defect photos asked to retake | reasons |", "|---|---|---|---|"]
    for name, v in out["results"].items():
        L.append(f"| {name} | {_frac(v['retake_good'])} | {_frac(v['retake_defect'])} | "
                 + (", ".join(f"{k}: {n}" for k, n in v["reasons"].items()) or "none") + " |")
    (ws.reports / "quality_gate.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    return out


# ---------------------------------------------------------------------------
# Evaluation on the official test split
# ---------------------------------------------------------------------------
def perturb(bgr: np.ndarray, spec: dict | None) -> np.ndarray:
    """Controlled stress conditions. Settings come from the config and are fixed in advance."""
    if spec is None:
        return bgr
    if spec["kind"] == "gaussian_blur":
        return cv2.GaussianBlur(bgr, (0, 0), sigmaX=float(spec["sigma"]))
    if spec["kind"] == "brightness":
        return cv2.convertScaleAbs(bgr, alpha=float(spec["factor"]), beta=0)
    raise ValueError(f"Unknown stress test {spec}")


def cpu_name() -> str:
    try:
        if platform.system() == "Linux":
            for line in Path("/proc/cpuinfo").read_text().splitlines():
                if line.startswith("model name"):
                    return line.split(":", 1)[1].strip()
        return platform.processor() or platform.machine()
    except Exception:
        return platform.machine()


def _summarise(df: pd.DataFrame) -> dict:
    good, bad = df[df.is_anomalous == 0], df[df.is_anomalous == 1]
    caught = bad.recommendation.isin([REVIEW, FLAG])
    out = {
        "n_good": int(len(good)),
        "n_defect": int(len(bad)),
        "defect_recall_review_or_flag": [int(caught.sum()), int(len(bad))],
        "defect_recall_flag": [int((bad.recommendation == FLAG).sum()), int(len(bad))],
        "good_sent_to_review_or_flag": [int(good.recommendation.isin([REVIEW, FLAG]).sum()), int(len(good))],
        "good_flagged": [int((good.recommendation == FLAG).sum()), int(len(good))],
        "image_auroc": image_auroc(df.score, df.is_anomalous),
        "per_defect": {},
    }
    for d, g in bad.groupby("defect_type"):
        out["per_defect"][d] = {
            "tested": int(len(g)),
            "missed_pass": int((g.recommendation == PASS).sum()),
            "review": int((g.recommendation == REVIEW).sum()),
            "flag": int((g.recommendation == FLAG).sum()),
        }
    return out


def _timing(df: pd.DataFrame) -> dict:
    t = {}
    for col in ("decode_ms", "preprocess_ms", "model_ms", "total_ms"):
        t[col] = {"median": float(df[col].median()), "p95": float(df[col].quantile(0.95))}
    return t


def evaluate(ws: Workspace, methods: list[str], with_stress: bool = True) -> dict:
    ev = ws.config["evaluation"]
    test = ws.subset("test")
    conditions = {"clean": None}
    if with_stress:
        conditions.update(ev["stress_tests"])

    all_rows, summary = [], {"data_source": ws.source, "label": ws.label, "methods": {}}
    for method in methods:
        det = detectors.load(method, ws.models_dir)
        if det.cutoffs is None:
            raise RuntimeError(f"{method} has no frozen cutoffs. Run 'calibrate' before 'evaluate'.")
        # Warm-up: the first calls allocate memory / build caches and are not timed.
        for p in test["relpath"][: int(ev["warmup_images"])]:
            det.inspect(read_image(ws.path(p)))

        msum = {"version": det.version, "frozen_settings": det.settings, "cutoffs": det.cutoffs,
                "display_range": det.display_range, "conditions": {}}
        for cond, spec in conditions.items():
            rows, kept = [], []
            for _, r in test.iterrows():
                t0 = time.perf_counter()
                img = read_image(ws.path(r["relpath"]))
                decode_ms = (time.perf_counter() - t0) * 1000
                img = perturb(img, spec)
                res = det.inspect(img)
                rows.append({
                    "image_id": r["image_id"], "split": "test", "condition": cond,
                    "defect_type": r["defect_type"],
                    "ground_truth": "good" if r["is_anomalous"] == 0 else "defect",
                    "is_anomalous": int(r["is_anomalous"]),
                    "model": method, "model_version": det.version,
                    "score": res.score, "recommendation": det.recommend(res.score),
                    "decode_ms": decode_ms, **res.timings_ms,
                })
                kept.append((r, res))
            df = pd.DataFrame(rows)
            s = _summarise(df)
            s["pixel_ap_all_test_images"], s["pixel_ap_defective_only"] = _pixel_ap(ws, kept, int(ev["pixel_ap_bins"]))
            if cond == "clean":
                s["timing_ms"] = _timing(df)
                s["examples"] = _examples(ws, det, df, kept)
            msum["conditions"][cond] = s
            all_rows.append(df)
        summary["methods"][method] = msum

    summary["environment"] = {
        "cpu": cpu_name(), "platform": platform.platform(), "python": platform.python_version(),
        "torch_threads": _torch_threads(),
        "timing_boundaries": "decode_ms = file read + decode; preprocess_ms = foreground mask + crop + resize; "
                             "model_ms = difference map or CNN features + nearest-neighbour search + image score; "
                             "total_ms = preprocess_ms + model_ms (detector call). Warm-up images not timed.",
    }
    ws.reports.mkdir(parents=True, exist_ok=True)
    results = pd.concat(all_rows, ignore_index=True)
    results.to_csv(ws.reports / "results_per_image.csv", index=False)
    (ws.reports / "metrics.json").write_text(json.dumps(summary, indent=2, default=float), encoding="utf-8")
    (ws.reports / "results.md").write_text(render_markdown(summary), encoding="utf-8")
    return summary


def _torch_threads():
    try:
        import torch
        return int(torch.get_num_threads())
    except Exception:
        return None


def _pixel_ap(ws: Workspace, kept, bins: int):
    """Pixel AP at the masks' own resolution. Good images contribute only negative pixels."""
    maps = [res.masked_map() for _, res in kept]
    lo, hi = min(float(m.min()) for m in maps), max(float(m.max()) for m in maps)
    ap_all, ap_def = StreamingPixelAP(lo, hi, bins), StreamingPixelAP(lo, hi, bins)
    for (r, res), m in zip(kept, maps):
        full = res.transform.to_original(m)
        mask = read_mask(ws.path(r["mask_relpath"]) if r["mask_relpath"] else None, full.shape)
        ap_all.add(full, mask)
        if r["is_anomalous"]:
            ap_def.add(full, mask)
    return ap_all.value(), ap_def.value()


def _examples(ws: Workspace, det, df: pd.DataFrame, kept) -> dict:
    """Pick a correct detection, a false alarm and a missed defect (or the borderline case if none occurred)."""
    by_id = {r["image_id"]: (r, res) for r, res in kept}
    good, bad = df[df.is_anomalous == 0], df[df.is_anomalous == 1]
    picks = {}
    hits = bad[bad.recommendation != PASS]
    if len(hits):
        picks["correct_detection"] = (hits.sort_values("score").iloc[len(hits) // 2], "median-scoring detected defect")
    fa = good[good.recommendation != PASS]
    if len(fa):
        picks["false_alarm"] = (fa.sort_values("score").iloc[-1], "highest-scoring good image sent to Review/Flag")
    elif len(good):
        picks["borderline_good"] = (good.sort_values("score").iloc[-1], f"no false alarms among {len(good)} good images; highest-scoring good image shown")
    miss = bad[bad.recommendation == PASS]
    if len(miss):
        picks["missed_defect"] = (miss.sort_values("score").iloc[0], "lowest-scoring missed defect")
    elif len(bad):
        picks["borderline_defect"] = (bad.sort_values("score").iloc[0], f"no misses among {len(bad)} defects; lowest-scoring defect shown")

    out = {}
    for kind, (row, why) in picks.items():
        r, res = by_id[row.image_id]
        img = read_image(ws.path(r["relpath"]))
        mask = read_mask(ws.path(r["mask_relpath"]) if r["mask_relpath"] else None, img.shape[:2])
        path = ws.outputs / "examples" / f"{det.method}_{kind}.png"
        example_figure(path, img, res.map_in_original(), det.display_range, mask, [
            f"[{ws.label}] {det.display_name} - {kind.replace('_', ' ')} ({why})",
            f"{row.image_id} | known label: {row.defect_type} | score {row.score:.4f} | "
            f"Review >= {det.cutoffs['review']:.4f}" + (f", Flag >= {det.cutoffs['flag']:.4f}" if det.cutoffs.get('flag') is not None else "")
            + f" | recommendation: {row.recommendation}",
        ])
        out[kind] = {"image_id": row.image_id, "defect_type": row.defect_type, "score": float(row.score),
                     "recommendation": row.recommendation, "why_chosen": why, "figure": _display_path(path)}
    return out


def _display_path(path: Path) -> str:
    try:
        return path.relative_to(resolve(".")).as_posix()
    except ValueError:
        return path.as_posix()


def _frac(pair) -> str:
    k, n = pair
    return f"{k}/{n} ({k / n:.1%})" if n else "n/a"


def _fmt(x, digits=3):
    return "n/a" if x is None else f"{x:.{digits}f}"


def render_markdown(s: dict) -> str:
    L = [f"# Held-out evaluation: {s['label']}", ""]
    if s["data_source"] == "synthetic":
        L += ["> **These numbers come from SYNTHETIC images. They only show that the workflow runs. They are not MVTec AD results.**", ""]
    env = s["environment"]
    L += [f"CPU: {env['cpu']} | torch threads: {env['torch_threads']} | Python {env['python']} | {env['platform']}", ""]
    methods = list(s["methods"])
    conds = list(next(iter(s["methods"].values()))["conditions"])
    for cond in conds:
        L += [f"## Condition: {cond}", "", "| metric | " + " | ".join(methods) + " |", "|---|" + "---|" * len(methods)]
        g = lambda m: s["methods"][m]["conditions"][cond]
        L.append("| defect recall (Review or Flag) | " + " | ".join(_frac(g(m)["defect_recall_review_or_flag"]) for m in methods) + " |")
        L.append("| defect recall (Flag only) | " + " | ".join(_frac(g(m)["defect_recall_flag"]) for m in methods) + " |")
        L.append("| good images sent to Review or Flag | " + " | ".join(_frac(g(m)["good_sent_to_review_or_flag"]) for m in methods) + " |")
        L.append("| image AUROC | " + " | ".join(_fmt(g(m)["image_auroc"]) for m in methods) + " |")
        L.append("| pixel AP (all test images) | " + " | ".join(_fmt(g(m)["pixel_ap_all_test_images"]) for m in methods) + " |")
        L.append("| pixel AP (defective images only) | " + " | ".join(_fmt(g(m)["pixel_ap_defective_only"]) for m in methods) + " |")
        if cond == "clean":
            for col, name in (("model_ms", "model time"), ("total_ms", "detector call (preprocess + model)")):
                L.append(f"| {name}, median / p95 ms | " + " | ".join(
                    f"{g(m)['timing_ms'][col]['median']:.1f} / {g(m)['timing_ms'][col]['p95']:.1f}" for m in methods) + " |")
        L += ["", "Misses (Pass) per defect type:", "", "| defect | tested | " + " | ".join(f"{m} misses" for m in methods) + " |",
              "|---|---|" + "---|" * len(methods)]
        for d, v in g(methods[0])["per_defect"].items():
            L.append(f"| {d} | {v['tested']} | " + " | ".join(str(g(m)["per_defect"][d]["missed_pass"]) for m in methods) + " |")
        L.append("")
    L += ["## Frozen cutoffs", ""]
    for m in methods:
        c = s["methods"][m]["cutoffs"]
        L.append(f"- **{m}** ({s['methods'][m]['version']}): Review >= {c['review']:.5f}, "
                 f"Flag >= {_fmt(c['flag'], 5)}. {c['note']}")
    L += ["", "## Examples (clean condition)", ""]
    for m in methods:
        for kind, e in s["methods"][m]["conditions"]["clean"].get("examples", {}).items():
            L.append(f"- {m} / {kind}: `{e['image_id']}` ({e['defect_type']}), score {e['score']:.4f}, {e['recommendation']} - {e['why_chosen']}. Figure: `{e['figure']}`")
    L += ["", f"Timing boundaries: {env['timing_boundaries']}", ""]
    return "\n".join(L)
