"""Data inspection: counts, mask checks, image sizes, capsule position, preview grids, splits.csv."""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

from .data import category_dir, data_source, discover, make_splits, read_image
from .preprocess import foreground_mask, prepare
from .viz import preview_grid, save_png


def run(data_root: str, config: dict, splits_path: Path, out_dir: Path, report_path: Path) -> dict:
    category = config["category"]
    source = data_source(data_root)
    cdir = category_dir(data_root, category)
    records = discover(data_root, category)
    if not records:
        raise FileNotFoundError(f"No images found under {cdir}")

    # 1. Counts by split and class
    counts = Counter((r.source_split, r.defect_type) for r in records)
    count_rows = [{"split": s, "class": c, "images": n} for (s, c), n in sorted(counts.items())]

    # 2. Mask checks for defective test images
    mask_problems, sizes = [], Counter()
    for r in records:
        img = read_image(cdir / r.relpath)
        sizes[f"{img.shape[1]}x{img.shape[0]}x{img.shape[2]}"] += 1
        if r.defect_type == "good":
            continue
        if not r.mask_relpath:
            mask_problems.append(f"{r.image_id}: no matching mask")
            continue
        from .data import read_mask
        m = read_mask(cdir / r.mask_relpath, img.shape[:2])
        if not m.any():
            mask_problems.append(f"{r.image_id}: mask is empty")
    gt_dir = cdir / "ground_truth"
    image_ids = {r.image_id for r in records}
    orphan_masks = []
    if gt_dir.is_dir():
        for m in sorted(gt_dir.rglob("*_mask.png")):
            iid = f"test/{m.parent.name}/{m.stem.replace('_mask', '')}"
            if iid not in image_ids:
                orphan_masks.append(m.relative_to(cdir).as_posix())

    # 3. Reproducible fit/validation split of train/good
    splits = make_splits(records, seed=int(config["seed"]), val_fraction=float(config["val_fraction"]))
    splits_path.parent.mkdir(parents=True, exist_ok=True)
    splits.to_csv(splits_path, index=False)
    subset_counts = splits["subset"].value_counts().to_dict()

    # 4. Capsule position on FIT images only (used to choose the crop size; no test images involved)
    fit_paths = [cdir / p for p in splits.loc[splits["subset"] == "fit", "relpath"]]
    boxes = []
    for p in fit_paths:
        img = read_image(p)
        mask, ok = foreground_mask(img)
        ys, xs = np.nonzero(mask)
        boxes.append({"ok": ok, "x_min": xs.min(), "x_max": xs.max(), "y_min": ys.min(), "y_max": ys.max()})
    b = pd.DataFrame(boxes)
    b["width"], b["height"] = b.x_max - b.x_min + 1, b.y_max - b.y_min + 1
    b["cx"], b["cy"] = (b.x_min + b.x_max) / 2, (b.y_min + b.y_max) / 2
    position = {
        "foreground_ok_fraction": float(b.ok.mean()),
        "width_px": [int(b.width.min()), int(b.width.median()), int(b.width.max())],
        "height_px": [int(b.height.min()), int(b.height.median()), int(b.height.max())],
        "centre_x_px": [float(b.cx.min()), float(b.cx.median()), float(b.cx.max())],
        "centre_y_px": [float(b.cy.min()), float(b.cy.median()), float(b.cy.max())],
        "configured_crop_wh": [config["preprocess"]["crop_width"], config["preprocess"]["crop_height"]],
    }

    # 5. Preview grids: ten fit images, as photographed and after our crop + 256x256 resize
    first10 = fit_paths[:10]
    imgs = [read_image(p) for p in first10]
    labels = [p.stem for p in first10]
    out_dir.mkdir(parents=True, exist_ok=True)
    save_png(out_dir / "preview_train_good_original.png", preview_grid(imgs, labels=labels))
    crops = [prepare(im, config["preprocess"]).crop_bgr for im in imgs]
    save_png(out_dir / "preview_train_good_cropped_256.png", preview_grid(crops, tile=256, labels=labels))

    summary = {
        "data_source": source,
        "data_root": str(Path(data_root)),
        "counts": count_rows,
        "image_sizes": dict(sizes),
        "defective_without_valid_mask": mask_problems,
        "orphan_masks": orphan_masks,
        "split_counts": subset_counts,
        "split_seed": int(config["seed"]),
        "capsule_position_fit_images_min_median_max": position,
    }
    _write_report(summary, report_path)
    (out_dir / "data_inspection.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    return summary


def _write_report(s: dict, path: Path) -> None:
    label = "SYNTHETIC DATA (workflow check only)" if s["data_source"] == "synthetic" else "MVTec AD (real data)"
    lines = [f"# Data inspection: {label}", "", "| split | class | images |", "|---|---|---|"]
    lines += [f"| {r['split']} | {r['class']} | {r['images']} |" for r in s["counts"]]
    lines += ["", f"Image sizes (WxHxC: count): {s['image_sizes']}", ""]
    lines += [f"Defective test images without a valid mask: {len(s['defective_without_valid_mask'])}"]
    lines += [f"  - {m}" for m in s["defective_without_valid_mask"]]
    lines += [f"Masks with no matching image: {len(s['orphan_masks'])}", ""]
    lines += [f"Split (seed {s['split_seed']}): {s['split_counts']}", ""]
    pos = s["capsule_position_fit_images_min_median_max"]
    lines += ["Capsule bounding box on fit images (min / median / max, original pixels):"]
    for k in ("width_px", "height_px", "centre_x_px", "centre_y_px"):
        lines.append(f"- {k}: {pos[k]}")
    lines.append(f"- foreground mask plausible on {pos['foreground_ok_fraction']:.0%} of fit images")
    lines.append(f"- configured crop (W x H): {pos['configured_crop_wh']}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
