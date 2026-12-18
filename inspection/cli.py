"""Command-line entry point.  Run from the repository root:

    python -m inspection inspect-data   --data-root D:\\data\\mvtec_ad
    python -m inspection fit            --data-root D:\\data\\mvtec_ad --method both
    python -m inspection calibrate      --data-root D:\\data\\mvtec_ad --method both
    python -m inspection sanity-scratch --data-root D:\\data\\mvtec_ad
    python -m inspection evaluate       --data-root D:\\data\\mvtec_ad --method both
    python -m inspection describe-features
    python -m inspection make-synthetic --out data\\synthetic
    python -m inspection init-db

--data-root can be left out if the MVTEC_ROOT environment variable is set.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

from .config import load_config


def _data_root(args) -> str:
    root = args.data_root or os.environ.get("MVTEC_ROOT")
    if not root:
        sys.exit("Please pass --data-root (the folder that contains 'capsule') or set MVTEC_ROOT.")
    return root


def _methods(arg: str) -> list[str]:
    from .detectors import METHODS, ORIGINAL_METHODS
    if arg == "both":
        return list(ORIGINAL_METHODS)
    if arg == "all":
        return list(METHODS)
    return [arg]


METHOD_CHOICES = ["template", "patch", "pca", "edge", "colour", "padim", "ensemble", "both", "all"]


def cmd_inspect_data(args, cfg):
    from .inspect_data import run
    from .pipeline import Workspace
    ws = Workspace.create(cfg, _data_root(args))
    s = run(str(ws.data_root), cfg, ws.splits_csv, ws.outputs / "data_inspection", ws.reports / "data_inspection.md")
    print(f"[{ws.label}]")
    print((ws.reports / "data_inspection.md").read_text(encoding="utf-8"))
    print(f"splits.csv  -> {ws.splits_csv}")
    print(f"previews    -> {ws.outputs / 'data_inspection'}")
    return s


def cmd_fit(args, cfg):
    from .pipeline import Workspace, fit
    ws = Workspace.create(cfg, _data_root(args))
    for m in _methods(args.method):
        if m == "ensemble":
            print(f"[{ws.label}] ensemble: nothing to fit; it is assembled from calibrated members during 'calibrate'.")
            continue
        info = fit(ws, m)
        print(f"[{ws.label}] fitted {m}: {json.dumps(info)}")
    from .pipeline import fit_quality
    ref = fit_quality(ws)
    print(f"[{ws.label}] photo-quality reference from {ref['n_images']} fit images: "
          f"sharpness {ref['sharpness']}, brightness {ref['brightness']}")


def cmd_quality(args, cfg):
    from .pipeline import Workspace, quality_report
    ws = Workspace.create(cfg, _data_root(args))
    quality_report(ws)
    print((ws.reports / "quality_gate.md").read_text(encoding="utf-8"))


def cmd_calibrate(args, cfg):
    from .pipeline import Workspace, calibrate
    ws = Workspace.create(cfg, _data_root(args))
    for m in _methods(args.method):
        r = calibrate(ws, m)
        c = r["cutoffs"]
        print(f"[{ws.label}] {m} ({r['version']}): Review >= {c['review']:.5f}, Flag >= {c['flag']}, "
              f"display range {r['display_range']}. {c['note']}")


def cmd_sanity(args, cfg):
    from .pipeline import Workspace, sanity_scratch
    ws = Workspace.create(cfg, _data_root(args))
    print(f"[{ws.label}]")
    print(json.dumps(sanity_scratch(ws, _methods(args.method)), indent=2))


def cmd_evaluate(args, cfg):
    from .pipeline import Workspace, evaluate
    ws = Workspace.create(cfg, _data_root(args))
    evaluate(ws, _methods(args.method), with_stress=not args.no_stress)
    print((ws.reports / "results.md").read_text(encoding="utf-8"))


def cmd_describe_features(args, cfg):
    from .feature_map import describe
    print(describe(cfg))


def cmd_make_synthetic(args, cfg):
    from .synthetic import generate
    out = generate(args.out, n_train=args.n_train, n_test_good=args.n_test_good, n_per_defect=args.n_per_defect)
    print(f"SYNTHETIC capsule-like data written to {out} (marked with SYNTHETIC_DATA.txt)")


def cmd_init_db(args, cfg):
    from .db import ReviewStore
    ReviewStore.from_env().init_schema()
    print("MySQL schema created (or already present).")


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m inspection", description="CPU-first capsule inspection")
    parser.add_argument("--config", default=None, help="path to a JSON config (default configs/default.json)")
    sub = parser.add_subparsers(dest="command", required=True)

    def with_root(p):
        p.add_argument("--data-root", default=None, help="folder containing 'capsule' (or set MVTEC_ROOT)")
        return p

    with_root(sub.add_parser("inspect-data", help="counts, mask checks, previews and splits.csv")).set_defaults(func=cmd_inspect_data)
    for name, func, helptext in (("fit", cmd_fit, "build reference image / memory bank from fit images"),
                                 ("calibrate", cmd_calibrate, "choose cutoffs on validation images"),
                                 ("sanity-scratch", cmd_sanity, "good image vs. same image with a drawn scratch")):
        p = with_root(sub.add_parser(name, help=helptext))
        p.add_argument("--method", choices=METHOD_CHOICES, default="both")
        p.set_defaults(func=func)
    p = with_root(sub.add_parser("evaluate", help="score the official test split with frozen settings"))
    p.add_argument("--method", choices=METHOD_CHOICES, default="both")
    p.add_argument("--no-stress", action="store_true", help="skip blur/brightness stress tests")
    p.set_defaults(func=cmd_evaluate)
    with_root(sub.add_parser("quality-check", help="photo-quality gate: retake rate on validation, test and stress images")).set_defaults(func=cmd_quality)
    sub.add_parser("describe-features", help="print MobileNetV3 feature-map shape and receptive field").set_defaults(func=cmd_describe_features)
    p = sub.add_parser("make-synthetic", help="write SYNTHETIC capsule-like images for workflow tests")
    p.add_argument("--out", default="data/synthetic")
    p.add_argument("--n-train", type=int, default=60)
    p.add_argument("--n-test-good", type=int, default=10)
    p.add_argument("--n-per-defect", type=int, default=6)
    p.set_defaults(func=cmd_make_synthetic)
    sub.add_parser("init-db", help="create the MySQL tables from sql/schema.sql").set_defaults(func=cmd_init_db)

    args = parser.parse_args(argv)
    from .db import _load_dotenv
    _load_dotenv()  # lets MVTEC_ROOT / MYSQL_* come from a .env file
    cfg = load_config(args.config)
    args.func(args, cfg)


if __name__ == "__main__":
    main()
