"""Measure end-to-end /inspect request time against a running API (client side, localhost).

    python scripts/bench_api.py --images C:\\data\\mvtec_anomaly_detection\\capsule\\test\\good --n 20

Client time = upload + server work + JSON/heatmap download. Server time = the API's own request_ms.
"""
import argparse
import statistics
import time
from pathlib import Path

import requests


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", required=True, help="folder of PNG/JPEG images")
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--api", default="http://127.0.0.1:8000")
    args = ap.parse_args()
    files = sorted(p for p in Path(args.images).iterdir() if p.suffix.lower() in {".png", ".jpg", ".jpeg"})
    detectors = list(requests.get(f"{args.api}/health", timeout=10).json()["detectors"])
    for det in detectors:
        client, server = [], []
        for i in range(args.warmup + args.n):
            p = files[i % len(files)]
            t0 = time.perf_counter()
            r = requests.post(f"{args.api}/inspect", files={"file": (p.name, p.read_bytes())}, data={"detector": det}, timeout=60)
            r.raise_for_status()
            if i >= args.warmup:
                client.append((time.perf_counter() - t0) * 1000)
                server.append(r.json()["timings_ms"]["request_ms"])
        q = lambda xs: (statistics.median(xs), sorted(xs)[max(0, int(round(0.95 * len(xs))) - 1)])
        print(f"{det}: client end-to-end median/p95 = {q(client)[0]:.1f}/{q(client)[1]:.1f} ms | "
              f"server request_ms median/p95 = {q(server)[0]:.1f}/{q(server)[1]:.1f} ms (n={args.n})")


if __name__ == "__main__":
    main()
