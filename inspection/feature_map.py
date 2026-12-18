"""Verify the MobileNetV3-Small feature map we use and how its grid maps onto the input image."""
from __future__ import annotations

import numpy as np
import torch

from . import detectors


def describe(config: dict) -> str:
    det = detectors.build("patch", config)
    size = int(config["preprocess"]["output_size"])
    block = int(config["patch"]["feature_block"])
    cw, ch = int(config["preprocess"]["crop_width"]), int(config["preprocess"]["crop_height"])
    lines = [f"Backbone: MobileNetV3-Small ({det.weights_name}), blocks features[0..{block}]", ""]

    x = torch.zeros(1, 3, size, size)
    with torch.inference_mode():
        for i, layer in enumerate(det.backbone):
            x = layer(x)
            lines.append(f"after features[{i}] ({layer.__class__.__name__}): {tuple(x.shape)}")
    n, c, h, w = x.shape
    stride = size // h
    lines += ["", f"Feature map for a {size}x{size} input: {c} channels x {h} x {w} grid -> {h * w} patch vectors of length {c}.",
              f"Stride: each grid step moves {stride} input pixels, so cell (i, j) is centred near pixel ({stride}*j + {stride / 2 - 0.5:.1f}, {stride}*i + {stride / 2 - 0.5:.1f})."]

    # Empirical receptive field: gradient of one central cell w.r.t. the input pixels.
    inp = torch.zeros(1, 3, size, size, requires_grad=True)
    out = det.backbone(inp)
    ci, cj = h // 2, w // 2
    out[0, :, ci, cj].sum().backward()
    g = inp.grad.abs().sum(1)[0].numpy()
    ys, xs = np.nonzero(g > 1e-3 * g.max())
    lines += [
        f"Empirical receptive field of cell ({ci}, {cj}) (input pixels with gradient > 0.1% of max): "
        f"x {xs.min()}..{xs.max()}, y {ys.min()}..{ys.max()} -> about {xs.max() - xs.min() + 1} x {ys.max() - ys.min() + 1} px.",
        "Theory (3x3 convs/depthwise convs with strides 2,2,2,1): 31 x 31 px. Block features[1] has a "
        "squeeze-and-excitation layer, which uses a global average, so every cell is also weakly influenced by the whole image.",
        f"On the original photo a {size} px input made from a {cw} x {ch} px crop means one cell step = "
        f"{stride * cw / size:.0f} px horizontally and {stride * ch / size:.0f} px vertically.",
    ]
    return "\n".join(lines)
