# Data inspection: MVTec AD (real data)

| split | class | images |
|---|---|---|
| test | crack | 23 |
| test | faulty_imprint | 22 |
| test | good | 23 |
| test | poke | 21 |
| test | scratch | 23 |
| test | squeeze | 20 |
| train | good | 219 |

Image sizes (WxHxC: count): {'1000x1000x3': 351}

Defective test images without a valid mask: 0
Masks with no matching image: 0

Split (seed 42): {'fit': 175, 'test': 132, 'val': 44}

Capsule bounding box on fit images (min / median / max, original pixels):
- width_px: [851, 859, 887]
- height_px: [293, 301, 309]
- centre_x_px: [506.0, 508.0, 510.0]
- centre_y_px: [496.0, 504.0, 506.0]
- foreground mask plausible on 100% of fit images
- configured crop (W x H): [960, 440]
