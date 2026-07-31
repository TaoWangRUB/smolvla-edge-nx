#!/usr/bin/env python3
"""Learned ground/not-ground segmenter for the BEV front-end (task 1.3).

Replaces `bev_node.ground_mask_bootstrap`, whose colour threshold was measured
in task 1.4 to lose the gate two ways that are both decisions about which
pixels are ground: shadowed ground reads as obstacle (one episode at -0.93 m
signed radial error, sun azimuth 9 deg), and the mask boundary sits ~2 px high
(+0.133 m median over-range). The teacher is the Gazebo semantic label camera,
so both are learnable rather than tunable.

Architecture is deliberately small -- this runs per frame on an Xavier NX
beside the policy (task 4.1's latency budget), so it is a 4-level UNet at
quarter area, not a segmentation backbone:

    rgb 1280x800 --(area-resize)--> 640x400 --UNet--> logit 640x400
                                                        |
                     bilinear upsample of the LOGIT, then threshold
                                                        v
                                              ground mask 1280x800

Upsampling the logit rather than a thresholded mask is what keeps the contact
row sub-2-px at full resolution, and the contact row is the entire product:
0.084 m of range per pixel at 3 m (design B2).

This file is the single definition of the architecture. `train_ground_segmenter.py`
imports it to train, `ground_segmenter_slices.py` to evaluate, `bev_node.py` and
`bev_occupancy_iou.py` to infer -- so a checkpoint can never be loaded into a
model that differs from the one that produced it.
"""

import numpy as np

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    _HAS_TORCH = True
except ImportError:               # pragma: no cover - inference-only deploys
    _HAS_TORCH = False
    nn = type('nn', (), {'Module': object})

# Network input size. 2x down on each axis from the 1280x800 sensor: a quarter
# of the pixels for a boundary cost measured in ground_segmenter_slices.py
# rather than assumed.
IN_W, IN_H = 640, 400
BASE_CH = 16
# ImageNet-free normalization: the sim's colour statistics are not ImageNet's,
# and the ground-colour axis is exactly the thing we must not bake a prior on.
MEAN = np.float32([0.5, 0.5, 0.5])
STD = np.float32([0.5, 0.5, 0.5])


def _block(cin, cout):
    return nn.Sequential(
        nn.Conv2d(cin, cout, 3, padding=1, bias=False),
        nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
        nn.Conv2d(cout, cout, 3, padding=1, bias=False),
        nn.BatchNorm2d(cout), nn.ReLU(inplace=True))


class GroundUNet(nn.Module):
    """Binary ground segmenter. Returns a single logit map at input scale."""

    def __init__(self, base=BASE_CH):
        super().__init__()
        c1, c2, c3, c4 = base, base * 2, base * 4, base * 8
        self.enc1, self.enc2 = _block(3, c1), _block(c1, c2)
        self.enc3, self.enc4 = _block(c2, c3), _block(c3, c4)
        self.pool = nn.MaxPool2d(2)
        self.up3 = nn.ConvTranspose2d(c4, c3, 2, stride=2)
        self.up2 = nn.ConvTranspose2d(c3, c2, 2, stride=2)
        self.up1 = nn.ConvTranspose2d(c2, c1, 2, stride=2)
        self.dec3, self.dec2 = _block(c3 * 2, c3), _block(c2 * 2, c2)
        self.dec1 = _block(c1 * 2, c1)
        self.head = nn.Conv2d(c1, 1, 1)

    def forward(self, x):
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        e4 = self.enc4(self.pool(e3))
        d3 = self.dec3(torch.cat([self.up3(e4), e3], 1))
        d2 = self.dec2(torch.cat([self.up2(d3), e2], 1))
        d1 = self.dec1(torch.cat([self.up1(d2), e1], 1))
        return self.head(d1)


def preprocess(rgb):
    """uint8 (H, W, 3) -> float32 (1, 3, IN_H, IN_W), area-resized.

    Area resize, not nearest or bilinear: it is the only one that keeps a thin
    dark contact shadow from vanishing between sampled rows, and the contact
    row is what the whole grid is built from.
    """
    import cv2
    small = cv2.resize(rgb, (IN_W, IN_H), interpolation=cv2.INTER_AREA)
    x = (small.astype(np.float32) / 255.0 - MEAN) / STD
    return np.ascontiguousarray(x.transpose(2, 0, 1)[None])


class GroundSegmenter:
    """Checkpoint -> full-resolution boolean ground mask.

    Kept as a class because the node builds it once at startup: constructing a
    torch module per frame costs more than the forward pass.
    """

    def __init__(self, weights, device=None, half=False):
        if not _HAS_TORCH:
            raise RuntimeError('bev_segmenter needs torch; install it or run '
                               'bev_node with mask_source=bootstrap')
        ck = torch.load(weights, map_location='cpu', weights_only=False)
        base = ck.get('base', BASE_CH)
        self.device = torch.device(
            device or ('cuda' if torch.cuda.is_available() else 'cpu'))
        self.net = GroundUNet(base=base).to(self.device).eval()
        self.net.load_state_dict(ck['model'])
        self.half = half and self.device.type == 'cuda'
        if self.half:
            self.net = self.net.half()
        self.meta = {k: v for k, v in ck.items() if k != 'model'}

    @torch.no_grad()
    def logits(self, rgb):
        """uint8 (H, W, 3) -> float32 logit map at the ORIGINAL resolution."""
        x = torch.from_numpy(preprocess(rgb)).to(self.device)
        y = self.net(x.half() if self.half else x).float()
        y = F.interpolate(y, size=rgb.shape[:2], mode='bilinear',
                          align_corners=False)
        return y[0, 0].cpu().numpy()

    def mask(self, rgb, thresh=0.0):
        """uint8 (H, W, 3) -> bool (H, W) ground mask. thresh is on the logit."""
        return self.logits(rgb) > thresh
