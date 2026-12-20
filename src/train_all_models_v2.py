"""
train_all_models.py
===================
Trains 5 models sequentially on the NEW occlusion dataset (occlusion_generator.py output).

v2 changes: reads manifest_crops.json (train / val / test, photo-level split); trains on TRAIN,
selects checkpoints / LR schedule / early stopping on VAL; the TEST split is never loaded here.

  Model A — Base U-Net         3ch input | MSE only
  Model B — Mask U-Net         5ch input | MSE only
  Model C — ROI U-Net          5ch input | 3-region MSE
  Model D — Enhanced U-Net     5ch input | 3-region MSE + SSIM + L1
  Model E — Advanced U-Net     5ch input | Residual blocks + Attention gates
                                          + ASPP bottleneck + full composite loss

Each model is saved in its own folder.
All models use the SAME train/test split JSON.

Usage:
    python train_all_models.py
"""

import os, json, csv, time, shutil, argparse, random, hashlib
import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import xml.etree.ElementTree as ET
from torch.utils.data import Dataset, DataLoader
import matplotlib
matplotlib.use('Agg')
try:
    import matplotlib.pyplot as plt
    _HAVE_PLT = True
except Exception:
    _HAVE_PLT = False

# ═══════════════════════════════════════════════════════════════
# CONFIG
# ═══════════════════════════════════════════════════════════════

DATA_ROOT    = "occ_dataset"                                   # folder written by occlusion_generator.py
MANIFEST     = os.path.join(DATA_ROOT, "manifest_crops.json")
BBOX_MODE    = "dilated"   # "dilated": 15x15 dilation of the occlusion mask (what the paper's models used)
                           # "real"   : the true sign box from bbox_path (needs the box at inference too)
SEED         = 42
RUN_SUFFIX   = "_v2"       # appended to every output folder so old results are never overwritten
ONE_LEVEL    = False      # --one-level-per-image: each training epoch shows every crop ONCE at a random occlusion level (8x faster epochs)
RESUME       = False      # --resume: continue an interrupted run from its best checkpoint (optimizer, scheduler and history are restored)
AUG_HFLIP    = 0.5         # probabilities, same as the original script
AUG_VFLIP    = 0.2
TARGET_SIZE  = (256, 256)
BATCH_SIZE   = 8
EPOCHS       = 60
LR           = 1e-4
WEIGHT_DECAY = 1e-4
EARLY_STOP   = 12
NUM_WORKERS  = 0
DEVICE       = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Region loss weights (used by Models C, D, E)
W_HIDDEN  = 1.0
W_VISIBLE = 0.4
W_BG      = 0.1

print(f"Device : {DEVICE}")
if torch.cuda.is_available():
    torch.backends.cudnn.benchmark = True


# ═══════════════════════════════════════════════════════════════
# SPLIT LOADER
# ═══════════════════════════════════════════════════════════════

def set_seed(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_split(path, data_root):
    """Returns (train, val). The test list is deliberately NOT returned."""
    if not os.path.exists(path):
        raise FileNotFoundError(f"Manifest not found: {path}\nRun occlusion_generator.py first.")
    with open(path) as f:
        split = json.load(f)
    for part in ("train", "val", "test"):
        if not split.get(part):
            raise RuntimeError(f"manifest has no '{part}' samples - generate with --split data_split_v2.json")
    for part in ("train", "val", "test"):
        for r in split[part]:
            for k in ("clean_path", "occ_path", "mask_path", "visible_path", "bbox_path"):
                if k in r:
                    r[k] = os.path.join(data_root, r[k])
    photos = {p: {r["photo"] for r in split[p]} for p in ("train", "val", "test")}
    for a_, b_ in (("train", "val"), ("train", "test"), ("val", "test")):
        both = photos[a_] & photos[b_]
        if both:
            raise RuntimeError(f"LEAKAGE: {len(both)} photos appear in both {a_} and {b_}, e.g. {sorted(both)[:3]}")
    for p in ("train", "val", "test"):
        print(f"  {p:5s}: {len(split[p]):6d} samples | {len({r['image_id'] for r in split[p]}):5d} crops | {len(photos[p]):4d} photos")
    print("  test split is NOT used for training, scheduling or checkpoint selection.")
    return split["train"], split["val"]


def write_run_config(save_dir, cfg, train_samples, val_samples):
    info = {
        "model": cfg["name"], "manifest": MANIFEST,
        "manifest_sha1": hashlib.sha1(open(MANIFEST, "rb").read()).hexdigest(),
        "n_train": len(train_samples), "n_val": len(val_samples),
        "bbox_mode": BBOX_MODE, "seed": SEED, "batch_size": BATCH_SIZE, "epochs": EPOCHS,
        "lr": LR, "weight_decay": WEIGHT_DECAY, "early_stop": EARLY_STOP,
        "aug_hflip": AUG_HFLIP, "aug_vflip": AUG_VFLIP,
        "torch": torch.__version__, "cuda": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
    }
    with open(os.path.join(save_dir, "run_config.json"), "w") as f:
        json.dump(info, f, indent=2)


# ═══════════════════════════════════════════════════════════════
# DATASET
# Supports 3-channel (Model A) and 5-channel (Models B-E)
# ═══════════════════════════════════════════════════════════════

class SignDataset(Dataset):
    def __init__(self, samples, target_size=(256,256),
                 in_ch=5, augment=False):
        self.samples     = samples
        self.target_size = target_size
        self.in_ch       = in_ch
        self.augment     = augment
        self.groups      = None
        if augment and ONE_LEVEL:                       # training set only; validation always uses all levels
            g = {}
            for i, r in enumerate(samples):
                g.setdefault(r["image_id"], []).append(i)
            self.groups = list(g.values())

    def __len__(self):
        return len(self.groups) if self.groups is not None else len(self.samples)

    def _load_rgb(self, path):
        img = cv2.imread(path, cv2.IMREAD_COLOR)
        if img is None:
            raise RuntimeError(f"Cannot read: {path}")
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = cv2.resize(img, self.target_size, interpolation=cv2.INTER_AREA)
        return img.astype(np.float32) / 255.0

    def _load_mask(self, path):
        mask = cv2.imread(path, cv2.IMREAD_GRAYSCALE) if path else None
        if mask is None:
            raise RuntimeError(f"Cannot read mask: {path}")      # never silently train on an empty mask
        mask = cv2.resize(mask, self.target_size, interpolation=cv2.INTER_NEAREST)
        return (mask > 127).astype(np.float32)

    def _augment(self, occ, clean, occ_mask, bbox=None):
        if np.random.rand() < AUG_HFLIP:
            occ      = occ     [:, ::-1, :].copy()
            clean    = clean   [:, ::-1, :].copy()
            occ_mask = occ_mask[:, ::-1   ].copy()
            if bbox is not None: bbox = bbox[:, ::-1].copy()
        if np.random.rand() < AUG_VFLIP:
            occ      = occ     [::-1, :, :].copy()
            clean    = clean   [::-1, :, :].copy()
            occ_mask = occ_mask[::-1, :   ].copy()
            if bbox is not None: bbox = bbox[::-1, :].copy()
        f = np.random.uniform(0.85, 1.15)
        occ   = np.clip(occ   * f, 0, 1)
        clean = np.clip(clean * f, 0, 1)
        return occ, clean, occ_mask, bbox

    def __getitem__(self, idx):
        if self.groups is not None:
            idx = random.choice(self.groups[idx])        # one random occlusion level of this crop
        s        = self.samples[idx]
        occ_img  = np.clip(self._load_rgb(s['occ_path']),   0, 1)
        clean    = np.clip(self._load_rgb(s['clean_path']), 0, 1)
        occ_mask = np.clip(self._load_mask(s['mask_path']), 0, 1)
        bbox     = self._load_mask(s['bbox_path']) if (self.in_ch != 3 and BBOX_MODE == "real") else None

        if self.augment:
            occ_img, clean, occ_mask, bbox = self._augment(occ_img, clean, occ_mask, bbox)

        if self.in_ch == 3:
            x = occ_img
        else:
            if bbox is None:     # dilated-mask proxy, exactly as in the original script
                bbox = np.clip(cv2.dilate(occ_mask, np.ones((15, 15), np.uint8), iterations=1), 0, 1)
            x = np.concatenate([occ_img, occ_mask[..., None], bbox[..., None]], axis=-1)

        return (
            torch.from_numpy(x.transpose(2, 0, 1)).float(),
            torch.from_numpy(clean.transpose(2, 0, 1)).float(),
            torch.from_numpy(occ_mask).unsqueeze(0).float(),
        )


def collate_fn(batch):
    xs, ys, ms = zip(*batch)
    return torch.stack(xs), torch.stack(ys), torch.stack(ms)


# ═══════════════════════════════════════════════════════════════
# SHARED BUILDING BLOCKS
# ═══════════════════════════════════════════════════════════════

class ConvBlock(nn.Module):
    """Standard double-conv block."""
    def __init__(self, in_ch, out_ch, drop=0.0):
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch,  out_ch, 3, padding=1, bias=False)
        self.bn1   = nn.BatchNorm2d(out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False)
        self.bn2   = nn.BatchNorm2d(out_ch)
        self.drop  = nn.Dropout2d(drop) if drop > 0 else nn.Identity()

    def forward(self, x):
        x = F.relu(self.bn1(self.conv1(x)), inplace=True)
        x = F.relu(self.bn2(self.conv2(x)), inplace=True)
        return self.drop(x)


class ResConvBlock(nn.Module):
    """Residual double-conv block (used in Model E)."""
    def __init__(self, in_ch, out_ch, drop=0.0):
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch,  out_ch, 3, padding=1, bias=False)
        self.bn1   = nn.BatchNorm2d(out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False)
        self.bn2   = nn.BatchNorm2d(out_ch)
        self.drop  = nn.Dropout2d(drop) if drop > 0 else nn.Identity()
        # 1×1 projection for residual when channels change
        self.proj  = (nn.Conv2d(in_ch, out_ch, 1, bias=False)
                      if in_ch != out_ch else nn.Identity())

    def forward(self, x):
        res = self.proj(x)
        x   = F.relu(self.bn1(self.conv1(x)), inplace=True)
        x   = F.relu(self.bn2(self.conv2(x)), inplace=True)
        return self.drop(F.relu(x + res, inplace=True))


class AttentionGate(nn.Module):
    """
    Attention gate — learns to focus on relevant (sign) regions.
    g = gating signal (from decoder), x = skip connection (from encoder).
    """
    def __init__(self, f_g, f_x, f_int):
        super().__init__()
        self.Wg = nn.Sequential(
            nn.Conv2d(f_g, f_int, 1, bias=False),
            nn.BatchNorm2d(f_int))
        self.Wx = nn.Sequential(
            nn.Conv2d(f_x, f_int, 1, bias=False),
            nn.BatchNorm2d(f_int))
        self.psi = nn.Sequential(
            nn.Conv2d(f_int, 1, 1, bias=False),
            nn.BatchNorm2d(1),
            nn.Sigmoid())

    def forward(self, g, x):
        # g may be smaller than x — upsample g to match x
        if g.shape[-2:] != x.shape[-2:]:
            g = F.interpolate(g, size=x.shape[-2:],
                              mode='bilinear', align_corners=False)
        att = F.relu(self.Wg(g) + self.Wx(x), inplace=True)
        att = self.psi(att)          # (B,1,H,W) attention map
        return x * att


class ASPP(nn.Module):
    """
    Atrous Spatial Pyramid Pooling — captures multi-scale context
    at the bottleneck. Critical for handling signs at different
    occlusion extents and scales.
    """
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.a1 = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 1, bias=False),
            nn.BatchNorm2d(out_ch), nn.ReLU(inplace=True))
        self.a2 = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=6,  dilation=6,  bias=False),
            nn.BatchNorm2d(out_ch), nn.ReLU(inplace=True))
        self.a3 = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=12, dilation=12, bias=False),
            nn.BatchNorm2d(out_ch), nn.ReLU(inplace=True))
        self.a4 = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=18, dilation=18, bias=False),
            nn.BatchNorm2d(out_ch), nn.ReLU(inplace=True))
        self.global_avg = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(in_ch, out_ch, 1, bias=False),
            nn.BatchNorm2d(out_ch), nn.ReLU(inplace=True))
        self.proj = nn.Sequential(
            nn.Conv2d(out_ch * 5, out_ch, 1, bias=False),
            nn.BatchNorm2d(out_ch), nn.ReLU(inplace=True),
            nn.Dropout2d(0.3))

    def forward(self, x):
        h, w = x.shape[-2:]
        gap   = F.interpolate(self.global_avg(x), size=(h,w),
                              mode='bilinear', align_corners=False)
        out   = torch.cat([self.a1(x), self.a2(x),
                           self.a3(x), self.a4(x), gap], dim=1)
        return self.proj(out)


# ═══════════════════════════════════════════════════════════════
# MODEL ARCHITECTURES
# ═══════════════════════════════════════════════════════════════

class UNet(nn.Module):
    """
    Models A, B, C, D — standard U-Net encoder-decoder.
    in_ch=3 for Model A, 5 for B/C/D.
    """
    def __init__(self, in_ch=5, out_ch=3):
        super().__init__()
        self.c1 = ConvBlock(in_ch, 64,   0.1); self.p1 = nn.MaxPool2d(2)
        self.c2 = ConvBlock(64,   128,   0.1); self.p2 = nn.MaxPool2d(2)
        self.c3 = ConvBlock(128,  256,   0.2); self.p3 = nn.MaxPool2d(2)
        self.c4 = ConvBlock(256,  512,   0.2); self.p4 = nn.MaxPool2d(2)
        self.c5 = ConvBlock(512,  1024,  0.3)
        self.u6 = nn.ConvTranspose2d(1024, 512, 2, stride=2)
        self.c6 = ConvBlock(1024, 512,  0.2)
        self.u7 = nn.ConvTranspose2d(512,  256, 2, stride=2)
        self.c7 = ConvBlock(512,  256,  0.2)
        self.u8 = nn.ConvTranspose2d(256,  128, 2, stride=2)
        self.c8 = ConvBlock(256,  128,  0.1)
        self.u9 = nn.ConvTranspose2d(128,   64, 2, stride=2)
        self.c9 = ConvBlock(128,   64,  0.1)
        self.out = nn.Conv2d(64, out_ch, 1)

    def forward(self, x):
        c1 = self.c1(x);  p1 = self.p1(c1)
        c2 = self.c2(p1); p2 = self.p2(c2)
        c3 = self.c3(p2); p3 = self.p3(c3)
        c4 = self.c4(p3); p4 = self.p4(c4)
        c5 = self.c5(p4)
        c6 = self.c6(torch.cat([self.u6(c5), c4], 1))
        c7 = self.c7(torch.cat([self.u7(c6), c3], 1))
        c8 = self.c8(torch.cat([self.u8(c7), c2], 1))
        c9 = self.c9(torch.cat([self.u9(c8), c1], 1))
        return torch.sigmoid(self.out(c9))


class AdvancedUNet(nn.Module):
    """
    Model E — Advanced U-Net.
    Improvements over base U-Net:
      1. Residual ConvBlocks  → better gradient flow, richer features
      2. ASPP bottleneck      → multi-scale context for varying occlusion sizes
      3. Attention Gates      → focus decoder on sign regions during upsampling
      4. Deep supervision     → auxiliary output at half resolution (training only)
    """
    def __init__(self, in_ch=5, out_ch=3):
        super().__init__()
        # Encoder
        self.e1 = ResConvBlock(in_ch, 64,   0.1); self.p1 = nn.MaxPool2d(2)
        self.e2 = ResConvBlock(64,   128,   0.1); self.p2 = nn.MaxPool2d(2)
        self.e3 = ResConvBlock(128,  256,   0.2); self.p3 = nn.MaxPool2d(2)
        self.e4 = ResConvBlock(256,  512,   0.2); self.p4 = nn.MaxPool2d(2)

        # Bottleneck — ASPP replaces plain ConvBlock
        self.bottleneck = ASPP(512, 1024)

        # Attention gates (gating=decoder ch, skip=encoder ch, intermediate)
        self.ag4 = AttentionGate(f_g=1024, f_x=512, f_int=256)
        self.ag3 = AttentionGate(f_g=512,  f_x=256, f_int=128)
        self.ag2 = AttentionGate(f_g=256,  f_x=128, f_int=64)
        self.ag1 = AttentionGate(f_g=128,  f_x=64,  f_int=32)

        # Decoder
        self.u4 = nn.ConvTranspose2d(1024, 512, 2, stride=2)
        self.d4 = ResConvBlock(1024, 512, 0.2)
        self.u3 = nn.ConvTranspose2d(512,  256, 2, stride=2)
        self.d3 = ResConvBlock(512,  256, 0.2)
        self.u2 = nn.ConvTranspose2d(256,  128, 2, stride=2)
        self.d2 = ResConvBlock(256,  128, 0.1)
        self.u1 = nn.ConvTranspose2d(128,   64, 2, stride=2)
        self.d1 = ResConvBlock(128,   64, 0.1)

        # Main output
        self.out_main = nn.Conv2d(64, out_ch, 1)

        # Deep supervision auxiliary output (used during training only)
        self.out_aux  = nn.Conv2d(256, out_ch, 1)

    def forward(self, x, return_aux=False):
        # Encode
        e1 = self.e1(x);  p1 = self.p1(e1)
        e2 = self.e2(p1); p2 = self.p2(e2)
        e3 = self.e3(p2); p3 = self.p3(e3)
        e4 = self.e4(p3); p4 = self.p4(e4)

        # Bottleneck
        b = self.bottleneck(p4)

        # Decode with attention-gated skip connections
        d4 = self.d4(torch.cat([self.u4(b),  self.ag4(b,  e4)], 1))
        d3 = self.d3(torch.cat([self.u3(d4), self.ag3(d4, e3)], 1))
        d2 = self.d2(torch.cat([self.u2(d3), self.ag2(d3, e2)], 1))
        d1 = self.d1(torch.cat([self.u1(d2), self.ag1(d2, e1)], 1))

        out = torch.sigmoid(self.out_main(d1))

        if return_aux:
            aux = torch.sigmoid(self.out_aux(d3))   # half-res auxiliary
            return out, aux
        return out


# ═══════════════════════════════════════════════════════════════
# LOSS FUNCTIONS
# ═══════════════════════════════════════════════════════════════

def _gauss_win(ws=11, sigma=1.5, C=3, device='cpu'):
    coords = torch.arange(ws, dtype=torch.float32, device=device) - ws//2
    g = torch.exp(-(coords**2)/(2*sigma**2)); g = g/g.sum()
    w = g.view(1,1,1,ws).transpose(2,3) @ g.view(1,1,1,ws)
    return w.expand(C,1,ws,ws).contiguous()

def ssim_loss(x, y, ws=11, eps=1e-8):
    x = x.clamp(0,1); y = y.clamp(0,1)
    C  = x.shape[1]
    win = _gauss_win(ws, 1.5, C, x.device)
    pad = ws//2
    mu_x  = F.conv2d(x,   win, padding=pad, groups=C)
    mu_y  = F.conv2d(y,   win, padding=pad, groups=C)
    sg_x2 = (F.conv2d(x*x, win, padding=pad, groups=C)-mu_x**2).clamp(min=0)
    sg_y2 = (F.conv2d(y*y, win, padding=pad, groups=C)-mu_y**2).clamp(min=0)
    sg_xy =  F.conv2d(x*y, win, padding=pad, groups=C)-mu_x*mu_y
    c1,c2 = 0.01**2, 0.03**2
    ssim  = ((2*mu_x*mu_y+c1)*(2*sg_xy+c2)) / \
            ((mu_x**2+mu_y**2+c1)*(sg_x2+sg_y2+c2)+eps)
    return 1.0 - ssim.mean()

def edge_loss(pred, gt):
    """Sobel edge map L1 — preserves sharp sign boundaries."""
    def sobel(x):
        kx = torch.tensor([[-1,0,1],[-2,0,2],[-1,0,1]],
                           dtype=torch.float32, device=x.device)
        ky = kx.t()
        kx = kx.view(1,1,3,3).expand(x.shape[1],-1,-1,-1)
        ky = ky.view(1,1,3,3).expand(x.shape[1],-1,-1,-1)
        gx = F.conv2d(x, kx, padding=1, groups=x.shape[1])
        gy = F.conv2d(x, ky, padding=1, groups=x.shape[1])
        return torch.sqrt(gx**2 + gy**2 + 1e-8)
    return F.l1_loss(sobel(pred), sobel(gt))

def region_weights(occ_mask, bbox_mask=None):
    """
    Returns per-pixel weight map.
    If bbox_mask not supplied, use dilated occ_mask as proxy.
    """
    occ  = occ_mask.float()
    if bbox_mask is None:
        # proxy: anything near the occluded region is 'sign'
        bbox = occ
    else:
        bbox = bbox_mask.float()
    bbox = bbox.expand_as(occ)
    region_A = bbox * occ                # hidden sign  → W_HIDDEN
    region_B = bbox * (1.0 - occ)        # visible sign → W_VISIBLE
    region_C = 1.0 - bbox                # background   → W_BG
    return (W_HIDDEN  * region_A +
            W_VISIBLE * region_B +
            W_BG      * region_C)

# --- per-model loss functions ---

def loss_A(pred, gt, occ_mask):
    """Model A — plain MSE."""
    return F.mse_loss(pred, gt)

def loss_B(pred, gt, occ_mask):
    """Model B — plain MSE (same as A but with 5ch input)."""
    return F.mse_loss(pred, gt)

def loss_C(pred, gt, occ_mask):
    """Model C — 3-region weighted MSE."""
    w   = region_weights(occ_mask)
    w   = w.expand_as(pred)
    return (w * (pred - gt)**2).mean()

def loss_D(pred, gt, occ_mask):
    """Model D — 3-region MSE + SSIM + L1 on hidden region."""
    w    = region_weights(occ_mask).expand_as(pred)
    mse  = (w * (pred - gt)**2).mean()
    ss   = ssim_loss(pred, gt)
    occ3 = occ_mask.expand_as(pred)
    n    = occ3.sum().clamp(min=1)
    l1   = ((pred - gt).abs() * occ3).sum() / n
    return 0.5*mse + 0.3*ss + 0.2*l1

def loss_E(pred, gt, occ_mask, aux=None):
    """
    Model E — full composite loss:
      0.40 × region-weighted MSE
      0.25 × SSIM
      0.20 × L1 on hidden region
      0.10 × edge loss (Sobel)
      0.05 × deep supervision auxiliary (if aux provided)
    """
    w    = region_weights(occ_mask).expand_as(pred)
    mse  = (w * (pred - gt)**2).mean()
    ss   = ssim_loss(pred, gt)
    occ3 = occ_mask.expand_as(pred)
    n    = occ3.sum().clamp(min=1)
    l1   = ((pred - gt).abs() * occ3).sum() / n
    el   = edge_loss(pred, gt)

    loss = 0.40*mse + 0.25*ss + 0.20*l1 + 0.10*el

    if aux is not None:
        # downsample gt to aux resolution
        gt_ds = F.interpolate(gt, size=aux.shape[-2:],
                              mode='bilinear', align_corners=False)
        loss = loss + 0.05 * F.mse_loss(aux, gt_ds)

    return loss


# ═══════════════════════════════════════════════════════════════
# MODEL REGISTRY
# ═══════════════════════════════════════════════════════════════

MODELS = [
    {
        "name"    : "Model_A_Base_UNet",
        "in_ch"   : 3,
        "arch"    : "unet",
        "loss_fn" : loss_A,
        "save_dir": "model_A_base_unet",
        "ckpt"    : "best_model_A.pth",
    },
    {
        "name"    : "Model_B_Mask_UNet",
        "in_ch"   : 5,
        "arch"    : "unet",
        "loss_fn" : loss_B,
        "save_dir": "model_B_mask_unet",
        "ckpt"    : "best_model_B.pth",
    },
    {
        "name"    : "Model_C_ROI_UNet",
        "in_ch"   : 5,
        "arch"    : "unet",
        "loss_fn" : loss_C,
        "save_dir": "model_C_roi_unet",
        "ckpt"    : "best_model_C.pth",
    },
    {
        "name"    : "Model_D_Enhanced_UNet",
        "in_ch"   : 5,
        "arch"    : "unet",
        "loss_fn" : loss_D,
        "save_dir": "model_D_enhanced_unet",
        "ckpt"    : "best_model_D.pth",
    },
    {
        "name"    : "Model_E_Advanced_UNet",
        "in_ch"   : 5,
        "arch"    : "advanced",
        "loss_fn" : loss_E,
        "save_dir": "model_E_advanced_unet",
        "ckpt"    : "best_model_E.pth",
    },
]


# ═══════════════════════════════════════════════════════════════
# SAVE HELPERS
# ═══════════════════════════════════════════════════════════════

def save_json(path, data):
    with open(path, 'w') as f:
        json.dump(data, f, indent=2)

def save_csv(history, path):
    with open(path, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['epoch', 'train_loss', 'val_loss'])
        for i, (tr, va) in enumerate(
                zip(history['train'], history['val']), 1):
            w.writerow([i, f"{tr:.6f}", f"{va:.6f}"])

def save_curve(history, path, model_name):
    if not _HAVE_PLT:
        return
    plt.figure(figsize=(8,4))
    plt.plot(history['train'], label='train')
    plt.plot(history['val'],   label='val')
    plt.title(f'{model_name} — loss curve')
    plt.xlabel('Epoch'); plt.ylabel('Loss')
    plt.legend(); plt.grid(True); plt.tight_layout()
    plt.savefig(path, dpi=120); plt.close()


# ═══════════════════════════════════════════════════════════════
# TRAIN ONE MODEL
# ═══════════════════════════════════════════════════════════════

def train_model(cfg, train_samples, val_samples):
    name     = cfg['name']
    save_dir = cfg['save_dir']
    os.makedirs(save_dir, exist_ok=True)
    write_run_config(save_dir, cfg, train_samples, val_samples)

    print(f"\n{'='*64}")
    print(f"  Training : {name}")
    print(f"  Arch     : {cfg['arch'].upper()}")
    print(f"  Input ch : {cfg['in_ch']}")
    print(f"  Save dir : {save_dir}/")
    print(f"{'='*64}")

    # datasets
    train_ds = SignDataset(train_samples, TARGET_SIZE,
                           in_ch=cfg['in_ch'], augment=True)
    val_ds   = SignDataset(val_samples,   TARGET_SIZE,
                           in_ch=cfg['in_ch'], augment=False)

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE,
                              shuffle=True,  num_workers=NUM_WORKERS,
                              pin_memory=True, collate_fn=collate_fn,
                              drop_last=True)
    val_loader   = DataLoader(val_ds,   batch_size=BATCH_SIZE,
                              shuffle=False, num_workers=NUM_WORKERS,
                              pin_memory=True, collate_fn=collate_fn)

    # model
    if cfg['arch'] == 'advanced':
        model = AdvancedUNet(in_ch=cfg['in_ch'], out_ch=3).to(DEVICE)
    else:
        model = UNet(in_ch=cfg['in_ch'], out_ch=3).to(DEVICE)

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  Parameters : {n_params:,}")

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=6, min_lr=1e-6)

    best_val         = float('inf')
    best_epoch       = 0
    patience_counter = 0
    history          = {'train': [], 'val': []}
    start_time       = time.time()
    is_advanced      = cfg['arch'] == 'advanced'
    loss_fn          = cfg['loss_fn']

    start_epoch = 0
    ck_path = os.path.join(save_dir, cfg['ckpt'])
    fin_path = os.path.join(save_dir, cfg['ckpt'].replace('best', 'final'))
    if RESUME and os.path.exists(ck_path):
        ck = torch.load(ck_path, map_location=DEVICE)
        if os.path.exists(fin_path):
            print(f"  RESUME: {name} already finished (final checkpoint exists) - skipped")
            return float(ck.get('best_val', float('nan'))), int(ck.get('epoch', 0))
        model.load_state_dict(ck['model_state_dict'])
        optimizer.load_state_dict(ck['optimizer_state_dict'])
        scheduler.load_state_dict(ck['scheduler_state_dict'])
        best_val, best_epoch, history = float(ck['best_val']), int(ck['epoch']), ck['history']
        start_epoch = int(ck['epoch'])
        print(f"  RESUME: continuing {name} from its best checkpoint at epoch {start_epoch} (best val {best_val:.5f})")
        print("          epochs after that checkpoint are repeated; the random state is not restored")

    for epoch in range(start_epoch, EPOCHS):

        # ── train ──────────────────────────────────────────────
        model.train()
        train_loss = 0.0
        skipped    = 0

        for x, y, occ_mask in train_loader:
            x        = x.to(DEVICE)
            y        = y.to(DEVICE)
            occ_mask = occ_mask.to(DEVICE)

            optimizer.zero_grad(set_to_none=True)

            if is_advanced:
                pred, aux = model(x, return_aux=True)
                loss = loss_fn(pred, y, occ_mask, aux=aux)
            else:
                pred = model(x)
                loss = loss_fn(pred, y, occ_mask)

            if not torch.isfinite(loss):
                skipped += 1
                continue

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            train_loss += loss.item()

        n_valid     = max(1, len(train_loader) - skipped)
        train_loss /= n_valid

        # ── validate ───────────────────────────────────────────
        model.eval()
        val_loss = 0.0

        with torch.no_grad():
            for x, y, occ_mask in val_loader:
                x        = x.to(DEVICE)
                y        = y.to(DEVICE)
                occ_mask = occ_mask.to(DEVICE)

                if is_advanced:
                    pred = model(x, return_aux=False)
                else:
                    pred = model(x)

                loss = loss_fn(pred, y, occ_mask)
                if torch.isfinite(loss):
                    val_loss += loss.item()

        val_loss /= max(1, len(val_loader))

        history['train'].append(float(train_loss))
        history['val'].append(float(val_loss))
        scheduler.step(val_loss)

        lr_now = optimizer.param_groups[0]['lr']
        print(f"  Epoch {epoch+1:03d}/{EPOCHS}"
              f"  train={train_loss:.5f}"
              f"  val={val_loss:.5f}"
              f"  lr={lr_now:.2e}")

        if val_loss < best_val:
            best_val         = val_loss
            best_epoch       = epoch + 1
            patience_counter = 0
            torch.save({
                'epoch'             : epoch + 1,
                'model_name'        : name,
                'arch'              : cfg['arch'],
                'in_ch'             : cfg['in_ch'],
                'model_state_dict'  : model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'scheduler_state_dict': scheduler.state_dict(),
                'best_val'          : best_val,
                'history'           : history,
            }, os.path.join(save_dir, cfg['ckpt']))
            print(f"    ✓ Best model saved  (val={best_val:.5f})")
        else:
            patience_counter += 1
            if patience_counter >= EARLY_STOP:
                print(f"  Early stop at epoch {epoch+1}")
                break

    elapsed = time.time() - start_time

    # save final checkpoint
    torch.save({
        'model_name'       : name,
        'arch'             : cfg['arch'],
        'in_ch'            : cfg['in_ch'],
        'model_state_dict' : model.state_dict(),
        'history'          : history,
    }, os.path.join(save_dir, cfg['ckpt'].replace('best', 'final')))

    # save logs
    save_json(os.path.join(save_dir, 'history.json'), history)
    save_csv(history, os.path.join(save_dir, 'epoch_log.csv'))
    save_curve(history, os.path.join(save_dir, 'loss_curve.png'), name)
    save_json(os.path.join(save_dir, 'training_summary.json'), {
        'model_name'       : name,
        'arch'             : cfg['arch'],
        'in_ch'            : cfg['in_ch'],
        'best_val_loss'    : best_val,
        'best_epoch'       : best_epoch,
        'epochs_completed' : len(history['train']),
        'duration_seconds' : elapsed,
        'parameters'       : n_params,
    })

    print(f"\n  Finished {name}")
    print(f"  Best val : {best_val:.5f} at epoch {best_epoch}")
    print(f"  Time     : {elapsed/60:.1f} min")
    print(f"  Saved to : {save_dir}/")

    return best_val, best_epoch


# ═══════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════

def main():
    global DATA_ROOT, MANIFEST, BBOX_MODE, SEED, RUN_SUFFIX, EPOCHS, RESUME, ONE_LEVEL
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", default=DATA_ROOT)
    ap.add_argument("--manifest", default=None)
    ap.add_argument("--bbox-mode", choices=["dilated", "real"], default=BBOX_MODE)
    ap.add_argument("--only", nargs="*", default=None, help="train only these models, e.g. --only A E")
    ap.add_argument("--suffix", default=RUN_SUFFIX)
    ap.add_argument("--epochs", type=int, default=EPOCHS)
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--one-level-per-image", action="store_true", help="training: each crop appears once per epoch at a random occlusion level (validation still uses all levels)")
    ap.add_argument("--resume", action="store_true", help="continue interrupted models from their best checkpoint; finished models are skipped")
    args = ap.parse_args()
    RESUME = args.resume
    ONE_LEVEL = args.one_level_per_image
    DATA_ROOT, BBOX_MODE, RUN_SUFFIX, EPOCHS, SEED = args.data_root, args.bbox_mode, args.suffix, args.epochs, args.seed
    MANIFEST = args.manifest or os.path.join(DATA_ROOT, "manifest_crops.json")
    set_seed(SEED)

    print("Loading manifest...")
    train_samples, val_samples = load_split(MANIFEST, DATA_ROOT)
    models = [dict(m, save_dir=m["save_dir"] + RUN_SUFFIX) for m in MODELS
              if not args.only or m["name"].split("_")[1] in args.only]
    print("Models:", [m["name"] for m in models])

    results = []

    for cfg in models:
        best_val, best_epoch = train_model(cfg, train_samples, val_samples)
        results.append({
            'model'     : cfg['name'],
            'best_val'  : best_val,
            'best_epoch': best_epoch,
            'save_dir'  : cfg['save_dir'],
        })

    # ── final comparison ──────────────────────────────────────
    print(f"\n{'='*64}")
    print("  ALL MODELS TRAINING COMPLETE")
    print(f"{'='*64}")
    print(f"  {'Model':<30} {'Best Val':>10} {'Epoch':>7}")
    print("  " + "-" * 52)
    for r in results:
        print(f"  {r['model']:<30} {r['best_val']:>10.5f} {r['best_epoch']:>7}")

    save_json(f"training_all_results{RUN_SUFFIX}.json", results)
    print(f"\n  Summary saved -> training_all_results{RUN_SUFFIX}.json")
    print("\nNext step: evaluate ONCE on the test split with a separate script (test was never used here).")


if __name__ == "__main__":
    main()
