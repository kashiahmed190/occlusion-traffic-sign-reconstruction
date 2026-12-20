"""Models F (Partial-Convolution U-Net) and G (ViT inpainter) for the photo-level split protocol.

F and G are the former models H and I of the earlier submission, relabelled because
the earlier F and G were dropped.  Architectures and losses are copied unchanged from
train_baseline_models.py; only the data, split and training loop are now the ones of
train_all_models_v2.py, so A-E and F-G are trained identically (AdamW 1e-4, batch 8,
<=60 epochs, early stop 12, same augmentation, same photo-level split).
Both models receive the same 5-channel input as Models B-E (image, occlusion mask,
15x15 dilation); F derives its validity mask as 1 - occlusion mask.
"""
import torch, torch.nn as nn, torch.nn.functional as F

W_HIDDEN, W_BG = 1.0, 0.1


class PartialConv2d(nn.Conv2d):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.register_buffer('weight_mask_updater', torch.ones(1, 1, self.kernel_size[0], self.kernel_size[1]))
        self.slide_win_size = self.kernel_size[0] * self.kernel_size[1]

    def forward(self, x, mask_in):
        with torch.no_grad():
            update_mask = F.conv2d(mask_in, self.weight_mask_updater.to(x.dtype), bias=None, stride=self.stride, padding=self.padding)
            mask_ratio = self.slide_win_size / (update_mask + 1e-8)
            update_mask = torch.clamp(update_mask, 0, 1)
            mask_ratio = mask_ratio * update_mask
        raw_out = super().forward(x * mask_in)
        if self.bias is not None:
            b = self.bias.view(1, -1, 1, 1)
            out = ((raw_out - b) * mask_ratio + b) * update_mask
        else:
            out = raw_out * mask_ratio
        return out, update_mask


class PConvBlock(nn.Module):
    def __init__(self, in_ch, out_ch, kernel=3, stride=1, norm=True, act='relu'):
        super().__init__()
        self.pconv = PartialConv2d(in_ch, out_ch, kernel, stride=stride, padding=kernel // 2, bias=not norm)
        self.bn = nn.BatchNorm2d(out_ch) if norm else nn.Identity()
        self.act = nn.ReLU(inplace=True) if act == 'relu' else nn.LeakyReLU(0.2, inplace=True) if act == 'leaky' else nn.Identity()

    def forward(self, x, mask):
        x, mask = self.pconv(x, mask)
        return self.act(self.bn(x)), mask


class PConvUNet(nn.Module):
    def __init__(self, in_ch=5, out_ch=3):
        super().__init__()
        self.e1 = PConvBlock(in_ch, 64, 7, 2); self.e2 = PConvBlock(64, 128, 5, 2)
        self.e3 = PConvBlock(128, 256, 3, 2);  self.e4 = PConvBlock(256, 512, 3, 2); self.e5 = PConvBlock(512, 512, 3, 2)
        self.d5 = PConvBlock(1024, 512, act='leaky'); self.d4 = PConvBlock(768, 256, act='leaky')
        self.d3 = PConvBlock(384, 128, act='leaky');  self.d2 = PConvBlock(192, 64, act='leaky')
        self.d1 = PConvBlock(64 + in_ch, 32, act='leaky')
        self.out_conv = nn.Conv2d(32, out_ch, 1)

    @staticmethod
    def _up(x, size):
        return F.interpolate(x, size=size, mode='nearest')

    def forward(self, x, mask):
        m0 = mask
        x1, m1 = self.e1(x, m0); x2, m2 = self.e2(x1, m1); x3, m3 = self.e3(x2, m2)
        x4, m4 = self.e4(x3, m3); x5, m5 = self.e5(x4, m4)
        d5, dm5 = self.d5(torch.cat([self._up(x5, x4.shape[-2:]), x4], 1), torch.max(self._up(m5, m4.shape[-2:]), m4))
        d4, dm4 = self.d4(torch.cat([self._up(d5, x3.shape[-2:]), x3], 1), torch.max(self._up(dm5, m3.shape[-2:]), m3))
        d3, dm3 = self.d3(torch.cat([self._up(d4, x2.shape[-2:]), x2], 1), torch.max(self._up(dm4, m2.shape[-2:]), m2))
        d2, dm2 = self.d2(torch.cat([self._up(d3, x1.shape[-2:]), x1], 1), torch.max(self._up(dm3, m1.shape[-2:]), m1))
        d1, _ = self.d1(torch.cat([self._up(d2, x.shape[-2:]), x], 1), torch.max(self._up(dm2, m0.shape[-2:]), m0))
        return torch.sigmoid(self.out_conv(d1))


class PConvAdapter(nn.Module):
    """Gives the partial-convolution U-Net the same call signature model(x) as the other models."""
    def __init__(self, in_ch=5, out_ch=3):
        super().__init__()
        self.core = PConvUNet(in_ch, out_ch)

    def forward(self, x):
        valid = 1.0 - x[:, 3:4]            # channel 3 = occlusion mask (1 = hidden)
        return self.core(x, valid)


class ViTInpainter(nn.Module):
    def __init__(self, in_ch=5, out_ch=3, img_size=256, patch=16, embed_dim=384, depth=6, n_heads=6, mlp_ratio=4.0):
        super().__init__()
        assert img_size % patch == 0
        self.patch, self.grid, self.out_ch = patch, img_size // patch, out_ch
        self.patch_embed = nn.Conv2d(in_ch, embed_dim, kernel_size=patch, stride=patch)
        self.pos_embed = nn.Parameter(torch.zeros(1, self.grid * self.grid, embed_dim))
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        layer = nn.TransformerEncoderLayer(d_model=embed_dim, nhead=n_heads, dim_feedforward=int(embed_dim * mlp_ratio),
                                           dropout=0.1, activation='gelu', batch_first=True)
        self.transformer = nn.TransformerEncoder(layer, num_layers=depth)
        self.norm = nn.LayerNorm(embed_dim)
        self.head = nn.Linear(embed_dim, patch * patch * out_ch)

    def forward(self, x):
        B = x.shape[0]
        t = self.patch_embed(x).flatten(2).transpose(1, 2) + self.pos_embed
        t = self.norm(self.transformer(t))
        pix = self.head(t).view(B, self.grid, self.grid, self.patch, self.patch, self.out_ch)
        pix = pix.permute(0, 5, 1, 3, 2, 4).contiguous()
        return torch.sigmoid(pix.view(B, self.out_ch, self.grid * self.patch, self.grid * self.patch))


def build(arch, in_ch=5, out_ch=3):
    return PConvAdapter(in_ch, out_ch) if arch == "pconv" else ViTInpainter(in_ch, out_ch)


def total_variation_loss(pred, hole):
    tv_h = ((pred[:, :, 1:, :] - pred[:, :, :-1, :]).abs() * hole[:, :, 1:, :]).mean()
    tv_w = ((pred[:, :, :, 1:] - pred[:, :, :, :-1]).abs() * hole[:, :, :, :-1]).mean()
    return tv_h + tv_w


def loss_F(pred, gt, occ_mask):
    """Hole/valid L1 + total variation (the VGG perceptual and style terms of the original method are omitted)."""
    hole = occ_mask.expand_as(pred); valid = 1.0 - hole
    l_hole = ((pred - gt).abs() * hole).sum() / hole.sum().clamp(min=1)
    l_valid = ((pred - gt).abs() * valid).sum() / valid.sum().clamp(min=1)
    return 6.0 * l_hole + 1.0 * l_valid + 0.1 * total_variation_loss(pred, hole)


def loss_G(pred, gt, occ_mask):
    """Region-weighted MSE + hidden-region L1 (0.7 / 0.3)."""
    occ = occ_mask.float()
    w = (W_HIDDEN * occ + W_BG * (1.0 - occ)).expand_as(pred)
    hole = occ_mask.expand_as(pred)
    l1 = ((pred - gt).abs() * hole).sum() / hole.sum().clamp(min=1)
    return 0.7 * (w * (pred - gt) ** 2).mean() + 0.3 * l1


MODELS_FG = [
    {"name": "Model_F_PartialConv_UNet", "in_ch": 5, "arch": "pconv", "loss_fn": loss_F, "save_dir": "fg_model_F_partialconv_unet", "ckpt": "best_model_F.pth"},
    {"name": "Model_G_ViT_Inpainter",   "in_ch": 5, "arch": "vit",   "loss_fn": loss_G, "save_dir": "fg_model_G_vit_inpainter",   "ckpt": "best_model_G.pth"},
]
