"""CNN building blocks: on-the-fly augmentation (D4, sub-pixel translation, test-like noise) and a
small pre-activation ResNet with a mass head and an auxiliary lens-position head."""
import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from common import CENTER, GAIN_TEST, SIGMA_TEST

INPUT_SCALE = 0.3  # arcsinh(x / INPUT_SCALE): compresses the 300:1 dynamic range


def preprocess(x):
    """Network input transform: arcsinh is linear near 0 (keeps the noise Gaussian-like) and
    logarithmic for bright pixels, so faint arcs and bright rings share a usable range."""
    return torch.asinh(x / INPUT_SCALE)


def d4(x, k):
    """Apply the k-th element (0..7) of the dihedral group to a (B,1,H,W) batch.
    The image centre (31.5, 31.5) is a fixed point of all eight transforms."""
    if k >= 4:
        x = torch.flip(x, dims=(-1,))
    return torch.rot90(x, k % 4, dims=(-2, -1))


def d4_point(dx, dy, k):
    """Same transform applied to an offset (dx, dy) from the centre (x = column, y = row)."""
    if k >= 4:
        dx = -dx
    for _ in range(k % 4):  # rot90 (dims=(-2,-1)) maps (row, col) -> (W-1-col, row)
        dx, dy = dy, -dx
    return dx, dy


def translate(x, dx, dy, mode="bicubic"):
    """Move image content by (dx, dy) pixels (dx along columns, dy along rows); zero padding."""
    B, _, H, W = x.shape
    theta = torch.zeros(B, 2, 3, dtype=x.dtype, device=x.device)
    theta[:, 0, 0] = 1
    theta[:, 1, 1] = 1
    theta[:, 0, 2] = -2 * dx / W
    theta[:, 1, 2] = -2 * dy / H
    grid = F.affine_grid(theta, x.shape, align_corners=False)
    out = F.grid_sample(x, grid, mode=mode, padding_mode="zeros", align_corners=False)
    return out.clamp_min(0) if mode == "bicubic" else out


def add_noise_t(x, sigma, gain, gen=None):
    """Gaussian background + Poisson-like term; sigma, gain: (B,) tensors (gain=inf -> none)."""
    var = sigma.view(-1, 1, 1, 1) ** 2 + x.clamp_min(0) / gain.view(-1, 1, 1, 1)
    return x + var.sqrt() * torch.randn(x.shape, generator=gen, dtype=x.dtype, device=x.device)


class ShiftSampler:
    """Draws lens offsets. Default: isotropic Gaussian with given std, truncated at max_shift.
    If `empirical` offsets are given (e.g. predicted on the test set), resample them + jitter."""

    def __init__(self, std=4.0, max_shift=14.0, empirical=None, jitter=1.0):
        """std: Gaussian prior width (px); max_shift: clip (px); empirical: (N, 2) offsets to resample;
        jitter: std (px) of the Gaussian noise added to resampled offsets."""
        self.std, self.max_shift, self.jitter = std, max_shift, jitter
        self.emp = None if empirical is None else torch.as_tensor(empirical, dtype=torch.float32)

    def __call__(self, n, gen=None):
        """Return n offsets as a (n, 2) tensor [dx, dy] in pixels."""
        if self.emp is not None:
            idx = torch.randint(len(self.emp), (n,), generator=gen)
            s = self.emp[idx] + self.jitter * torch.randn(n, 2, generator=gen)
            # random D4 on the offset so that the distribution is symmetrised
            s = s * torch.where(torch.rand(n, 2, generator=gen) < 0.5, -1.0, 1.0)
            swap = torch.rand(n, generator=gen) < 0.5
            s[swap] = s[swap][:, [1, 0]]
        else:
            s = self.std * torch.randn(n, 2, generator=gen)
        return s.clamp(-self.max_shift, self.max_shift)


def augment(x, shift_sampler, gen=None, noise=True):
    """x: clean (B,1,64,64). Returns noisy augmented batch and the lens offset (B,2) [dx, dy]."""
    B = x.shape[0]
    # order matters: rotate/flip, then shift, then add noise (in the test set the noise is
    # added to the already off-centre image, so padded borders must be noisy too)
    k = int(torch.randint(8, (1,), generator=gen))
    x = d4(x, k)
    s = shift_sampler(B, gen)
    x = translate(x, s[:, 0], s[:, 1])
    if noise:
        sigma = 0.115 + 0.04 * torch.rand(B, generator=gen)
        gain = torch.exp(math.log(15) + (math.log(120) - math.log(15)) * torch.rand(B, generator=gen))
        gain[torch.rand(B, generator=gen) < 0.15] = float("inf")
        x = add_noise_t(x, sigma, gain, gen)
    return x, s


# ----------------------------------------------------------------------------------------------
class PreActBlock(nn.Module):
    """Pre-activation residual block (He et al., 2016): BN-GELU-conv twice, plus a shortcut
    (1x1 conv when the shape changes). Optional spatial dropout between the two convolutions."""

    def __init__(self, cin, cout, stride=1, drop=0.0):
        super().__init__()
        self.bn1 = nn.BatchNorm2d(cin)
        self.conv1 = nn.Conv2d(cin, cout, 3, stride, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(cout)
        self.conv2 = nn.Conv2d(cout, cout, 3, 1, 1, bias=False)
        self.drop = nn.Dropout2d(drop) if drop else nn.Identity()
        self.short = None
        if stride != 1 or cin != cout:
            self.short = nn.Conv2d(cin, cout, 1, stride, bias=False)

    def forward(self, x):
        """(B, cin, H, W) -> (B, cout, H/stride, W/stride)."""
        o = F.gelu(self.bn1(x))
        sc = self.short(o) if self.short is not None else x
        o = self.conv1(o)
        o = self.conv2(self.drop(F.gelu(self.bn2(o))))
        return o + sc


class LensNet(nn.Module):
    """Pre-activation ResNet, 64x64 -> 4x4 feature map. Heads: mass (1) and lens offset (2).
    Global average pooling makes the mass head (nearly) translation invariant; CoordConv-free on
    purpose because the lens is not at a fixed position in the test set."""

    def __init__(self, width=32, drop=0.1):
        """width: channels of the first stage (doubled at each of the 3 downsamplings);
        drop: spatial dropout rate in the second block of each stage."""
        super().__init__()
        w = width
        # 5x5 stride-2 stem: images are PSF-smoothed, so 64->32 loses little; 4x cheaper on CPU
        self.stem = nn.Sequential(nn.Conv2d(1, w, 5, 2, 2, bias=False))
        self.layers = nn.Sequential(
            PreActBlock(w, w), PreActBlock(w, w, drop=drop),                          # 32x32
            PreActBlock(w, 2 * w, 2), PreActBlock(2 * w, 2 * w, drop=drop),          # 16x16
            PreActBlock(2 * w, 4 * w, 2), PreActBlock(4 * w, 4 * w, drop=drop),      # 8x8
            PreActBlock(4 * w, 8 * w, 2), PreActBlock(8 * w, 8 * w, drop=drop),      # 4x4
        )
        self.bn = nn.BatchNorm2d(8 * w)
        self.mass_head = nn.Sequential(nn.Linear(16 * w, 128), nn.GELU(), nn.Dropout(0.2), nn.Linear(128, 1))
        # position head keeps spatial information (flatten of a reduced map)
        self.pos_conv = nn.Conv2d(8 * w, 16, 1)
        self.pos_head = nn.Sequential(nn.Linear(16 * 4 * 4, 128), nn.GELU(), nn.Linear(128, 2))

    def forward(self, x):
        """x: raw images (B, 1, 64, 64). Returns standardised mass (B,) and lens offset (B, 2) in px."""
        h = F.gelu(self.bn(self.layers(self.stem(preprocess(x)))))
        # mean + max pooling: the mass head does not depend on where the lens sits in the image
        pooled = torch.cat([h.mean((2, 3)), h.amax((2, 3))], 1)
        mass = self.mass_head(pooled).squeeze(1)
        pos = self.pos_head(self.pos_conv(h).flatten(1))
        return mass, pos


class EMA:
    """Exponential moving average of the model weights; the averaged weights are the ones evaluated
    and saved, which smooths out the noise of the last optimisation steps."""

    def __init__(self, model, decay=0.995):
        self.decay = decay
        self.shadow = {k: v.detach().clone() for k, v in model.state_dict().items()}

    @torch.no_grad()
    def update(self, model):
        """shadow <- decay * shadow + (1 - decay) * weights; integer buffers are copied as is."""
        for k, v in model.state_dict().items():
            if v.dtype.is_floating_point:
                self.shadow[k].mul_(self.decay).add_(v.detach(), alpha=1 - self.decay)
            else:
                self.shadow[k].copy_(v)

    def copy_to(self, model):
        """Load the averaged weights into `model`."""
        model.load_state_dict(self.shadow)


@torch.no_grad()
def predict_tta(model, X, batch=256):
    """D4 test-time augmentation; offsets are mapped back to the original frame."""
    model.eval()
    X = torch.as_tensor(X, dtype=torch.float32)
    if X.ndim == 3:
        X = X[:, None]
    masses, offs = [], []
    for k in range(8):
        m_k, o_k = [], []
        for i in range(0, len(X), batch):
            m, p = model(d4(X[i:i + batch], k))
            m_k.append(m)
            o_k.append(p)
        m_k, o_k = torch.cat(m_k), torch.cat(o_k)
        # invert the transform on the offset: apply inverse element
        dx, dy = o_k[:, 0], o_k[:, 1]
        inv = {0: 0, 1: 3, 2: 2, 3: 1, 4: 4, 5: 5, 6: 6, 7: 7}[k]
        dx, dy = d4_point(dx, dy, inv)
        masses.append(m_k)
        offs.append(torch.stack([dx, dy], 1))
    return torch.stack(masses).numpy(), torch.stack(offs).numpy()  # (8,N), (8,N,2)
