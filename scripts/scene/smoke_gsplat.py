"""Smoke test of the gsplat install (env rsim-scene-gs): rasterize 1000 random Gaussians and backprop once.

    ~/miniforge3/envs/rsim-scene-gs/bin/python scripts/scene/smoke_gsplat.py
"""
import time

import gsplat
import torch

dev = "cuda"
N = 1000
g = torch.Generator(device=dev).manual_seed(0)
means = (torch.rand(N, 3, device=dev, generator=g) - 0.5) * 2 + torch.tensor([0, 0, 4.0], device=dev)
quats = torch.nn.functional.normalize(torch.randn(N, 4, device=dev, generator=g), dim=-1)
scales = torch.full((N, 3), 0.05, device=dev)
opac = torch.full((N,), 0.8, device=dev)
colors = torch.rand(N, 3, device=dev, generator=g).requires_grad_(True)
K = torch.tensor([[300.0, 0, 160], [0, 300.0, 120], [0, 0, 1]], device=dev)[None]
view = torch.eye(4, device=dev)[None]
t0 = time.time()
img, alpha, meta = gsplat.rasterization(means, quats, scales, opac, colors, view, K, 320, 240)
img.sum().backward()
torch.cuda.synchronize()
print(f"gsplat {gsplat.__version__} torch {torch.__version__} cuda {torch.version.cuda} "
      f"device {torch.cuda.get_device_name(0)}")
print(f"image {tuple(img.shape)} mean {img.mean().item():.4f} alpha>0 frac {(alpha > 0).float().mean().item():.3f} "
      f"grad finite {bool(torch.isfinite(colors.grad).all())} time {time.time() - t0:.2f}s")
print("GSPLAT_OK" if img.abs().sum() > 0 and torch.isfinite(colors.grad).all() else "GSPLAT_FAIL")
