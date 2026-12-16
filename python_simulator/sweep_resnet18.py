
"""10,000-image CIFAR-10 Pareto sweep with the verified bit-exact model."""
import argparse, time, json
import torch
from smmx.resnet18 import (build_cifar_resnet18, load_weights, cifar_loaders,
                           calibrate, QResNet18, finetune)
from smmx.exact_mm import pick_engine

p = argparse.ArgumentParser()
p.add_argument('--ckpt', default=None)
p.add_argument('--finetune', type=int, default=0)
p.add_argument('--images', type=int, default=10000)
p.add_argument('--batch', type=int, default=64)
p.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
p.add_argument('--engine', default='auto', choices=['auto', 'f64', 'f32split', 'i64'])
p.add_argument('--calib-batches', type=int, default=8)
p.add_argument('--out', default='sweep_resnet18.json')
a = p.parse_args()

m = build_cifar_resnet18()
if a.finetune:
    m = finetune(m, a.finetune, a.device)
    a.ckpt = a.ckpt or 'cifar10_resnet18.pth'
m = load_weights(m, a.ckpt or 'cifar10_resnet18.pth').to(a.device).eval()
_, te = cifar_loaders(bs=a.batch)
q = QResNet18(m, calibrate(m, te, a.device, a.calib_batches), a.device)
eng = pick_engine(a.device) if a.engine == 'auto' else a.engine

correct = n = 0; tiles = cycles = mults = naive = 0
t0 = time.time()
with torch.inference_mode():
    for xb, yb in te:
        if n >= a.images: break
        xb = xb[:min(a.batch, a.images - n)]
        st = []
        logits = q(xb.to(a.device), engine=eng, stats_out=st)
        pred = logits.argmax(1).cpu()
        correct += (pred == yb[:len(pred)]).sum().item(); n += len(pred)
        tiles += sum(s['tiles'] for s in st)
        cycles += sum(s['cycles'] for s in st)
        mults += sum(s['mults'] for s in st)
        naive += sum(s['naive_mults'] for s in st)
dt = time.time() - t0

res = dict(model='cifar_resnet18', images=n, accuracy=100 * correct / n,
           wall_seconds=dt, device=a.device, engine=eng, tiles=tiles,
           cycles=cycles, hw_ms_at_1GHz=cycles / 1e6, mce=32768 / (8 * 3136),
           leaf_mults=mults, naive_mults=naive, mult_saving=1 - mults / naive,
           tiles_per_image=tiles / n, cycles_per_image=cycles / n)
json.dump(res, open(a.out, 'w'), indent=1)
print(json.dumps(res, indent=1))
print(f"\n{n} images in {dt:.2f}s  |  acc {res['accuracy']:.2f}%  |  "
      f"{tiles/n:.0f} tiles/img  |  {cycles/n:.0f} cycles/img  |  MCE {res['mce']:.3f}  |  "
      f"multiplier saving {100*res['mult_saving']:.2f}%")
if dt >= 30:
    print('NOTE: >30s. Use --device cuda --engine f32split --batch 128 '
          '(ResNet-18 is ~0.7 GMAC/img; CPU f64 needs ~1-3 min).')
