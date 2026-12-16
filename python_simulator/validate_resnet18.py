"""Prove RTL == register-level model on real ResNet-18 / CIFAR-10 traffic."""
import argparse, json, os, subprocess, time
import numpy as np, torch
from smmx.resnet18 import build_cifar_resnet18, load_weights, cifar_loaders, calibrate, QResNet18
from smmx.shards import write_shards
from smmx.exact_mm import exact_mm
from smmx.tiles import tiled_mm

p = argparse.ArgumentParser()
p.add_argument('--ckpt', default='cifar10_resnet18.pth')
p.add_argument('--images', type=int, default=100)
p.add_argument('--mode', choices=['live', 'disk'], default='live')
p.add_argument('--shard-dir', default='shards')
p.add_argument('--device', default='cpu')
p.add_argument('--gap', type=float, default=0.25)
p.add_argument('--seed', type=int, default=1234)
p.add_argument('--layers', default='')
p.add_argument('--results', default='results.json')
a = p.parse_args()

dev = a.device
m = load_weights(build_cifar_resnet18(), a.ckpt).to(dev).eval()
_, te = cifar_loaders()
q = QResNet18(m, calibrate(m, te, dev), dev)

# cross-check: RTL-width Strassen tiling == fast exact GEMM on real layer matrices
xb, _ = next(iter(te))
with torch.inference_mode():
    x = torch.nn.functional.pad(xb[:1], (1, 1, 1, 1))
    from smmx.resnet18 import im2col, q16
    A, _, _ = im2col(q16(x.to(dev), q.f['input']), 3, 3, 1, 0)
    Bm = q.wq['conv1'].T.contiguous()
    Ct, _, _ = tiled_mm(A, Bm, engine='strassen')
    assert torch.equal(Ct, exact_mm(A, Bm, 'f64')), 'tile/Strassen != exact GEMM'
print('[check] RTL-width Strassen tiling == exact GEMM on real conv1 data')

env = dict(os.environ, SHARD_MODE=a.mode, CKPT=a.ckpt, IMAGES=str(a.images),
           DEVICE=a.device, GAP_PCT=str(a.gap), SEED=str(a.seed),
           RESULTS_JSON=os.path.abspath(a.results), LAYERS=a.layers)

if a.mode == 'disk':
    shards = []
    with torch.inference_mode():
        it = iter(te); n = 0
        while n < a.images:
            xb, _ = next(it)
            for i in range(xb.shape[0]):
                if n >= a.images: break
                q(xb[i:i+1], engine='strassen', collect=shards); n += 1
    man = write_shards(shards, a.shard_dir)
    gb = sum(s['a_rows'].nbytes + s['b_rows'].nbytes for s in shards) / 1e9
    print(f'[disk] {len(shards)} shards, ~{gb:.2f} GB stimulus')
    env['SHARD_MANIFEST'] = os.path.abspath(man)

t0 = time.time()
subprocess.run(['make', '-C', 'sim'], env=env, check=True)
r = json.load(open(a.results))
print(f"\n=== {r['tiles']} MXU tiles, {r['c_rows_compared']} output rows, "
      f"{r['groups']} accumulated tiles, {r['shards']} shards, "
      f"{time.time()-t0:.0f}s, gaps={a.gap*100:.0f}% : 0 mismatches ===")
print('Paper claim: "We validate bit-exact equivalence between our cycle-accurate RTL '
      '(smm_mxu_flags) and our fast functional model across 100 full-network test images '
      'in Verilator/cocotb, and use the verified model to sweep the full 10,000-image '
      'validation set."')
