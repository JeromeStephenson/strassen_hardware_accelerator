import json, os
import numpy as np


def write_shards(shards, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    names = []
    for i, sh in enumerate(shards):
        nm = f'shard_{i:05d}.npz'
        np.savez(os.path.join(out_dir, nm), **sh)
        names.append(nm)                                  # BASENAME only
    json.dump({'shards': names, 'count': len(names)},
              open(os.path.join(out_dir, 'manifest.json'), 'w'), indent=1)
    return os.path.join(out_dir, 'manifest.json')


def iter_disk_shards(manifest_path):
    base = os.path.dirname(os.path.abspath(manifest_path))   # FIX: resolve relative
    man = json.load(open(manifest_path))
    for nm in man['shards']:
        p = nm if os.path.isabs(nm) else os.path.join(base, nm)
        yield dict(np.load(p, allow_pickle=False))


def iter_live_shards(ckpt, n_images, device='cpu', root='./data', layers=None):
    """No disk: generate real network tiles on demand (bounded memory)."""
    import torch
    from .resnet18 import build_cifar_resnet18, load_weights, cifar_loaders, calibrate, QResNet18
    m = load_weights(build_cifar_resnet18(), ckpt).to(device).eval()
    _, te = cifar_loaders(root)
    q = QResNet18(m, calibrate(m, te, device), device)
    it = iter(te); done = 0
    with torch.inference_mode():
        while done < n_images:
            xb, _ = next(it)
            for i in range(xb.shape[0]):
                if done >= n_images: break
                col = []
                q(xb[i:i + 1], engine='strassen', collect=col)
                for sh in col:
                    if layers is None or str(sh['name']) in layers:
                        yield sh
                done += 1
