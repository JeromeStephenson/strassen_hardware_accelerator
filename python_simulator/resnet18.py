"""CIFAR-10 ResNet-18 -> integer MXU execution with power-of-two fixed point."""
import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
from torchvision.models import resnet18, ResNet18_Weights
from .exact_mm import exact_mm, pick_engine
from .tiles import tiled_mm, tile_stats


# ---------------- model ----------------
def build_cifar_resnet18(num_classes=10):
    m = resnet18(weights=None)
    m.conv1 = nn.Conv2d(3, 64, 3, stride=1, padding=1, bias=False)
    nn.init.kaiming_normal_(m.conv1.weight, mode='fan_out', nonlinearity='relu')
    m.maxpool = nn.Identity()
    m.fc = nn.Linear(512, num_classes)          # FIX: 512 features (4x4 -> avgpool1)
    return m


def load_weights(m, ckpt):
    if ckpt is None:
        raise SystemExit("provide --ckpt PATH|URL|imagenet, or --finetune E")
    if ckpt == 'imagenet':
        sd = ResNet18_Weights.IMAGENET1K_V1.get_state_dict(progress=True)
        sd = {k: v for k, v in sd.items() if not k.startswith(('conv1.', 'fc.'))}
        m.load_state_dict(sd, strict=False)
        print('[weights] ImageNet backbone; conv1/fc random -> use --finetune for real accuracy')
        return m
    sd = (torch.hub.load_state_dict_from_url(ckpt, map_location='cpu')
          if ckpt.startswith('http') else torch.load(ckpt, map_location='cpu'))
    for k in ('state_dict', 'model', 'net'):
        if isinstance(sd, dict) and k in sd:
            sd = sd[k]; break
    sd = {k.replace('module.', ''): v for k, v in sd.items()}
    miss, unexp = m.load_state_dict(sd, strict=False)
    print(f'[weights] loaded {ckpt} (missing={len(miss)}, unexpected={len(unexp)})')
    return m


def cifar_loaders(root='./data', bs=256, workers=4):
    tf_train = torchvision.transforms.Compose([
        torchvision.transforms.RandomCrop(32, padding=4),
        torchvision.transforms.RandomHorizontalFlip(),
        torchvision.transforms.ToTensor(),
        torchvision.transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616))])
    tf_test = torchvision.transforms.Compose([
        torchvision.transforms.ToTensor(),
        torchvision.transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616))])
    tr = torchvision.datasets.CIFAR10(root, train=True, download=True, transform=tf_train)
    te = torchvision.datasets.CIFAR10(root, train=False, download=True, transform=tf_test)
    return (torch.utils.data.DataLoader(tr, bs, shuffle=True, num_workers=workers, drop_last=True),
            torch.utils.data.DataLoader(te, bs, shuffle=False, num_workers=workers))


def finetune(m, epochs, device, root='./data'):
    tr, te = cifar_loaders(root)
    m = m.to(device).train()
    opt = torch.optim.SGD(m.parameters(), lr=0.05, momentum=0.9, weight_decay=5e-4, nesterov=True)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs * len(tr))
    lossf = nn.CrossEntropyLoss()
    for ep in range(epochs):
        for x, y in tr:
            x, y = x.to(device), y.to(device)
            opt.zero_grad(); lossf(m(x), y).backward(); opt.step(); sched.step()
        m.eval(); ok = n = 0
        with torch.no_grad():
            for x, y in te:
                p = m(x.to(device)).argmax(1).cpu(); ok += (p == y).sum().item(); n += len(y)
        print(f'[finetune] epoch {ep+1}/{epochs} cifar10 test acc {100*ok/n:.2f}%'); m.train()
    torch.save(m.state_dict(), 'cifar10_resnet18.pth')
    return m.eval()


# ---------------- quantization ----------------
def fuse(conv, bn):
    w = conv.weight
    b = conv.bias if conv.bias is not None else torch.zeros(w.shape[0])
    s = bn.weight / torch.sqrt(bn.running_var + bn.eps)
    return (w * s.reshape(-1, 1, 1, 1)).detach(), (bn.bias + (b - bn.running_mean) * s).detach()


def expo(mx):
    return 0 if mx <= 0 else int(max(-40, min(40, math.floor(math.log2(32767.0 / mx)))))


def calibrate(m, loader, device, nb=8):
    st = {}
    hs = []

    def mk(name):
        def fn(mod, i, o):
            d = st.setdefault(name, {'in': 0.0, 'out': 0.0})
            d['in'] = max(d['in'], float(i[0].abs().max()))
            d['out'] = max(d['out'], float(o.abs().max()))
        return fn

    for name, mod in m.named_modules():
        if isinstance(mod, (nn.Conv2d, nn.Linear, torchvision.models.resnet.BasicBlock)):
            hs.append(mod.register_forward_hook(mk(name)))
    m.eval()
    with torch.no_grad():
        for i, (x, _) in enumerate(loader):
            m(x.to(device))
            if i + 1 >= nb: break
    for h in hs: h.remove()
    return st


def q16(x, f):
    return torch.clamp(torch.round(x * (2.0 ** f)), -32768, 32767).to(torch.int16)


def shift_round(x, s):
    if s > 0:  return (x + (1 << (s - 1))) >> s
    if s < 0:  return x << (-s)
    return x


def clamp16(x):
    return torch.clamp(x, -32768, 32767).to(torch.int16)


def im2col(x, kh, kw, stride, pad):
    xp = F.pad(x, (pad, pad, pad, pad)) if pad else x
    B, C, H, W = xp.shape
    OH, OW = (H - kh) // stride + 1, (W - kw) // stride + 1
    s0, s1, s2, s3 = xp.stride()
    v = xp.as_strided((B, C, OH, OW, kh, kw), (s0, s1, s2 * stride, s3 * stride, s2, s3))
    return v.permute(0, 2, 3, 1, 4, 5).reshape(B * OH * OW, C * kh * kw).contiguous(), OH, OW


class QResNet18:
    def __init__(self, m, stats, device='cpu'):
        self.dev, self.m = device, m.eval()
        mods = dict(m.named_modules())
        pairs = [('conv1', m.conv1, m.bn1)]
        self.blocks = []
        for si, layer in enumerate([m.layer1, m.layer2, m.layer3, m.layer4], start=1):
            for bi, blk in enumerate(layer):
                p = f'layer{si}.{bi}'
                pairs += [(p + '.conv1', blk.conv1, blk.bn1), (p + '.conv2', blk.conv2, blk.bn2)]
                if blk.downsample is not None:
                    pairs.append((p + '.downsample.0', blk.downsample[0], blk.downsample[1]))
                self.blocks.append((p, blk, si))
        self.wq, self.gexp, self.f, self._bias = {}, {}, {}, {}
        for name, conv, bn in pairs:
            wf, bf = fuse(conv, bn)
            self.gexp[name] = expo(float(wf.abs().max()))
            self.wq[name] = clamp16(wf * (2.0 ** self.gexp[name])).reshape(wf.shape[0], -1).to(device)
            self._bias[name] = bf.to(device)
            self.f[name] = expo(stats[name]['out'])
        self.f['input'] = expo(stats['conv1']['in'])
        for p, blk, si in self.blocks:
            self.f[p] = expo(stats[p]['out'])
        wf = m.fc.weight.detach(); bf = m.fc.bias.detach()
        self.gexp['fc'] = expo(float(wf.abs().max()))
        self.wq['fc'] = clamp16(wf * (2.0 ** self.gexp['fc'])).to(device)
        self._bias['fc'] = bf.to(device)
        self.f['fc'] = expo(stats['fc']['out'])

    def bias(self, name, f_in):
        key = (name, f_in)
        if key not in self.__dict__.setdefault('_bc', {}):
            self._bc[key] = torch.round(self._bias[name] *
                                        (2.0 ** (f_in + self.gexp[name]))).to(torch.int64)
        return self._bc[key]

    def _mm(self, name, A, Bm, f_in, engine, collect, stats_out, tag):
        if collect is not None:
            acc, shard, st = tiled_mm(A, Bm, engine='strassen', want_shard=True, name=tag)
            collect.append(shard)
        else:
            acc = exact_mm(A, Bm, engine); st = tile_stats(A.shape[0], A.shape[1], Bm.shape[1])
        if stats_out is not None: stats_out.append(st)
        return acc + self.bias(name, f_in)

    def conv(self, name, x, f_in, stride, pad, engine, collect, stats_out):
        w = self.wq[name]; O, K = w.shape
        kh = kw = int(round((K / x.shape[1]) ** 0.5))
        A, OH, OW = im2col(x, kh, kw, stride, pad)
        acc = self._mm(name, A, w.T.contiguous(), f_in, engine, collect, stats_out, name)
        y = clamp16(shift_round(acc, f_in + self.gexp[name] - self.f[name]))
        return y.reshape(x.shape[0], OH, OW, O).permute(0, 3, 1, 2).contiguous(), self.f[name]

    def __call__(self, x_float, engine='auto', collect=None, stats_out=None):
        engine = pick_engine(self.dev) if engine == 'auto' else engine
        x = q16(x_float.to(self.dev), self.f['input']); f = self.f['input']
        x, f = self.conv('conv1', x, f, 1, 1, engine, collect, stats_out)
        x = torch.clamp(x, min=0)
        for p, blk, si in self.blocks:
            idn, f_id = x, f
            s = blk.conv1.stride[0]
            o, f1 = self.conv(p + '.conv1', x, f, s, 1, engine, collect, stats_out)
            o = torch.clamp(o, min=0)
            o, f2 = self.conv(p + '.conv2', o, f1, 1, 1, engine, collect, stats_out)
            if blk.downsample is not None:
                idn, f_id = self.conv(p + '.downsample.0', x, f, s, 0, engine, collect, stats_out)
            fa = self.f[p]
            x = clamp16(shift_round(o.to(torch.int64), f2 - fa) +
                        shift_round(idn.to(torch.int64), f_id - fa))
            x = torch.clamp(x, min=0); f = fa
        n = x.shape[-1] * x.shape[-2]
        x = clamp16((x.to(torch.int64).flatten(2).sum(-1) + n // 2) // n)   # exact integer avgpool
        acc = self._mm('fc', x.flatten(1).to(torch.int64), self.wq['fc'].T.contiguous(),
                       f, engine, collect, stats_out, 'fc')
        return acc + self.bias('fc', f)                                     # int64 logits
