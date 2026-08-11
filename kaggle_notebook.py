
# ================================================================
# CELL 1: Install & Imports
# ================================================================
pip install -q albumentations

import os, gc, random, warnings, time, glob
import numpy as np
import pandas as pd
from PIL import Image
from collections import defaultdict

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torch.cuda.amp import autocast, GradScaler

import albumentations as A
from albumentations.pytorch import ToTensorV2

warnings.filterwarnings('ignore')
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")

# ================================================================
# CELL 2: Configuration
# ================================================================
class CFG:
    seed        = 42
    img_size    = 384
    num_classes = 7          # 0=background + 6 part classes
    batch_size  = 8
    workers     = 2
    epochs      = 80
    lr          = 2e-3
    wd          = 1e-4
    val_ratio   = 0.1
    base        = '/kaggle/input/competitions/nppe-1-dl-gen-ai-course-semantic-segmentation/Dataset'
    classes     = ['background','hex_nut','washer','bolt',
                   'ball_bearing','spring','o_ring']

def seed_everything(s):
    random.seed(s); np.random.seed(s)
    torch.manual_seed(s); torch.cuda.manual_seed_all(s)
    torch.backends.cudnn.deterministic = False
    torch.backends.cudnn.benchmark     = True

seed_everything(CFG.seed)

# ================================================================
# CELL 3: RLE helpers (competition-provided — do NOT change)
# ================================================================
def rle_encode(mask):
    """mask: a 384x384 boolean array -> RLE string."""
    px = np.asarray(mask, np.uint8).T.flatten()
    px = np.concatenate([[0], px, [0]])
    runs = np.where(px[1:] != px[:-1])[0] + 1
    runs[1::2] -= runs[::2]
    return " ".join(str(int(x)) for x in runs)

def rle_decode(rle, size=384):
    """RLE string -> 384x384 uint8 array."""
    m = np.zeros(size * size, np.uint8)
    if not isinstance(rle, str) or not rle.strip():
        return m.reshape(size, size, order="F")
    a = np.asarray(rle.split(), np.int64)
    for s, l in zip(a[0::2], a[1::2]):
        m[s - 1 : s - 1 + l] = 1
    return m.reshape(size, size, order="F")

# sanity check
_m = np.zeros((384, 384), np.uint8); _m[50:150, 80:200] = 1
assert np.array_equal(rle_decode(rle_encode(_m)), _m), "RLE bug!"
print("RLE sanity check passed ✓")

# ================================================================
# CELL 4: Dataset
# ================================================================
class SegDataset(Dataset):
    def __init__(self, ids, base, tfm=None, test=False):
        self.ids  = ids
        self.base = base
        self.tfm  = tfm
        self.test = test

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, i):
        fid = self.ids[i]
        folder = 'test/images' if self.test else 'train/images'
        img = np.array(Image.open(os.path.join(self.base, folder, fid)).convert('RGB'))

        if self.test:
            if self.tfm:
                img = self.tfm(image=img)['image']
            return img, fid

        # IMPORTANT: load mask without .convert("RGB")
        mask = np.array(Image.open(os.path.join(self.base, 'train/masks', fid)))
        if self.tfm:
            t = self.tfm(image=img, mask=mask)
            img, mask = t['image'], t['mask']
        return img, mask.long()

# ================================================================
# CELL 5: Augmentations
# ================================================================
train_tfm = A.Compose([
    A.HorizontalFlip(p=0.5),
    A.VerticalFlip(p=0.5),
    A.RandomRotate90(p=0.5),
    A.ShiftScaleRotate(shift_limit=0.08, scale_limit=0.15,
                       rotate_limit=25, border_mode=0, p=0.5),
    A.OneOf([
        A.ElasticTransform(alpha=50, sigma=50*0.05, p=1),
        A.GridDistortion(p=1),
        A.OpticalDistortion(distort_limit=0.08, p=1),
    ], p=0.25),
    A.OneOf([
        A.GaussNoise(var_limit=(10,40), p=1),
        A.GaussianBlur(blur_limit=(3,5), p=1),
    ], p=0.2),
    A.OneOf([
        A.RandomBrightnessContrast(0.2, 0.2, p=1),
        A.HueSaturationValue(15, 25, 15, p=1),
        A.ColorJitter(0.15, 0.15, 0.15, 0.05, p=1),
    ], p=0.4),
    A.CoarseDropout(max_holes=6, max_height=30, max_width=30,
                    fill_value=0, mask_fill_value=0, p=0.25),
    A.Normalize(mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225]),
    ToTensorV2(),
])

val_tfm = A.Compose([
    A.Normalize(mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225]),
    ToTensorV2(),
])

# ================================================================
# CELL 6: Model — Attention U-Net + ASPP + SCSE + Deep Supervision
# ================================================================
class ResBlock(nn.Module):
    """Double-conv with residual skip."""
    def __init__(self, ci, co):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(ci, co, 3, 1, 1, bias=False), nn.BatchNorm2d(co), nn.ReLU(True),
            nn.Conv2d(co, co, 3, 1, 1, bias=False), nn.BatchNorm2d(co))
        self.skip = (nn.Sequential(nn.Conv2d(ci, co, 1, bias=False), nn.BatchNorm2d(co))
                     if ci != co else nn.Identity())
        self.act  = nn.ReLU(True)
    def forward(self, x):
        return self.act(self.conv(x) + self.skip(x))

class ASPP(nn.Module):
    """Atrous Spatial Pyramid Pooling for multi-scale context."""
    def __init__(self, c, out):
        super().__init__()
        self.b1 = nn.Sequential(nn.Conv2d(c, out, 1, bias=False),  nn.BatchNorm2d(out), nn.ReLU(True))
        self.b2 = nn.Sequential(nn.Conv2d(c, out, 3, 1, 6, 6,  bias=False), nn.BatchNorm2d(out), nn.ReLU(True))
        self.b3 = nn.Sequential(nn.Conv2d(c, out, 3, 1, 12, 12, bias=False), nn.BatchNorm2d(out), nn.ReLU(True))
        self.gp = nn.Sequential(nn.AdaptiveAvgPool2d(1),
                                nn.Conv2d(c, out, 1, bias=False), nn.BatchNorm2d(out), nn.ReLU(True))
        self.proj = nn.Sequential(nn.Conv2d(out*4, out, 1, bias=False), nn.BatchNorm2d(out),
                                  nn.ReLU(True), nn.Dropout2d(0.1))
    def forward(self, x):
        s = x.shape[2:]
        g = F.interpolate(self.gp(x), s, mode='bilinear', align_corners=False)
        return self.proj(torch.cat([self.b1(x), self.b2(x), self.b3(x), g], 1))

class AttGate(nn.Module):
    """Attention gate for skip connections."""
    def __init__(self, gc, xc, mc):
        super().__init__()
        self.wg  = nn.Sequential(nn.Conv2d(gc, mc, 1, bias=False), nn.BatchNorm2d(mc))
        self.wx  = nn.Sequential(nn.Conv2d(xc, mc, 1, bias=False), nn.BatchNorm2d(mc))
        self.psi = nn.Sequential(nn.Conv2d(mc, 1, 1, bias=False),  nn.BatchNorm2d(1), nn.Sigmoid())
        self.relu = nn.ReLU(True)
    def forward(self, g, x):
        g1 = self.wg(g)
        x1 = self.wx(x)
        if g1.shape[2:] != x1.shape[2:]:
            g1 = F.interpolate(g1, x1.shape[2:], mode='bilinear', align_corners=False)
        return x * self.psi(self.relu(g1 + x1))

class SCSE(nn.Module):
    """Spatial + Channel Squeeze-Excitation."""
    def __init__(self, c, r=4):
        super().__init__()
        self.cse = nn.Sequential(nn.AdaptiveAvgPool2d(1),
                                 nn.Conv2d(c, c//r, 1), nn.ReLU(True),
                                 nn.Conv2d(c//r, c, 1), nn.Sigmoid())
        self.sse = nn.Sequential(nn.Conv2d(c, 1, 1), nn.Sigmoid())
    def forward(self, x):
        return x * self.cse(x) + x * self.sse(x)

class AttUNet(nn.Module):
    def __init__(self, nc=7, F=[64,128,256,512]):
        super().__init__()
        # Encoder
        self.e1 = ResBlock(3,    F[0])
        self.e2 = ResBlock(F[0], F[1])
        self.e3 = ResBlock(F[1], F[2])
        self.e4 = ResBlock(F[2], F[3])
        self.pool = nn.MaxPool2d(2)
        self.drop = nn.Dropout2d(0.1)
        # Bottleneck
        self.bn = nn.Sequential(ResBlock(F[3], F[3]*2), ASPP(F[3]*2, F[3]*2))
        # Decoder
        self.u4 = nn.ConvTranspose2d(F[3]*2, F[3], 2, 2)
        self.a4 = AttGate(F[3], F[3], F[3]//2)
        self.d4 = ResBlock(F[3]*2, F[3]); self.s4 = SCSE(F[3])

        self.u3 = nn.ConvTranspose2d(F[3], F[2], 2, 2)
        self.a3 = AttGate(F[2], F[2], F[2]//2)
        self.d3 = ResBlock(F[2]*2, F[2]); self.s3 = SCSE(F[2])

        self.u2 = nn.ConvTranspose2d(F[2], F[1], 2, 2)
        self.a2 = AttGate(F[1], F[1], F[1]//2)
        self.d2 = ResBlock(F[1]*2, F[1]); self.s2 = SCSE(F[1])

        self.u1 = nn.ConvTranspose2d(F[1], F[0], 2, 2)
        self.a1 = AttGate(F[0], F[0], F[0]//2)
        self.d1 = ResBlock(F[0]*2, F[0]); self.s1 = SCSE(F[0])

        # Deep supervision
        self.ds4 = nn.Conv2d(F[3], nc, 1)
        self.ds3 = nn.Conv2d(F[2], nc, 1)
        self.ds2 = nn.Conv2d(F[1], nc, 1)
        # Final
        self.head = nn.Conv2d(F[0], nc, 1)
        self._init()

    def _init(self):
        for m in self.modules():
            if isinstance(m, (nn.Conv2d, nn.ConvTranspose2d)):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight); nn.init.zeros_(m.bias)

    def forward(self, x):
        e1 = self.e1(x)
        e2 = self.e2(self.pool(e1))
        e3 = self.e3(self.drop(self.pool(e2)))
        e4 = self.e4(self.drop(self.pool(e3)))
        b  = self.bn(self.drop(self.pool(e4)))

        d4 = self.u4(b);  d4 = self.s4(self.d4(torch.cat([d4, self.a4(d4, e4)], 1)))
        d3 = self.u3(d4); d3 = self.s3(self.d3(torch.cat([d3, self.a3(d3, e3)], 1)))
        d2 = self.u2(d3); d2 = self.s2(self.d2(torch.cat([d2, self.a2(d2, e2)], 1)))
        d1 = self.u1(d2); d1 = self.s1(self.d1(torch.cat([d1, self.a1(d1, e1)], 1)))

        out = self.head(d1)
        if self.training:
            sz = x.shape[2:]
            return (out,
                    F.interpolate(self.ds4(d4), sz, mode='bilinear', align_corners=False),
                    F.interpolate(self.ds3(d3), sz, mode='bilinear', align_corners=False),
                    F.interpolate(self.ds2(d2), sz, mode='bilinear', align_corners=False))
        return out

# ================================================================
# CELL 7: Loss — Dice + Focal (combined)
# ================================================================
class DiceLoss(nn.Module):
    def __init__(self, smooth=1.0):
        super().__init__(); self.smooth = smooth
    def forward(self, pred, tgt):
        p = F.softmax(pred, 1)
        t = F.one_hot(tgt, p.shape[1]).permute(0,3,1,2).float()
        inter = (p * t).sum((2,3))
        union = p.sum((2,3)) + t.sum((2,3))
        d = (2*inter + self.smooth) / (union + self.smooth)
        return 1 - d[:, 1:].mean()          # skip background

class FocalLoss(nn.Module):
    def __init__(self, gamma=2.0):
        super().__init__(); self.gamma = gamma
    def forward(self, pred, tgt):
        ce = F.cross_entropy(pred, tgt, reduction='none')
        return ((1 - torch.exp(-ce)) ** self.gamma * ce).mean()

class ComboLoss(nn.Module):
    def __init__(self):
        super().__init__()
        self.dice  = DiceLoss()
        self.focal = FocalLoss(gamma=2.0)
    def forward(self, pred, tgt):
        return self.dice(pred, tgt) + self.focal(pred, tgt)

# ================================================================
# CELL 8: Metrics
# ================================================================
@torch.no_grad()
def mean_dice(pred, tgt, nc=7):
    pred = pred.argmax(1)
    scores = []
    for c in range(1, nc):
        p = (pred == c).float()
        t = (tgt  == c).float()
        inter = (p * t).sum()
        union = p.sum() + t.sum()
        scores.append(1.0 if union == 0 else (2*inter/union).item())
    return np.mean(scores)

# ================================================================
# CELL 9: Train / Validate functions
# ================================================================
def train_epoch(model, loader, opt, crit, scaler, sched):
    model.train()
    tloss = tdice = n = 0
    for imgs, masks in loader:
        imgs, masks = imgs.to(device), masks.to(device)
        opt.zero_grad(set_to_none=True)
        with autocast():
            out = model(imgs)
            if isinstance(out, tuple):
                main, s4, s3, s2 = out
                loss = crit(main, masks) + 0.3*crit(s4,masks) + 0.2*crit(s3,masks) + 0.1*crit(s2,masks)
            else:
                main = out; loss = crit(main, masks)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt); scaler.update()
        bs = imgs.size(0)
        tloss += loss.item()*bs; tdice += mean_dice(main.detach(), masks)*bs; n += bs
    sched.step()
    return tloss/n, tdice/n

@torch.no_grad()
def val_epoch(model, loader, crit):
    model.eval()
    tloss = tdice = n = 0
    for imgs, masks in loader:
        imgs, masks = imgs.to(device), masks.to(device)
        with autocast():
            out = model(imgs)
        loss = crit(out, masks)
        bs = imgs.size(0)
        tloss += loss.item()*bs; tdice += mean_dice(out, masks)*bs; n += bs
    return tloss/n, tdice/n

# ================================================================
# CELL 10: Prepare Data Splits & Loaders
# ================================================================
train_imgs = sorted(os.listdir(os.path.join(CFG.base, 'train/images')))
test_imgs  = sorted(os.listdir(os.path.join(CFG.base, 'test/images')))

nval = int(len(train_imgs) * CFG.val_ratio)
random.shuffle(train_imgs)
val_ids   = train_imgs[:nval]
train_ids = train_imgs[nval:]
print(f"Train: {len(train_ids)} | Val: {len(val_ids)} | Test: {len(test_imgs)}")

train_loader = DataLoader(SegDataset(train_ids, CFG.base, train_tfm),
                          batch_size=CFG.batch_size, shuffle=True,
                          num_workers=CFG.workers, pin_memory=True, drop_last=True)
val_loader   = DataLoader(SegDataset(val_ids, CFG.base, val_tfm),
                          batch_size=CFG.batch_size, shuffle=False,
                          num_workers=CFG.workers, pin_memory=True)

# ================================================================
# CELL 11: Build Model + Optimizer + Scheduler
# ================================================================
model = AttUNet(nc=CFG.num_classes, F=[64,128,256,512]).to(device)
crit  = ComboLoss()
opt   = torch.optim.AdamW(model.parameters(), lr=CFG.lr, weight_decay=CFG.wd)
sched = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(opt, T_0=20, T_mult=2, eta_min=1e-6)
scaler = GradScaler()

params = sum(p.numel() for p in model.parameters())
print(f"Model parameters: {params:,}")

# ================================================================
# CELL 12: Training Loop
# ================================================================
best_dice = 0
patience_limit = 15
patience_cnt   = 0

for ep in range(1, CFG.epochs + 1):
    t0 = time.time()
    tl, td = train_epoch(model, train_loader, opt, crit, scaler, sched)
    vl, vd = val_epoch(model, val_loader, crit)
    dt = time.time() - t0
    lr = opt.param_groups[0]['lr']

    tag = ''
    if vd > best_dice:
        best_dice = vd
        torch.save(model.state_dict(), 'best.pth')
        tag = f' ★ NEW BEST'
        patience_cnt = 0
    else:
        patience_cnt += 1

    print(f"[{ep:02d}/{CFG.epochs}] tL={tl:.4f} tD={td:.4f} | "
          f"vL={vl:.4f} vD={vd:.4f} | lr={lr:.6f} | {dt:.0f}s{tag}")

    if patience_cnt >= patience_limit:
        print("Early stopping triggered."); break

print(f"\n✓ Best validation Dice: {best_dice:.5f}")

# ================================================================
# CELL 13: SWA fine-tuning (squeeze extra performance)
# ================================================================
print("\n=== SWA fine-tuning ===")
model.load_state_dict(torch.load('best.pth'))
swa_model = torch.optim.swa_utils.AveragedModel(model)
swa_sched = torch.optim.swa_utils.SWALR(opt, swa_lr=5e-4)

for ep in range(1, 11):
    tl, td = train_epoch(model, train_loader, opt, crit, scaler, swa_sched)
    swa_model.update_parameters(model)
    print(f"  SWA {ep}/10  tL={tl:.4f} tD={td:.4f}")

torch.optim.swa_utils.update_bn(train_loader, swa_model, device=device)
_, swa_dice = val_epoch(swa_model, val_loader, crit)
print(f"  SWA val Dice: {swa_dice:.5f}")

if swa_dice > best_dice:
    torch.save(swa_model.module.state_dict(), 'best.pth')
    best_dice = swa_dice
    print("  SWA model saved (better) ✓")
else:
    print("  Keeping original best model ✓")

# ================================================================
# CELL 14: Inference with 7-fold TTA
# ================================================================
print(f"\n=== Inference (TTA x7) on {len(test_imgs)} test images ===")
model.load_state_dict(torch.load('best.pth'))
model.eval()

test_loader = DataLoader(SegDataset(test_imgs, CFG.base, val_tfm, test=True),
                         batch_size=4, shuffle=False,
                         num_workers=CFG.workers, pin_memory=True)

# TTA: 4 flips + 3 rotations = 7 views
tta_fwd = [
    lambda x: x,
    lambda x: torch.flip(x, [3]),
    lambda x: torch.flip(x, [2]),
    lambda x: torch.flip(x, [2,3]),
    lambda x: torch.rot90(x, 1, [2,3]),
    lambda x: torch.rot90(x, 2, [2,3]),
    lambda x: torch.rot90(x, 3, [2,3]),
]
tta_inv = [
    lambda x: x,
    lambda x: torch.flip(x, [3]),
    lambda x: torch.flip(x, [2]),
    lambda x: torch.flip(x, [2,3]),
    lambda x: torch.rot90(x, 3, [2,3]),
    lambda x: torch.rot90(x, 2, [2,3]),
    lambda x: torch.rot90(x, 1, [2,3]),
]

CLASS_MAP = {1:'hex_nut', 2:'washer', 3:'bolt',
             4:'ball_bearing', 5:'spring', 6:'o_ring'}

encoded = {}
with torch.no_grad():
    for imgs, ids in test_loader:
        imgs = imgs.to(device)
        B = imgs.size(0)
        avg = torch.zeros(B, CFG.num_classes, CFG.img_size, CFG.img_size, device=device)
        for fwd, inv in zip(tta_fwd, tta_inv):
            with autocast():
                p = model(fwd(imgs))
            avg += inv(F.softmax(p, 1))
        preds = (avg / len(tta_fwd)).argmax(1).cpu().numpy()

        for i in range(B):
            for cid, cname in CLASS_MAP.items():
                encoded[f"{ids[i]}_{cname}"] = rle_encode((preds[i] == cid).astype(np.uint8))

print(f"Encoded {len(encoded)} masks ✓")

# ================================================================
# CELL 15: Build submission.csv
# ================================================================
sub = pd.read_csv(os.path.join(CFG.base, 'sample_submission.csv'))

for idx in range(len(sub)):
    key = sub.loc[idx, 'ImageId_ClassId']
    sub.loc[idx, 'EncodedPixels'] = encoded.get(key, '1 1')

sub.to_csv('submission.csv', index=False)
print(f"submission.csv saved  —  shape {sub.shape}")
print(sub.head(12))

# quick stats
non_trivial = (sub['EncodedPixels'] != '1 1').sum()
print(f"\nNon-trivial predictions: {non_trivial}/{len(sub)}")
print(f"Best validation Dice:   {best_dice:.5f}")
print("Done! Submit this notebook to the competition. 🚀")
