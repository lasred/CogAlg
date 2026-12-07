"""Is CogAlg onto something? Zero-training shape sorting.

Its core claim: comparison alone (no training) produces meaningful descriptions of what it sees.
Test: 3 shape kinds (circle, ellipse, triangle - the ones it currently detects), each drawn 10 times
with random position, size, rotation and brightness. Describe every picture, then check whether each
picture's nearest neighbour (by description) is the same kind of shape. Chance = 33%.

Descriptions compared, all with zero training:
  CogAlg        - its frame description (dTT match/difference params + kern)
  raw pixels    - the image itself (should fail: it is not position-invariant)
  HOG           - histogram of edge directions (classic, 2005)
  Hu moments    - 7 shape moments designed to ignore position, size and rotation (classic, 1962)
  segment + Hu  - old-school pipeline: split the picture into regions (Felzenszwalb, 2004), pick the
                  main piece (largest region not touching the border), Hu moments of its outline.
                  Built only from old parts: if CogAlg can't beat this, its edge comes from grouping, not its new ideas.
Promising result: CogAlg clearly above raw pixels and near HOG / Hu.

Run:  python benchmark/onto_something.py   (optional env: PER_KIND=20 SEED=1 COND=clean|noise|gradient|clutter)
"""
import os, sys, json, subprocess
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
S, KINDS = 64, ['circle', 'ellipse', 'triangle']
PER_KIND, SEED = int(os.environ.get('PER_KIND', 10)), int(os.environ.get('SEED', 0))
COND = os.environ.get('COND', 'clean')  # clean | noise | gradient | clutter

def draw(kind, rng):
    from skimage.draw import disk, ellipse, polygon
    bg, fg = rng.uniform(30, 80), rng.uniform(150, 240)
    cy, cx = 32 + rng.integers(-6, 7), 32 + rng.integers(-6, 7)
    s, a = rng.uniform(.75, 1.15), rng.uniform(0, np.pi)
    img = np.full((S, S), bg)
    if kind == 'circle':  img[disk((cy, cx), 12 * s, shape=img.shape)] = fg
    if kind == 'ellipse': img[ellipse(cy, cx, 7 * s, 15 * s, shape=img.shape, rotation=a)] = fg
    if kind == 'triangle':
        t = a + np.array([0, 2, 4]) * np.pi / 3
        img[polygon(cy + 17 * s * np.sin(t), cx + 17 * s * np.cos(t), shape=img.shape)] = fg
    if COND == 'noise':    img += rng.normal(0, 15, img.shape)                         # grainy picture
    if COND == 'gradient': img += np.linspace(-40, 40, S)[None, :] * np.cos(a) + np.linspace(-40, 40, S)[:, None] * np.sin(a)  # uneven light
    if COND == 'clutter':                                                               # 3 small distractor blobs
        for _ in range(3):
            y, x = rng.integers(4, S-4, 2)
            if np.hypot(y-cy, x-cx) > 20: img[disk((y, x), 3, shape=img.shape)] = rng.uniform(150, 240)
    return np.clip(img, 0, 255)

def dataset(seed=SEED):
    rng = np.random.default_rng(seed)
    return [(k, draw(k, rng)) for k in KINDS for _ in range(PER_KIND)]

# ---------- descriptions ----------

def cogalg_desc(img):  # one fresh process per picture: CogAlg keeps global state
    path = os.path.join(HERE, f'.tmp_img_{os.getpid()}.npy'); np.save(path, img)
    try:
        out = subprocess.run([sys.executable, '-W', 'ignore', __file__, 'worker', path],
                             capture_output=True, text=True, timeout=120)
        return json.loads(out.stdout.strip().splitlines()[-1]) if out.returncode == 0 and out.stdout.strip() else None
    except subprocess.TimeoutExpired: return None
    finally: os.path.exists(path) and os.unlink(path)

def worker(path):
    sys.path.insert(0, HERE); import cogalg_env as E
    F = E.run(np.load(path))
    print(json.dumps(list(np.r_[F.dTT.ravel(), F.kern].astype(float)) if F else None))

def raw_desc(img): return img.ravel() / 255

def hog_desc(img):
    from skimage.feature import hog
    return hog(img / 255, orientations=9, pixels_per_cell=(8, 8), cells_per_block=(2, 2))

def hu_desc(img):
    from skimage.measure import moments_central, moments_normalized, moments_hu
    x = (img - img.min()) / (np.ptp(img) or 1)  # brightness-normalised
    hu = moments_hu(moments_normalized(moments_central(x)))
    return -np.sign(hu) * np.log10(np.abs(hu) + 1e-12)

def seg_hu_desc(img):
    from skimage.segmentation import felzenszwalb
    from skimage.measure import moments_central, moments_normalized, moments_hu
    L = felzenszwalb(img / 255, scale=200, sigma=0.8, min_size=20)
    border = set(np.r_[L[0], L[-1], L[:, 0], L[:, -1]])
    inner = [l for l in np.unique(L) if l not in border] or list(np.unique(L))
    mask = (L == max(inner, key=lambda l: (L == l).sum())).astype(float)
    hu = moments_hu(moments_normalized(moments_central(mask)))
    return -np.sign(hu) * np.log10(np.abs(hu) + 1e-12)

# ---------- scoring: leave-one-out nearest neighbour ----------

def nn_accuracy(labels, descs):
    ok = [i for i, d in enumerate(descs) if d is not None and np.all(np.isfinite(d))]
    if not ok: return 0., 0
    X = np.array([descs[i] for i in ok], float)
    X = (X - X.mean(0)) / (X.std(0) + 1e-9)  # put every number on the same scale
    D = np.linalg.norm(X[:, None] - X[None], axis=2); np.fill_diagonal(D, np.inf)
    hits = sum(labels[ok[i]] == labels[ok[j]] for i, j in enumerate(D.argmin(1)))
    return hits / len(labels), len(ok)  # missing descriptions count as wrong

if __name__ == '__main__':
    if sys.argv[1:2] == ['worker']: worker(sys.argv[2]); sys.exit()
    data = dataset(); labels = [k for k, _ in data]
    print(f"[{COND}] {len(data)} pictures: {PER_KIND} each of {', '.join(KINDS)}; chance = {1/len(KINDS):.0%}\n")
    for name, f in [('CogAlg', cogalg_desc), ('raw pixels', raw_desc), ('HOG', hog_desc), ('Hu moments', hu_desc), ('segment + Hu', seg_hu_desc)]:
        descs = [f(img) for _, img in data]; acc, n = nn_accuracy(labels, descs)
        miss = {k: sum(d is None for (kk, _), d in zip(data, descs) if kk == k) for k in KINDS}
        print(f"  {name:12} nearest-neighbour accuracy {acc:4.0%}   (described {n}/{len(data)} pictures; "
              f"missed {miss})", flush=True)
