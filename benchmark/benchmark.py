"""Simple benchmark: does CogAlg find and group object boundaries in images with known answers?

Test images: 64x64 synthetic shapes (CogAlg's tile size), so the right answer is exact.
Methods:   CogAlg vs two classic unsupervised baselines (Canny edges, Felzenszwalb segmentation).
Scores:
  boundary F1 - are the output points on true object boundaries, and do they cover them? (0..1)
  purity      - does each output group stay on one object's boundary? (0..1)
  groups      - number of output groups vs number of objects

Run:  python benchmark/benchmark.py
"""
import os, sys, json, time, subprocess, tempfile
import numpy as np
from scipy import ndimage
from skimage.feature import canny
from skimage.segmentation import felzenszwalb, find_boundaries
from skimage.measure import label as cc_label

HERE = os.path.dirname(os.path.abspath(__file__))
S, TOL = 64, 2  # image size, boundary match tolerance in pixels

# ---------- test images: (name, image, label map: 0 = background, 1..n = objects) ----------

def disk(cy, cx, r): yy, xx = np.mgrid[:S, :S]; return (yy-cy)**2 + (xx-cx)**2 < r*r
def rect(y0, x0, y1, x1): m = np.zeros((S, S), bool); m[y0:y1, x0:x1] = 1; return m

def make(name, shapes, bg=50., noise=0., gradient=False, seed=0):
    img = np.full((S, S), bg); lab = np.zeros((S, S), int)
    if gradient: img += np.linspace(0, 60, S)[None, :]
    for i, (mask, v) in enumerate(shapes, 1): img[mask] = v; lab[mask] = i
    img += np.random.default_rng(seed).normal(0, noise, img.shape)
    return name, np.clip(img, 0, 255), lab

TESTS = [
    make('circle',         [(disk(32, 32, 15), 200)]),
    make('square',         [(rect(16, 16, 48, 48), 200)]),
    make('two shapes',     [(disk(20, 20, 10), 200), (rect(34, 30, 54, 56), 130)]),
    make('three shapes',   [(disk(16, 46, 9), 220), (rect(8, 6, 26, 24), 140), (disk(46, 30, 12), 100)]),
    make('on gradient',    [(disk(32, 32, 15), 200)], gradient=True),
    make('noisy shapes',   [(disk(20, 20, 10), 200), (rect(34, 30, 54, 56), 130)], noise=15, seed=1),
]

# ---------- methods: each returns a list of groups, each group a list of (y, x) points ----------

def run_cogalg(img):
    with tempfile.NamedTemporaryFile(suffix='.npy', delete=False) as f: np.save(f, img)
    try:
        out = subprocess.run([sys.executable, '-W', 'ignore', os.path.join(HERE, 'run_cogalg.py'), f.name],
                             capture_output=True, text=True, timeout=120)
        if out.returncode: raise RuntimeError(out.stderr.strip().splitlines()[-1])
        return json.loads(out.stdout)
    finally: os.unlink(f.name)

def run_canny(img):  # edge pixels, grouped by connected edge chains
    cc = cc_label(canny(img / 255, sigma=1.5), connectivity=2)
    return [np.argwhere(cc == i).tolist() for i in range(1, cc.max() + 1)]

def run_felzenszwalb(img):  # region segmentation; each region's outline is a group
    seg = felzenszwalb(img / 255, scale=200, sigma=0.8, min_size=20)
    b = find_boundaries(seg, mode='inner')
    return [np.argwhere(b & (seg == i)).tolist() for i in np.unique(seg)]

METHODS = {'CogAlg': run_cogalg, 'Canny': run_canny, 'Felzenszwalb': run_felzenszwalb}

# ---------- scoring ----------

def score(groups, lab):
    gt_b = find_boundaries(lab, mode='thick')                       # true boundary pixels
    owner = ndimage.maximum_filter(lab, size=3) * gt_b              # which object each boundary pixel outlines
    dist, (iy, ix) = ndimage.distance_transform_edt(~gt_b, return_indices=True)
    groups = [g for g in groups if g]
    pts = np.array([p for g in groups for p in g]).round().astype(int).reshape(-1, 2).clip(0, S-1)
    if not len(pts): return dict(f1=0., purity=0., groups=0)
    hit = dist[pts[:, 0], pts[:, 1]] <= TOL
    precision = hit.mean()
    near = np.zeros_like(gt_b); near[pts[:, 0], pts[:, 1]] = 1
    recall = (ndimage.binary_dilation(near, iterations=TOL) & gt_b).sum() / gt_b.sum()
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.
    pure = 0  # per group: share of its on-boundary points that belong to its most common object
    for g in groups:
        p = np.array(g).round().astype(int).reshape(-1, 2).clip(0, S-1)
        p = p[dist[p[:, 0], p[:, 1]] <= TOL]
        if len(p): pure += np.bincount(owner[iy[p[:, 0], p[:, 1]], ix[p[:, 0], p[:, 1]]]).max()
    return dict(f1=f1, purity=pure / max(hit.sum(), 1), groups=len(groups))

# ---------- main ----------

if __name__ == '__main__':
    rows = []
    for name, img, lab in TESTS:
        for m, run in METHODS.items():
            t = time.time()
            try: r = score(run(img), lab); r['err'] = ''
            except subprocess.TimeoutExpired: r = dict(f1=0., purity=0., groups=0, err='timed out (120s)')
            except Exception as e: r = dict(f1=0., purity=0., groups=0, err=str(e)[:60])
            rows.append(dict(test=name, objects=lab.max(), method=m, secs=time.time() - t, **r))
            print(f"{name:14} {m:13} F1={r['f1']:.2f} purity={r['purity']:.2f} "
                  f"groups={r['groups']:3}/{lab.max()} {time.time()-t:5.1f}s {r['err']}", flush=True)
    print('\nAverage over tests:')
    for m in METHODS:
        rs = [r for r in rows if r['method'] == m]
        print(f"  {m:13} F1={np.mean([r['f1'] for r in rs]):.2f}  purity={np.mean([r['purity'] for r in rs]):.2f}")
