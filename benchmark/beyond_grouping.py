"""Beyond grouping: tasks where "cut into regions, then describe the outline" cannot win.

Every picture in a task has the same outline kind, so what separates the classes is either the
pattern of change INSIDE a piece (CogAlg's claimed edge: it keeps differences and compares them
again) or how several identical pieces are ARRANGED (its claimed edge: graphs of groups).
Zero training, leave-one-out nearest neighbour, same descriptions as onto_something.py.

  TASK=shading     disc that is flat / lit from one side (linear ramp) / lit from the middle (dome)
  TASK=arrangement 3 identical small squares in a row / in an L / in a triangle (random position, rotation)
  TASK=texture     square filled with stripes / checkerboard / dots, same average brightness

Run:  TASK=shading python benchmark/beyond_grouping.py   (optional env: PER_KIND=20 SEED=1)
"""
import os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import onto_something as O

TASK = os.environ.get('TASK', 'shading')
KINDS = {'shading': ['flat', 'side-lit', 'dome'], 'arrangement': ['row', 'L', 'triangle'],
         'texture': ['stripes', 'checker', 'dots']}[TASK]
S = O.S

def draw(kind, rng):
    from skimage.draw import disk, polygon
    bg = rng.uniform(30, 70)
    cy, cx = 32 + rng.integers(-5, 6), 32 + rng.integers(-5, 6)
    a, s = rng.uniform(0, 2 * np.pi), rng.uniform(.85, 1.15)
    img = np.full((S, S), bg); yy, xx = np.mgrid[:S, :S]
    if TASK == 'shading':
        m = np.zeros((S, S), bool); m[disk((cy, cx), 15 * s, shape=m.shape)] = True
        r = 15 * s; u = ((yy - cy) * np.sin(a) + (xx - cx) * np.cos(a)) / r  # -1..1 across disc
        d = np.hypot(yy - cy, xx - cx) / r
        val = {'flat': np.full((S, S), 170.), 'side-lit': 170 + 60 * u, 'dome': 230 - 120 * d ** 2}[kind]
        img[m] = (val + rng.uniform(-20, 20))[m]
    if TASK == 'arrangement':
        g = 11 * s  # spacing
        pts = {'row': [(-1, 0), (0, 0), (1, 0)], 'L': [(0, 0), (1, 0), (0, 1)],
               'triangle': [(0, -.5), (0, .5), (np.sqrt(3) / 2, 0)]}[kind]
        fg = rng.uniform(160, 230)
        for py, px in pts:
            y = cy + g * (py * np.cos(a) - px * np.sin(a)); x = cx + g * (py * np.sin(a) + px * np.cos(a))
            img[int(round(y)) - 3:int(round(y)) + 4, int(round(x)) - 3:int(round(x)) + 4] = fg
    if TASK == 'texture':
        h = int(14 * s); m = (abs(yy - cy) <= h) & (abs(xx - cx) <= h)
        p = rng.integers(3, 5)  # pattern period (half-period in px)
        u, v = (yy - cy) * np.cos(a) + (xx - cx) * np.sin(a), -(yy - cy) * np.sin(a) + (xx - cx) * np.cos(a)
        pat = {'stripes': (np.floor(u / p) % 2), 'checker': (np.floor(u / p) + np.floor(v / p)) % 2,
               'dots': ((u % (2 * p) - p) ** 2 + (v % (2 * p) - p) ** 2 < (p * .8) ** 2) * 1.}[kind]
        pat = (pat - pat[m].mean()) / (pat[m].std() + 1e-9)  # same average brightness and contrast
        img[m] = (165 + 45 * pat)[m]
    return np.clip(img + rng.normal(0, 3, img.shape), 0, 255)

if __name__ == '__main__':
    rng = np.random.default_rng(O.SEED)
    data = [(k, draw(k, rng)) for k in KINDS for _ in range(O.PER_KIND)]; labels = [k for k, _ in data]
    print(f"[{TASK}] {len(data)} pictures: {O.PER_KIND} each of {', '.join(KINDS)}; chance = {1/len(KINDS):.0%}\n")
    for name, f in [('CogAlg', O.cogalg_desc), ('raw pixels', O.raw_desc), ('HOG', O.hog_desc),
                    ('Hu moments', O.hu_desc), ('segment + Hu', O.seg_hu_desc)]:
        descs = [f(img) for _, img in data]; acc, n = O.nn_accuracy(labels, descs)
        print(f"  {name:12} nearest-neighbour accuracy {acc:4.0%}   (described {n}/{len(data)} pictures)", flush=True)
