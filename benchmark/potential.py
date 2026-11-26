"""Potential tests: does CogAlg show the abilities that are supposed to make it special, even in crude form?

1 similarity  - rates two identical circles as more alike than a circle and an ellipse
2 invariance  - same picture twice gives the same description; a changed circle (brighter / bigger)
                or a rotated ellipse is still rated "same kind"
3 hierarchy   - forms a group-of-groups for each pair of nearby shapes
4 code merge  - its code-compression scorer (meta_code.comp_body) would merge a near-duplicate function

Shapes are kept away from the left edge, where CogAlg currently misses them (gives it its best shot).
Run:  python benchmark/potential.py
"""
import os, sys, json, subprocess
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
S = 64
yy, xx = np.mgrid[:S, :S]
def circle(cy, cx, r): return (yy-cy)**2 + (xx-cx)**2 < r*r
def ellipse(cy, cx, ry, rx): return ((yy-cy)/ry)**2 + ((xx-cx)/rx)**2 < 1

# reference R, variant V, other O; pass if CogAlg rates R~V higher than R~O
R_, V_, O_ = (16, 16), (16, 48), (46, 32)
MATCH_TESTS = {
    'same shape':   [(circle(*R_, 8), 200), (circle(*V_, 8), 200),  (ellipse(*O_, 5, 12), 200)],
    'brighter':     [(circle(*R_, 8), 150), (circle(*V_, 8), 240),  (ellipse(*O_, 5, 12), 150)],
    'bigger':       [(circle(*R_, 6), 200), (circle(*V_, 10), 200), (ellipse(*O_, 5, 12), 200)],
    'rotated':      [(ellipse(*R_, 5, 10), 200), (ellipse(*V_, 10, 5), 200), (circle(*O_, 8), 200)],
}
PAIRS = [(circle(16, 24, 7), 200), (circle(16, 40, 4), 200),   # pair A: objects 1, 2
         (circle(46, 24, 7), 200), (circle(46, 40, 4), 200)]   # pair B: objects 3, 4

def image(shapes):
    img = np.full((S, S), 50.); lab = np.zeros((S, S), int)
    for i, (m, v) in enumerate(shapes, 1): img[m] = v; lab[m] = i
    return img, lab

# ---------------- worker side (runs inside a fresh process) ----------------

def nodes(N, seen):  # every node in CogAlg's output tree
    if id(N) in seen: return
    seen.add(id(N)); yield N
    for k in getattr(N, 'N_', []) or []: yield from nodes(k, seen)

def object_counts(N, lab, owner):  # points per object under node N (index 0 = not near any object)
    from cogalg_env import points
    p = np.round(points(N)).astype(int).clip(0, S-1)
    return np.bincount(owner[p[:, 0], p[:, 1]], minlength=lab.max() + 1)

def analyze(shapes):
    from scipy import ndimage
    import cogalg_env as E
    img, lab = image(shapes)
    dist, (iy, ix) = ndimage.distance_transform_edt(lab == 0, return_indices=True)
    owner = np.where(dist <= 3, lab[iy, ix], 0)  # nearest object within 3 px of each pixel
    frame = E.run(img)
    all_ = list(nodes(frame, set())) if frame else []
    counts = [(N, object_counts(N, lab, owner)) for N in all_]
    return E, lab, counts

def best_node(counts, k):  # largest node that is mostly (>=80%) object k, with at least 10 points
    cand = [(c[k], N) for N, c in counts if c.sum() >= 10 and c[k] >= .8 * c.sum()]
    return max(cand, key=lambda t: t[0])[1] if cand else None

def depth(N, seen=None):
    seen = set() if seen is None else seen
    if id(N) in seen or not getattr(N, 'N_', None): return 1
    seen.add(id(N)); return 1 + max(depth(k, seen) for k in N.N_)

def work_match(name):
    E, lab, counts = analyze(MATCH_TESTS[name])
    R, V, O = (best_node(counts, k) for k in (1, 2, 3))
    missing = [n for n, N in zip('RVO', (R, V, O)) if N is None]
    if missing: return dict(result='fail', note=f"shape(s) {','.join(missing)} not found as a group")
    rv, ro = E.similarity(R, V), E.similarity(R, O)
    return dict(result='pass' if rv > ro else 'fail', note=f"match R~V {rv:.3f} vs R~O {ro:.3f}")

def work_hierarchy():
    E, lab, counts = analyze(PAIRS)
    found = 0; tot = np.max([c for _, c in counts], axis=0) if counts else np.zeros(5)  # points found per object
    for a, b in ((1, 2), (3, 4)):  # a node holding most of both members of the pair (>=50% each), little else
        if any(c[a] >= .5 * tot[a] > 0 and c[b] >= .5 * tot[b] > 0 and c[a] + c[b] >= .9 * c.sum()
               for _, c in counts): found += 1
    d = depth(counts[0][0]) if counts else 0
    return dict(result=['fail', 'weak', 'pass'][found], note=f"{found}/2 pairs grouped as a unit, tree depth {d}")

def work_repeat():  # same picture twice in one run: same description?
    import cogalg_env as E
    img, _ = image([(circle(32, 32, 9), 200)])
    A = E.run(img); B = E.run(img)
    sim = E.similarity(A, B) if A and B else float('nan')
    same = bool(A) and bool(B) and len(A.N_) == len(B.N_) and np.isfinite(sim)
    return dict(result='pass' if same else 'fail', note=f"groups {len(A.N_) if A else 0} then {len(B.N_) if B else 0}, match {sim:.3f}")

DUP_A = '''
def f(x, y):
    a = x + y
    b = a * 2
    if a > b: c = a - b
    else: c = b - a
    return [c, a, b]
'''
DUP_B = DUP_A.replace('b = a * 2', 'b = a * 3')            # near-duplicate: one constant changed
OTHER = '''
def g(s):
    out = []
    for ch in s:
        out.append(ch.upper())
    return ''.join(out)
'''
def work_code():
    import ast, cogalg_env as E
    mc = E.mc
    def body(src):
        F = mc.CoF(); fd = ast.parse(src).body[0]
        for node in ast.iter_child_nodes(fd):
            if r := mc.build(F, node): t, fc = r; F.body += [t]; F.fc += fc
        return F
    a, b, o = body(DUP_A), body(DUP_B), body(OTHER)
    dup, unrel = mc.comp_body(a.body, b.body), mc.comp_body(a.body, o.body)
    bar = mc.ave * min(a.fc, b.fc)  # merge threshold used in clust_oF_
    real = max(mc.comp_body(x.body, y.body) for i, x in enumerate(mc.oF_) for y in mc.oF_[i+1:] if x.body and y.body)
    ok = dup > bar and dup > unrel
    return dict(result='pass' if ok else 'fail',
                note=f"near-duplicate {dup} vs unrelated {unrel}, merge bar {bar:.1f}; best real function pair {real}")

# ---------------- main: one fresh process per test ----------------

TESTS = [('1 similarity', 'match', 'same shape'), ('2 invariance', 'repeat', 'same picture twice'),
         ('2 invariance', 'match', 'brighter'),
         ('2 invariance', 'match', 'bigger'), ('2 invariance', 'match', 'rotated'),
         ('3 hierarchy', 'hierarchy', 'pairs of shapes'), ('4 code merge', 'code', 'near-duplicate function')]

if __name__ == '__main__':
    if sys.argv[1:2] == ['worker']:
        kind, name = sys.argv[2], sys.argv[3]
        sys.path.insert(0, HERE)
        r = dict(match=lambda: work_match(name), repeat=work_repeat, hierarchy=work_hierarchy, code=work_code)[kind]()
        print(json.dumps(r)); sys.exit()
    for test, kind, name in TESTS:
        try:
            out = subprocess.run([sys.executable, '-W', 'ignore', __file__, 'worker', kind, name],
                                 capture_output=True, text=True, timeout=180)
            r = json.loads(out.stdout.strip().splitlines()[-1]) if out.returncode == 0 else \
                dict(result='error', note=out.stderr.strip().splitlines()[-1][:90])
        except subprocess.TimeoutExpired: r = dict(result='error', note='timed out (180s)')
        print(f"{test:13} {name:24} {r['result'].upper():6} {r['note']}", flush=True)
