"""Run CogAlg on one image (.npy, grayscale) and print its groups as JSON.
Each group is a list of [y, x] points (leaves of the hierarchy under that group).
Run in a separate process per image: CogAlg keeps global state between calls."""
import sys, os, json, contextlib, numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'frame_2D_alg'))
os.chdir(sys.path[0])
with contextlib.redirect_stdout(sys.stderr):  # keep stdout clean for JSON
    import agg_recursion as ar
    ar.trace_func(vars(ar)); ar.parse_funcs(["agg_recursion.py"])
    for oF in ar.oF_: oF.fdef = ar.nF_[oF.nF]
    ar.inject_oF_(ar.oF_, vars(ar))
    ar.add_fH(2)
    img = np.load(sys.argv[1]).astype(float)
    Y, X = img.shape
    frame = ar.frame_H(image=img, iY=0, iX=0, Y=Y, X=X, rV=1, ffb=1)

def leaves(N, seen):
    if id(N) in seen: return []
    seen.add(id(N)); kids = list(getattr(N, 'N_', []) or [])
    if not kids: return [[float(v) + 1 for v in N.yx]]  # +1: comp_pixel trims a 1-px border
    return [p for k in kids for p in leaves(k, seen)]

groups = [leaves(G, set()) for G in (frame.N_ if frame else [])]
print(json.dumps(groups))
