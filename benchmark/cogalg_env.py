"""Load CogAlg (frame_2D_alg) the same way its __main__ does, ready to run on an image array.
Use one process per run: CogAlg keeps global state."""
import sys, os, contextlib
SRC = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'frame_2D_alg')
sys.path.insert(0, SRC); os.chdir(SRC)
with contextlib.redirect_stdout(sys.stderr):
    import agg_recursion as ar, meta_code as mc
    ar.trace_func(vars(ar)); ar.parse_funcs(["agg_recursion.py"])
    for oF in ar.oF_: oF.fdef = ar.nF_[oF.nF]
    ar.inject_oF_(ar.oF_, vars(ar))
    ar.add_fH(2)

def run(img):
    with contextlib.redirect_stdout(sys.stderr):
        return ar.frame_H(image=img.astype(float), iY=0, iX=0, Y=img.shape[0], X=img.shape[1], rV=1, ffb=1)

def points(N, seen=None):  # leaf (y, x) points under a node; +1: comp_pixel trims a 1-px border
    seen = set() if seen is None else seen
    if id(N) in seen: return []
    seen.add(id(N)); kids = list(getattr(N, 'N_', []) or [])
    if not kids: return [(float(N.yx[0]) + 1, float(N.yx[1]) + 1)]
    return [p for k in kids for p in points(k, seen)]

def similarity(A, B):  # CogAlg's own match score between two nodes (base_comp, no side effects on filters)
    return float(ar.val_(ar.base_comp(A, B, fder=0)[0]))
