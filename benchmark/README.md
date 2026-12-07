# CogAlg benchmark

Does CogAlg find and group object boundaries in images where the right answer is known?

`python benchmark/benchmark.py` (needs numpy, scipy, scikit-image, matplotlib, opencv-python-headless)

- **Images:** six 64x64 synthetic shapes (CogAlg's tile size): circle, square, two shapes, three shapes, circle on a gradient, noisy shapes.
- **Compared with:** Canny edges and Felzenszwalb segmentation, both classic unsupervised methods from the 1980s and 2000s.
- **Scores:** boundary F1 (points on true outlines, outlines covered; 0-1), purity (each group stays on one object; 0-1), number of groups vs objects.

## Results (branch point b10ca1b, 2026-11-26)

| Test | CogAlg F1 / purity | Canny | Felzenszwalb |
|---|---|---|---|
| circle | 0.88 / 1.00 | 1.00 / 1.00 | 0.97 / 1.00 |
| square | 0.00 (found nothing) | 1.00 / 1.00 | 1.00 / 1.00 |
| two shapes | 0.89 / 0.85 | 1.00 / 1.00 | 1.00 / 1.00 |
| three shapes | 0.71 / 0.60 | 1.00 / 1.00 | 1.00 / 1.00 |
| circle on gradient | 0.95 / 1.00 | 1.00 / 1.00 | 1.00 / 1.00 |
| noisy shapes | timed out (>120 s) | 1.00 / 1.00 | 0.99 / 1.00 |
| **average** | **0.57 / 0.58** | **1.00 / 1.00** | **0.99 / 1.00** |

# Potential tests

`python benchmark/potential.py`: does CogAlg show, even crudely, the abilities that are supposed to make it special?

| Test | What it checks | Result (b10ca1b) |
|---|---|---|
| 1 similarity | two identical circles rated more alike than circle vs ellipse | FAIL: with an ellipse present it barely finds the circles |
| 2 invariance: same picture twice | same image twice gives the same description | FAIL: 2 groups, then 32 flat points; comparison returns NaN |
| 2 invariance: brighter / bigger | changed circle still "same kind" | FAIL: circles not found as groups |
| 2 invariance: rotated | rotated ellipse still "same kind" | FAIL: rates ellipse closer to a circle (0.18) than to its rotated copy (0.10) |
| 3 hierarchy | each pair of nearby shapes becomes one unit | FAIL: deep tree, but only small fragments bridging shapes, no pair units |
| 4 code merge | merge scorer prefers a near-duplicate function over an unrelated one | PASS: 19 vs -8 (bar 5.7). But no pair of its real functions scores above -6, so nothing ever merges |

# Is it onto something? Zero-training shape sorting

`python benchmark/onto_something.py` (env `PER_KIND=20 SEED=1` for bigger runs). Circles, ellipses and triangles (the shapes CogAlg currently detects), each redrawn with random position, size, rotation and brightness. Score: is each picture's nearest neighbour, by description, the same kind of shape? Chance is 33%. Pictures CogAlg fails to describe count as wrong.

Run on kwcckw `f797095`, 2026-12-03; 3 fresh sets of 60 pictures each:

| Description (no training) | Accuracy | On pictures it described |
|---|---|---|
| CogAlg | 52-58% (described 48-52 of 60) | 60-71% |
| raw pixels | 33-38% | same |
| HOG (2005) | 68-77% | same |
| Hu moments (1962) | 100% | same |

## Harder conditions (robustness), kwcckw `f797095`

`COND=noise|gradient|clutter`: grainy picture (noise sigma 15), uneven lighting (a tilted brightness ramp of ±40), or 3 small distractor blobs. Each cell is the average over 3 fresh sets of 60 pictures (seeds 4-6; clean uses seeds 1-4). Range in brackets.

| Description | clean | noise | uneven light | clutter |
|---|---|---|---|---|
| CogAlg | 57% (52-62) | 53% (50-55) | **59% (52-73)** | **56% (53-60)** |
| HOG | 73% (68-77) | **58% (57-58)** | 51% (50-53) | 48% (43-55) |
| Hu moments | **100%** | 47% (35-55) | 43% (40-47) | 42% (35-53) |
| raw pixels | 35% | 40% | 41% | 33% |

CogAlg barely degrades (57% clean, 53-59% in hard conditions) while Hu moments fall from 100% to about 44%. It scores highest under uneven light and clutter, even though the 7-13 pictures per set it fails to describe count as wrong. Most of those failures are one crash: `list.remove(x): x not in list` in `Ft2G` (called from `sum2G`), mostly on triangles.

## Same test with that one crash guarded (scratch patch, not committed to CogAlg)

`agg_recursion.py:473` in `Ft2G`: `N.rim.remove(pL)` changed to `(pL in N.rim) and N.rim.remove(pL)`. CogAlg then describes 57-60 of every 60 pictures. Seeds 4-6 for every condition; all methods on the same pictures:

| Description | clean | noise | uneven light | clutter |
|---|---|---|---|---|
| CogAlg (guarded) | 67% (57-73) | **59% (57-62)** | **68% (62-72)** | **67% (57-73)** |
| HOG | 73% | 58% | 51% | 48% |
| Hu moments | **100%** | 47% | 43% | 42% |
| raw pixels | 41% | 40% | 41% | 33% |

Under uneven light and clutter, CogAlg beats HOG on every one of the 3 sets (by 9-30 points) and beats Hu moments by 20+ points. Clean, Hu moments still wins outright.

## Control: does CogAlg's edge come from its new ideas, or just from grouping first?

Added `segment + Hu` to `onto_something.py`: a pipeline made only of old parts. Felzenszwalb segmentation (2004) picks the main piece (the largest region not touching the border), then Hu moments (1962) describe its outline. Same pictures, seeds 4-6, 20 per shape, CogAlg = kwcckw `60c90b2` with the `Ft2G` crash guarded:

| Description | clean | noise | uneven light | clutter |
|---|---|---|---|---|
| CogAlg (guarded) | 59% | 59% | 62% | 58% |
| HOG | 73% | 58% | 51% | 48% |
| Hu moments (whole picture) | 100% | 47% | 43% | 42% |
| **segment + Hu (old parts only)** | **100%** | **98%** | **96%** | **100%** |
| raw pixels | 41% | 40% | 41% | 33% |

The old-parts pipeline beats CogAlg by 35-42 points in every condition. CogAlg's robustness compared with HOG and whole-picture Hu is real, but grouping before describing (a known idea) explains it fully. This test shows no added value yet from CogAlg's novel parts (overlap-as-match, derivative hierarchy, learned prediction). CogAlg also varies a few points from run to run on the same pictures (59-68% earlier, 58-62% here).

Also fixed: `nn_accuracy` no longer crashes when a method describes 0 pictures.

## Beyond grouping: tasks aimed at CogAlg's new ideas (`beyond_grouping.py`)

In every task the outline is the same kind, so "cut into regions, then describe the outline" should not win. What separates the classes is either the pattern of change inside a piece (CogAlg keeps differences and compares them again) or how identical pieces are arranged (CogAlg builds graphs of groups). Examples: `beyond_examples.png`. Seeds 4-6, 20 per kind, chance 33%, CogAlg = kwcckw `60c90b2` with the `Ft2G` guard:

| Description | shading (flat / side-lit / dome) | arrangement (3 squares: row / L / triangle) | texture (stripes / checker / dots) |
|---|---|---|---|
| CogAlg (guarded) | 66% | **27%** (describes 49/60) | 51% (describes 51/60) |
| HOG | **69%** | **62%** | 58% |
| Hu moments (whole picture) | 46% | **62%** | 41% |
| segment + Hu | 67% | 53% | **61%** |
| raw pixels | 52% | 37% | 34% |

Even on tasks chosen to favour its new parts, CogAlg does not beat the classics. It ties on shading, trails on texture, and falls below chance on arrangement. The missing pictures are not crashes: on sparse pictures CogAlg returns no frame because it judges nothing worth forming. Caveat: the descriptor is the frame-level summary (`F.dTT`, `kern`). The arrangement may exist inside its graph and get averaged away in that summary. A fairer read would compare the graphs themselves, but CogAlg has no working graph-to-graph comparison at frame level yet.
