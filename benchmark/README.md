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
