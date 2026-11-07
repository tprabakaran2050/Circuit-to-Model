# Status (written 2026-11-05, state at the Nov 4 milestone)

Goal and plan: see the proposal summary in [CLAUDE.md](../CLAUDE.md). Design/diagram: [DESIGN.md](DESIGN.md). Tasks for the other machine: [HANDOFF.md](HANDOFF.md).

## Milestones vs the proposal schedule
| Milestone | Due | State |
|---|---|---|
| Generator + CadQuery builder | Oct 21 | Done, tested (round trip 1000 boards, STEP export) |
| B1 + first end-to-end model | Nov 4 | Done: B1 measured; end-to-end model trains but does not localise (see below). Milestone report drafted in docs/report/ |
| Real-board evaluation | Nov 18 | Not started (no KiCad boards, no ArUco capture) |
| Ablations, analysis, report | Dec 4 | Not started |
| nvdiffrast refinement / B3 (stretch) | - | Not started |

## What exists (all in git)
`schema/packages/grammar/program/builder`, `synth/{generate,render,dataset}`, `model/{backbone,fusion,decoder,board2cad}`,
`train.py`, `eval/{match,evaluate}`, `baselines/b1_detect_place.py`, `cli.py`, `scripts/run_b1.py`, 32 tests.

## Verified facts (measured, not assumed)
- Param budget: LoRA 0.147M, fusion 7.099M, decoder 14.200M, embeddings+heads 0.092M, trainable 21.539M, total 43.595M (frozen backbone 22.057M).
- Renderer: ~25 ms/board (8 views, 448px) on RTX 5080; projected part centres land on the right part in the id map (test).
- Oracle B1 (perfect detections, 448px, 8 views): precision 1.0, recall >0.95, centre error <0.05 mm. Placement geometry is exact.
  Parts under 4 visible pixels (tiny passives at 224px) are the only misses, so **use 448px**.
- Overfit: 16 boards, K=4, no randomisation, 600 steps -> teacher-forced token acc 1.0, rot acc 1.0; free-running decode F1 0.74, centre err 0.88 mm.
  (Evaluate with the SAME `salt` as training for memorisation tests, otherwise cameras differ and F1 is ~0. `evaluate(..., salt=0)`.)

## Results on test split (128 boards, 448px, full randomisation, seed 0, single seed)
B1 (grid detector, 2500 steps, `runs/b1/results.json`):
| K | precision | recall | F1 | centre err mm | rot err deg | exec |
|---|---|---|---|---|---|---|
| 1 | 0.688 | 0.362 | 0.474 | 0.82 | 89.7 | 1.0 |
| 4 | 0.549 | 0.636 | 0.590 | 0.77 | 86.2 | 1.0 |
| 8 | 0.477 | 0.735 | 0.578 | 0.73 | 89.1 | 1.0 |
- F1 rises from K=1 to K=4 (hypothesis 2 direction), flat at 8. Precision falls with K (duplicate/cluster errors at merge radius 2mm).
- Rotation error ~90 deg = chance for 4 classes: the B1 detector does not learn rotation (symmetric passives are ambiguous; ICs need pin-1 cue). Fix before claiming a fair baseline.

Board2CAD main run (`configs/base.yaml`, 2000 train boards, 3000+600 steps, finished; test split, 128 boards):
| K | precision | recall | F1 | centre err mm | rot err deg | exec | sec/board |
|---|---|---|---|---|---|---|---|
| 1 | 0.010 | 0.013 | 0.011 | 1.24 | 67.5 | 1.0 | 0.058 |
| 4 | 0.014 | 0.017 | 0.015 | 1.30 | 88.1 | 1.0 | 0.059 |
| 8 | 0.013 | 0.016 | 0.014 | 1.24 | 76.0 | 1.0 | 0.056 |
Final train stats: token acc ~0.59, rot acc ~0.54, coord L1 ~0.077. Val F1 (K=4) was flat at ~0.01 from step 1000 to 3000, and stage-2 LoRA did not help.
**Interpretation: with one pooled CLS token per view the model does not recover part layout; it only learns the package prior.** Executable-program rate is 1.0 (grammar mask works), but that is not accuracy.
Centre error is computed only over the ~1% of matches, so it is not meaningful on its own.
This is the key open problem (H1 currently fails: B1 F1 0.58 vs 0.014). Checkpoints live in `runs/base/` (gitignored, on machine A only).

## Known issues / risks
1. Single pooled token per view is probably too coarse for 2 mm accuracy. First thing to try: `model.pool: grid` (cls + 4x4 patches, 17 tokens/view), then finer grid (8x8) or cross-attending to all patch tokens.
2. (y,x) sort makes sequence order unstable between near-equal y; may hurt autoregressive learning.
3. Coord L1 on normalised x,y (relative to board size) -> 1% error = ~1 mm on 100 mm boards; tolerance is 2 mm. Consider predicting offsets on a coarse grid (classification + residual).
4. B1 rotation at chance; B1 precision drops with more views (merge logic).
5. Hidden-part recall is NaN at K>=4 for B1 because `hidden_parts` marks nothing hidden when many views are used; use K=1..2 or a per-view criterion for that metric.
6. Everything is synthetic. No real-board evidence yet; synthetic-to-real gap is untested.
7. CRLF/LF warnings on Windows are harmless.

## Next steps (ordered)
1. (done) main run recorded above.
2. Run the `pool: grid` ablation (HANDOFF task A) and compare against B1 at K=1/4/8.
3. Fix B1 rotation (add pin-1/texture-aware rot loss, or evaluate B1 without rotation credit) so the baseline is fair.
4. If grid pooling still fails: cross-attention over all 1024 patch tokens per view (memory grows; use K<=4 + gradient accumulation).
5. Ablations from the proposal: views {1,4,8}, frozen vs LoRA, pose input on/off, each randomisation, 3 seeds.
6. Real boards: pick 8-10 open-source KiCad boards, print ArUco markers, record phone video, build the KiCad -> parts-program converter, map FICS-PCB/FPIC taxonomy.
7. Stretch: nvdiffrast render refinement (B3). Optional: Blender backend.
8. Report (due Dec 4).

## Update 2026-11-06
**B1 with image-space rotation** (test, 128 boards; docs/results/b1_rot): old rot err 89.73/86.16/89.13 deg.

| K | precision | recall | F1 | center mm | rot deg | rot sym deg |
|---|---|---|---|---|---|---|
| 1 | 0.675 | 0.355 | 0.465 | 0.84 | 78.15 | 23.70 |
| 4 | 0.542 | 0.620 | 0.578 | 0.78 | 72.38 | 25.65 |
| 8 | 0.468 | 0.730 | 0.570 | 0.73 | 77.46 | 24.06 |

**Board2CAD diagnostics** (val F1 K=4, 64 boards; coord L1 = last-10 train mean; sources docs/results/sweep, phase4, phase5a, phase5b):

| variant | val F1 | train coord L1 |
|---|---|---|
| CLS only (base, 3600 steps) | 0.008 | 0.080 |
| grid G=4 / 8 / 16 (1000 steps) | 0.012 / 0.011 / 0.012 | 0.081 / 0.082 / 0.082 |
| G=16 rerun (2000) | 0.009 | 0.081 |
| + geo | 0.009 | 0.077 |
| + binned coords | 0.005 | 0.088 |
| + geo + bins | 0.010 | 0.085 |
| + aux loss G=16 / G=32 | 0.016 / 0.020 | 0.078 / 0.078 |
| aux on fusion output (G16 rerun) | 0.015 | 0.078 |
| aux on pre-fusion features (G16) | 0.010 | 0.078 |

Aux per-cell detection F1 (first-10 -> last-10 step mean): memory 0.498 -> 0.559, features 0.448 -> 0.560.

**H3, synthetic half** (B1 evaluated on randomised test photos; docs/results/phase5b):

| B1 training | K | precision | recall | F1 | center mm | rot sym deg |
|---|---|---|---|---|---|---|
| randomised | 1 / 4 / 8 | 0.675 / 0.542 / 0.468 | 0.355 / 0.620 / 0.730 | 0.465 / 0.578 / 0.570 | 0.84 / 0.78 / 0.73 | 23.70 / 25.65 / 24.06 |
| none | 1 / 4 / 8 | 0.544 / 0.427 / 0.370 | 0.284 / 0.527 / 0.648 | 0.373 / 0.472 / 0.471 | 0.92 / 0.81 / 0.77 | 28.61 / 26.51 / 25.74 |

**Conclusion:** H1 not supported yet. Per-cell detection is learned equally well before and after fusion, yet coordinate error does not move, so the bottleneck is the autoregressive decoder. Next: decoder conditioned on detections, or set prediction.
