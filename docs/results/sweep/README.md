Gate G1 decision (Opus): every pooling (cls, G=4/8/16) gives val F1 ~0.012 at step 1000, below the 0.05 threshold. Per PLAN.md, Phase 3 is not started; Phase 4 tests a geometric position embedding (each grid token gets the board-plane point its camera ray hits) and bin+residual x,y coordinates, as a 2x2 at G=16 (docs/results/phase4/).

# Pooling sweep (Phase 1)

val = K=4 eval. Last-logged tok_acc/coord/rot_acc are from the last step line (cls: step 3600, stage 2, K=2; G runs: step 1000, stage 1, K=4). Wall time = last "sec" in log.jsonl. Peak VRAM is the highest nvidia-smi sample for the whole GPU (sampled every ~2 min, not per run): 7581 MiB with g4+g8 running together; 5515 MiB with g4 alone.

| run | tokens/view | val F1 @500 | val F1 @1000 | val center_err_mm @1000 | val exec_rate @1000 | tok_acc | coord | rot_acc | wall time | peak VRAM seen | ran concurrently |
|---|---|---|---|---|---|---|---|---|---|---|---|
| cls | 1 | n/a | 0.011260556771973726 | 1.1424454303806675 | 1.0 | 0.5888888888888889 | 0.07675278186798096 | 0.5365853309631348 | 16441.9 s (3600 steps) | n/a | n/a |
| G=4 | 17 | 0.006812375816065853 | 0.012449424214130096 | 1.1674360478925476 | 1.0 | 0.5174418604651163 | 0.07772096246480942 | 0.6025640964508057 | 349.8 s (17:43:18 start) | 7581 MiB (shared sample) | yes (with g8, g16) |
| G=8 | 65 | 0.007936507936507936 | 0.011370814908401767 | 1.1648837606147264 | 1.0 | 0.5232558139534884 | 0.07620324939489365 | 0.6217948794364929 | 386.3 s (17:45:44 start) | 7581 MiB (shared sample) | yes (with g4, g16) |
| G=16 | 257 | 0.009326726901777906 | 0.011814899901542499 | 1.1220283041699788 | 1.0 | 0.5290697674418605 | 0.07547376304864883 | 0.6089743375778198 | 240.2 s (17:51:19 start) | 7581 MiB (shared sample) | yes (with g8 and end of g4) |
