# Phase 5a: dense aux cell loss on fusion grid tokens (geo_pos on, 2000 stage-1 steps, val K=4)

Val values from the val lines of each log; train columns are means of the last 10 step lines (the "geo" reference row was recomputed the same way from runs/p4_geo/log.jsonl, so its train L1 differs slightly from the phase4 table which used the last line only). Wall s = last step line `sec`. Both runs ran concurrently on one GPU, so wall time is inflated.

| run | F1@500 | F1@1000 | F1@1500 | F1@2000 | center_err_mm@2000 | rot_err_deg@2000 | train coord L1 | aux | aux_rec | tok_acc | wall s | batch/accum |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| geo (G16, ref) | 0.0107 | 0.0077 | 0.0130 | 0.0088 | 1.231 | 69.2 | 0.0771 | n/a | n/a | 0.539 | 728 | 8/1 |
| aux16 | 0.0059 | 0.0101 | 0.0157 | 0.0163 | 1.238 | 82.5 | 0.0775 | 1.465 | 0.923 | 0.580 | 1069 | 8/1 |
| aux32 | 0.0079 | 0.0126 | 0.0173 | 0.0198 | 1.276 | 124.1 | 0.0777 | 1.208 | 0.746 | 0.608 | 1157 | 8/1 |

aux_rec (fraction of positive cells with obj logit > 0), first 10 vs last 10 step lines: aux16 0.906 -> 0.923, aux32 0.724 -> 0.746. Note this is recall only (with pos_weight 10 the head over-predicts positives), so it is not evidence of localisation.
