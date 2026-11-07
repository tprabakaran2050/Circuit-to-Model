# Phase 5b: aux head before fusion (diagnostic) and B1 without appearance randomisation (H3, synthetic)

## 1. Diagnostic: aux loss on fusion output (memory) vs pre-fusion features
Both: geo_pos on, G=16, 2000 stage-1 steps, aux_cells 1.0. Aux columns are mean of first 10 step lines -> mean of last 10 step lines; train coord L1 is last-10 mean. Val F1 is K=4. Logs: aux16b_log.jsonl, auxfeat16_log.jsonl.

| run | val F1@1000 | val F1@2000 | aux | aux_rec | aux_prec | aux_f1 | train coord L1 |
|---|---|---|---|---|---|---|---|
| aux16b (memory) | 0.0141 | 0.0149 | 2.2777 -> 1.4646 | 0.9078 -> 0.9221 | 0.3553 -> 0.4010 | 0.4979 -> 0.5587 | 0.0776 |
| auxfeat16 (features) | 0.0111 | 0.0101 | 2.6891 -> 1.8782 | 0.8462 -> 0.8822 | 0.3146 -> 0.4105 | 0.4484 -> 0.5601 | 0.0776 |

## 2. H3 synthetic: B1 trained with vs without appearance randomisation
Both evaluated on the randomised test photos (configs/base.yaml data, normal test split, salt 12345). No-randomisation model: configs/b1_norand.yaml, 2500 steps, `--eval-config configs/base.yaml`. Randomised row copied from docs/results/b1_rot/README.md (new B1). Raw: b1_norand_results.json.

| B1 training | K | precision | recall | f1 | center_err_mm | rot_err_sym_deg |
|---|---|---|---|---|---|---|
| randomised | 1 | 0.6754921928038018 | 0.35510349750178444 | 0.46549707602339185 | 0.8374846565927953 | 23.698492462311556 |
| randomised | 4 | 0.5416276894293732 | 0.619914346895075 | 0.5781328007988018 | 0.7781916061341174 | 25.647668393782382 |
| randomised | 8 | 0.46776406035665297 | 0.7301927194860813 | 0.5702341137123745 | 0.7255419073381735 | 24.06158357771261 |
| no randomisation | 1 | 0.5440874914559125 | 0.28408279800142755 | 0.37327080890973036 | 0.9213294756691556 | 28.605527638190956 |
| no randomisation | 4 | 0.426632004621606 | 0.5271234832262669 | 0.47158365261813534 | 0.8055494298432677 | 26.506431956668923 |
| no randomisation | 8 | 0.3698044009779951 | 0.6477516059957173 | 0.47081712062256814 | 0.7708142674142043 | 25.735537190082646 |
