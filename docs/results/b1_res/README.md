# B1 vs input resolution

Same as docs/results/b1_rot except `data.res`: `scripts/run_b1.py --config configs/b1_res<R>.yaml --steps 2500 --out runs/b1_res<R>` (bs 4 default, lr 3e-4, randomised training, seed 0, test split, salt 12345). 448 row = docs/results/b1_rot (configs/base.yaml). Raw: results_448.json, results_672.json, results_896.json.

| res | K | precision | recall | f1 | center_err_mm | rot_err_sym_deg | sec_per_board |
|---|---|---|---|---|---|---|---|
| 448 | 1 | 0.6754921928038018 | 0.35510349750178444 | 0.46549707602339185 | 0.8374846565927953 | 23.698492462311556 | n/a |
| 448 | 4 | 0.5416276894293732 | 0.619914346895075 | 0.5781328007988018 | 0.7781916061341174 | 25.647668393782382 | n/a |
| 448 | 8 | 0.46776406035665297 | 0.7301927194860813 | 0.5702341137123745 | 0.7255419073381735 | 24.06158357771261 | n/a |
| 672 | 1 | 0.78586609989373 | 0.5278372591006424 | 0.6315115286080274 | 0.6240420199904184 | 19.959432048681542 | 0.052679674699902534 |
| 672 | 4 | 0.6370347585358351 | 0.7391149179157744 | 0.6842887824219395 | 0.5256175868756405 | 16.9917914051183 | 0.16992798261344433 |
| 672 | 8 | 0.5777503090234858 | 0.8340471092077087 | 0.6826347305389222 | 0.4865682974063483 | 14.403080872913993 | 0.32650243677198887 |
| 896 | 1 | 0.8002767527675276 | 0.6192005710206995 | 0.6981891348088531 | 0.4936480548821543 | 13.17579250720461 | 0.025073416531085968 |
| 896 | 4 | 0.650156561343581 | 0.8151320485367595 | 0.7233570863024545 | 0.3887398766215304 | 11.860770577933451 | 0.09407895617187023 |
| 896 | 8 | 0.5836081017428167 | 0.8843683083511777 | 0.7031782065834279 | 0.3672961428296587 | 8.934624697336561 | 0.18671805411577225 |

Wall time (train 2500 steps + eval, both runs shared the GPU at the same time, so times are inflated and not comparable): 672 = 946 s, 896 = 1078 s. 448 = 8 min 54 s (see b1_rot, also shared).
Peak GPU memory (torch max_memory_allocated, per process): 672 = 1.35 GiB, 896 = 2.32 GiB. 448 not measured.
sec_per_board includes rendering and is affected by the concurrent run (672 evaluated while 896 trained). Not a clean speed measure. 448 row has no timing (field added after that run).

Caveat: the visibility rule `vis < 4` pixels in build_targets/hidden_parts is in pixels, so at higher res more small parts count as visible targets. Not changed.
