# Stage diagnosis (64 val boards, K=4, salt 12345)

## A

GT parts on 64 val boards (K=4); hidden = invisible (<4 px) in all K views (as hidden_recall); px = median over visible (view, part) of f*sqrt(w*h)/depth.

**A**

| pkg | count | mean_per_board | min_per_board | max_per_board | hidden_frac | median_px_size |
|---|---|---|---|---|---|---|
| soic8 | 91 | 1.4219 | 0 | 7 | 0.0 | 14.1227 |
| soic16 | 36 | 0.5625 | 0 | 6 | 0.0 | 19.6821 |
| qfp32 | 16 | 0.25 | 0 | 3 | 0.0 | 28.5611 |
| qfp64 | 17 | 0.2656 | 0 | 4 | 0.0 | 32.9573 |
| sot23 | 87 | 1.3594 | 0 | 8 | 0.0 | 8.1329 |
| r0603 | 440 | 6.875 | 0 | 18 | 0.0 | 3.5836 |
| r0805 | 194 | 3.0312 | 0 | 16 | 0.0 | 5.2355 |
| c0603 | 285 | 4.4531 | 0 | 14 | 0.0 | 3.6284 |
| c1206 | 104 | 1.625 | 0 | 11 | 0.0 | 7.0321 |
| header | 41 | 0.6406 | 0 | 6 | 0.0 | 18.1281 |
| usb | 12 | 0.1875 | 0 | 4 | 0.0 | 27.3108 |
| electrolytic | 37 | 0.5781 | 0 | 7 | 0.0 | 22.9782 |
| box | 35 | 0.5469 | 0 | 6 | 0.0 | 19.975 |
| ALL | 1395 | 21.7969 | 5 | 40 | 0.0 | 4.79 |

## B1.1

Per-view detector output before lift/merge vs GT parts visible (>=4 px) in that view; hit = same pkg and within 1 grid cell (14 px), Hungarian; counts summed over views.

**B1.1**

| pkg | gt | pred | tp | precision | recall |
|---|---|---|---|---|---|
| soic8 | 364 | 257 | 214 | 0.8327 | 0.5879 |
| soic16 | 144 | 81 | 63 | 0.7778 | 0.4375 |
| qfp32 | 64 | 85 | 47 | 0.5529 | 0.7344 |
| qfp64 | 68 | 39 | 36 | 0.9231 | 0.5294 |
| sot23 | 348 | 178 | 169 | 0.9494 | 0.4856 |
| r0603 | 1755 | 978 | 730 | 0.7464 | 0.416 |
| r0805 | 776 | 388 | 265 | 0.683 | 0.3415 |
| c0603 | 1137 | 686 | 548 | 0.7988 | 0.482 |
| c1206 | 416 | 252 | 229 | 0.9087 | 0.5505 |
| header | 164 | 88 | 72 | 0.8182 | 0.439 |
| usb | 48 | 48 | 44 | 0.9167 | 0.9167 |
| electrolytic | 148 | 122 | 112 | 0.918 | 0.7568 |
| box | 140 | 85 | 78 | 0.9176 | 0.5571 |
| ALL | 5572 | 3287 | 2607 | 0.7931 | 0.4679 |

## B1.2

Final merged B1 board vs GT, Hungarian on type+centre; centre error = median over matched parts; per-pkg table at 2 mm.

**B1.2 tolerance sweep**

| setting | tp | fp | fn | precision | recall | f1 | median_center_err_mm |
|---|---|---|---|---|---|---|---|
| tol 1 mm | 689 | 993 | 706 | 0.4096 | 0.4939 | 0.4478 | 0.4901 |
| tol 2 mm | 960 | 722 | 435 | 0.5707 | 0.6882 | 0.624 | 0.6787 |
| tol 4 mm | 1036 | 646 | 359 | 0.6159 | 0.7427 | 0.6734 | 0.7293 |
| tol 8 mm | 1056 | 626 | 339 | 0.6278 | 0.757 | 0.6864 | 0.7422 |
| tol 1 mm type-ignored | 807 | 875 | 588 | 0.4798 | 0.5785 | 0.5245 | 0.4627 |
| tol 2 mm type-ignored | 1113 | 569 | 282 | 0.6617 | 0.7978 | 0.7234 | 0.6426 |
| tol 4 mm type-ignored | 1220 | 462 | 175 | 0.7253 | 0.8746 | 0.793 | 0.7171 |
| tol 8 mm type-ignored | 1268 | 414 | 127 | 0.7539 | 0.909 | 0.8242 | 0.7735 |

**B1.2 per pkg @2mm**

| pkg | gt | pred | tp | precision | recall |
|---|---|---|---|---|---|
| soic8 | 91 | 123 | 72 | 0.5854 | 0.7912 |
| soic16 | 36 | 47 | 24 | 0.5106 | 0.6667 |
| qfp32 | 16 | 38 | 14 | 0.3684 | 0.875 |
| qfp64 | 17 | 23 | 15 | 0.6522 | 0.8824 |
| sot23 | 87 | 85 | 65 | 0.7647 | 0.7471 |
| r0603 | 440 | 498 | 269 | 0.5402 | 0.6114 |
| r0805 | 194 | 226 | 125 | 0.5531 | 0.6443 |
| c0603 | 285 | 347 | 193 | 0.5562 | 0.6772 |
| c1206 | 104 | 121 | 87 | 0.719 | 0.8365 |
| header | 41 | 56 | 19 | 0.3393 | 0.4634 |
| usb | 12 | 16 | 12 | 0.75 | 1.0 |
| electrolytic | 37 | 53 | 35 | 0.6604 | 0.9459 |
| box | 35 | 49 | 30 | 0.6122 | 0.8571 |

**B1.2 count per board**

|  | mean |
|---|---|
| predicted | 26.2812 |
| GT | 21.7969 |

## C

p5_aux16b aux head per (view, 16x16 cell): pred cell = obj logit>0 with argmax class; tp = GT cell of class c predicted as object of class c; objectness-only row ignores class.

**C per pkg**

| pkg | gt_cells | pred_cells | tp | precision | recall |
|---|---|---|---|---|---|
| soic8 | 288 | 838 | 263 | 0.3138 | 0.9132 |
| soic16 | 112 | 283 | 95 | 0.3357 | 0.8482 |
| qfp32 | 64 | 198 | 56 | 0.2828 | 0.875 |
| qfp64 | 68 | 150 | 58 | 0.3867 | 0.8529 |
| sot23 | 274 | 596 | 232 | 0.3893 | 0.8467 |
| r0603 | 1118 | 3041 | 857 | 0.2818 | 0.7665 |
| r0805 | 539 | 448 | 218 | 0.4866 | 0.4045 |
| c0603 | 794 | 1689 | 562 | 0.3327 | 0.7078 |
| c1206 | 294 | 567 | 250 | 0.4409 | 0.8503 |
| header | 125 | 326 | 104 | 0.319 | 0.832 |
| usb | 48 | 137 | 47 | 0.3431 | 0.9792 |
| electrolytic | 132 | 400 | 123 | 0.3075 | 0.9318 |
| box | 123 | 229 | 87 | 0.3799 | 0.7073 |
| ALL | 3979 | 8902 | 2952 | 0.3316 | 0.7419 |

**C objectness**

| metric | value |
|---|---|
| precision | 0.4464 |
| recall | 0.9987 |
| f1 | 0.617 |
| f1 via model._aux_loss (mean of batches) | 0.6151 |

## D1

Teacher-forced decoder on val: next-token accuracy on package positions (unconstrained argmax), EOS positions predicted right, early-EOS errors, x/y error in mm over part positions, rotation accuracy, normalised xy L1 and the training l_coord-style L1 (x,y,w,h incl. board position).

**D1**

| model | pkg_token_acc | pkg_positions | eos_correct | eos_positions | early_eos_wrong | xy_err_mm_mean | xy_err_mm_median | rot_acc | xy_l1_norm | l1_train_def |
|---|---|---|---|---|---|---|---|---|---|---|
| p5_aux16b | 0.4903 | 1395 | 36 | 64 | 28 | 19.0832 | 17.669 | 0.4731 | 0.1399 | 0.0781 |
| base | 0.3742 | 1395 | 30 | 64 | 40 | 19.9009 | 17.7828 | 0.4631 | 0.1458 | 0.08 |

## D2

Free-running greedy generate vs GT; type-ignored rows treat all pkgs as one type; multiset row matches on type only (no distance); histograms are totals over all boards.

**D2 p5_aux16b free-running**

| setting | tp | fp | fn | precision | recall | f1 | median_center_err_mm |
|---|---|---|---|---|---|---|---|
| tol 2 mm | 22 | 1533 | 1373 | 0.0141 | 0.0158 | 0.0149 | 1.4038 |
| tol 4 mm | 57 | 1498 | 1338 | 0.0367 | 0.0409 | 0.0386 | 2.2775 |
| tol 8 mm | 136 | 1419 | 1259 | 0.0875 | 0.0975 | 0.0922 | 5.2397 |
| tol 16 mm | 355 | 1200 | 1040 | 0.2283 | 0.2545 | 0.2407 | 10.6317 |
| tol 2 mm type-ignored | 68 | 1487 | 1327 | 0.0437 | 0.0487 | 0.0461 | 1.2447 |
| tol 4 mm type-ignored | 183 | 1372 | 1212 | 0.1177 | 0.1312 | 0.1241 | 2.5267 |
| tol 8 mm type-ignored | 344 | 1211 | 1051 | 0.2212 | 0.2466 | 0.2332 | 4.2608 |
| tol 16 mm type-ignored | 647 | 908 | 748 | 0.4161 | 0.4638 | 0.4386 | 8.4908 |
| type multiset (no distance) | 961 | 594 | 434 | 0.618 | 0.6889 | 0.6515 | n/a |

**D2 p5_aux16b count and type histogram**

| pkg | gt_total | pred_total |
|---|---|---|
| soic8 | 91 | 93 |
| soic16 | 36 | 39 |
| qfp32 | 16 | 10 |
| qfp64 | 17 | 14 |
| sot23 | 87 | 87 |
| r0603 | 440 | 705 |
| r0805 | 194 | 61 |
| c0603 | 285 | 335 |
| c1206 | 104 | 96 |
| header | 41 | 37 |
| usb | 12 | 22 |
| electrolytic | 37 | 39 |
| box | 35 | 17 |
| ALL | 1395 | 1555 |
| mean parts/board | 21.7969 | 24.2969 |

**D2 base free-running**

| setting | tp | fp | fn | precision | recall | f1 | median_center_err_mm |
|---|---|---|---|---|---|---|---|
| tol 2 mm | 10 | 1703 | 1385 | 0.0058 | 0.0072 | 0.0064 | 0.952 |
| tol 4 mm | 34 | 1679 | 1361 | 0.0198 | 0.0244 | 0.0219 | 2.4441 |
| tol 8 mm | 80 | 1633 | 1315 | 0.0467 | 0.0573 | 0.0515 | 5.1096 |
| tol 16 mm | 214 | 1499 | 1181 | 0.1249 | 0.1534 | 0.1377 | 10.403 |
| tol 2 mm type-ignored | 64 | 1649 | 1331 | 0.0374 | 0.0459 | 0.0412 | 1.2256 |
| tol 4 mm type-ignored | 152 | 1561 | 1243 | 0.0887 | 0.109 | 0.0978 | 2.3422 |
| tol 8 mm type-ignored | 300 | 1413 | 1095 | 0.1751 | 0.2151 | 0.1931 | 4.2337 |
| tol 16 mm type-ignored | 612 | 1101 | 783 | 0.3573 | 0.4387 | 0.3938 | 9.2686 |
| type multiset (no distance) | 708 | 1005 | 687 | 0.4133 | 0.5075 | 0.4556 | n/a |

**D2 base count and type histogram**

| pkg | gt_total | pred_total |
|---|---|---|
| soic8 | 91 | 220 |
| soic16 | 36 | 7 |
| qfp32 | 16 | 8 |
| qfp64 | 17 | 14 |
| sot23 | 87 | 60 |
| r0603 | 440 | 1088 |
| r0805 | 194 | 12 |
| c0603 | 285 | 157 |
| c1206 | 104 | 66 |
| header | 41 | 34 |
| usb | 12 | 7 |
| electrolytic | 37 | 26 |
| box | 35 | 14 |
| ALL | 1395 | 1713 |
| mean parts/board | 21.7969 | 26.7656 |

## D3

Dummy predictors with GT package list and wrong-by-construction centres: F1 at tol 2/4/8/16 mm and coord L1 (normalised) vs the models' D1 numbers; the 0.078 row is the figure quoted in CLAUDE.md, not measured here.

**D3 F1 by tolerance**

| predictor | tol_mm | tp | fp | fn | precision | recall | f1 |
|---|---|---|---|---|---|---|---|
| GT types, centre = board centre | 2 | 5 | 1390 | 1390 | 0.0036 | 0.0036 | 0.0036 |
| GT types, centre = board centre | 4 | 20 | 1375 | 1375 | 0.0143 | 0.0143 | 0.0143 |
| GT types, centre = board centre | 8 | 83 | 1312 | 1312 | 0.0595 | 0.0595 | 0.0595 |
| GT types, centre = board centre | 16 | 269 | 1126 | 1126 | 0.1928 | 0.1928 | 0.1928 |
| GT types, centre = board centre (type-ignored) | 2 | 5 | 1390 | 1390 | 0.0036 | 0.0036 | 0.0036 |
| GT types, centre = board centre (type-ignored) | 4 | 20 | 1375 | 1375 | 0.0143 | 0.0143 | 0.0143 |
| GT types, centre = board centre (type-ignored) | 8 | 83 | 1312 | 1312 | 0.0595 | 0.0595 | 0.0595 |
| GT types, centre = board centre (type-ignored) | 16 | 269 | 1126 | 1126 | 0.1928 | 0.1928 | 0.1928 |
| GT types, centre = train mean per sort rank | 2 | 25 | 1370 | 1370 | 0.0179 | 0.0179 | 0.0179 |
| GT types, centre = train mean per sort rank | 4 | 83 | 1312 | 1312 | 0.0595 | 0.0595 | 0.0595 |
| GT types, centre = train mean per sort rank | 8 | 223 | 1172 | 1172 | 0.1599 | 0.1599 | 0.1599 |
| GT types, centre = train mean per sort rank | 16 | 539 | 856 | 856 | 0.3864 | 0.3864 | 0.3864 |
| GT types, centre = train mean per sort rank (type-ignored) | 2 | 55 | 1340 | 1340 | 0.0394 | 0.0394 | 0.0394 |
| GT types, centre = train mean per sort rank (type-ignored) | 4 | 125 | 1270 | 1270 | 0.0896 | 0.0896 | 0.0896 |
| GT types, centre = train mean per sort rank (type-ignored) | 8 | 280 | 1115 | 1115 | 0.2007 | 0.2007 | 0.2007 |
| GT types, centre = train mean per sort rank (type-ignored) | 16 | 601 | 794 | 794 | 0.4308 | 0.4308 | 0.4308 |

**D3 coord L1**

| predictor | xy_l1_norm | l1_train_def |
|---|---|---|
| board centre | 0.224 | 0.1071 |
| train mean per rank | 0.1724 | 0.0824 |
| train log (docs: coord L1) | n/a | 0.078 |
| p5_aux16b teacher-forced (D1) | 0.1399 | 0.0781 |
| base teacher-forced (D1) | 0.1458 | 0.08 |
