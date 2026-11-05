# Design

## Architecture (renders on GitHub)

```mermaid
flowchart LR
  subgraph DATA["Synthetic data (on the fly, seed -> board)"]
    G["generate.py<br/>board outline 40-120mm<br/>5-40 parts, repeated rows"] --> R["render.py<br/>pinhole cameras on a ring<br/>ray/box z-buffer renderer<br/>domain randomisation"]
    G --> T["grammar.py<br/>tokens + (x,y,w,h) + rot class<br/>sorted by (y,x)"]
  end
  R -->|"K views 448x448 uint8<br/>+ pose (R, centre) 12-d"| BB
  subgraph MODEL["Board2CAD model (21.54M trainable, 43.6M total)"]
    BB["DINOv2 ViT-S/14<br/>frozen, LoRA r=8 on q,v (stage 2)"] -->|"1 CLS token per view<br/>(or cls + 4x4 grid)"| FU
    FU["ViewFusion<br/>+ pose proj + view-index emb<br/>4 layers, d=384, ff=1536"] -->|memory| DEC
    DEC["ProgramDecoder (AR)<br/>6 layers, d=384, cross-attn<br/>prev coords fed back"] --> H1["token head -> next token<br/>(grammar-masked)"]
    DEC --> H2["coord head -> x,y,w,h of this token"]
    DEC --> H3["rot head -> 0/90/180/270"]
  end
  T -->|"teacher forcing<br/>L = Ltok + 0.5 Lcoord + 0.25 Lrot"| MODEL
  H1 & H2 & H3 --> P["program.py<br/>board(W,L) / part(pkg,x,y,rot,w,h)"]
  P --> CQ["builder.py<br/>CadQuery source -> solid -> STEP"]
  P --> EV["eval/match.py<br/>Hungarian: type + centre <= 2mm<br/>F1, centre/rot/size err, exec rate"]
```

## Baseline B1 (detect-then-place)

```mermaid
flowchart LR
  V["K views"] --> D["frozen DINOv2 patch tokens<br/>14px cells"] --> GD["GridDetector (conv head)<br/>obj + package + rot + sub-cell offset"]
  GD --> L["lift pixel to board plane<br/>z = package height (known camera)"] --> M["merge across views<br/>same package within 2mm, weighted mean"] --> TP["nominal package template<br/>(w,h from table)"] --> B["Board"]
```

## Coordinate frame
Origin at board corner, x right, y up, z out of the board, mm. Board top surface z=0, board occupies z in [-1.6, 0].
Part `(x, y)` is the footprint centre; `rot` in {0,1,2,3} = rot*90 degrees counter-clockwise; `(w, h)` are the
package-frame size before rotation (footprint extent swaps when rot is odd). Body height comes from the package table
(`packages.py`), it is not a program parameter.

## Token grammar
`BOS BOARD pkg_1 ... pkg_n EOS`, 1 <= n <= 40. 12 package families + `box` fallback (`ALL_PACKAGES`, vocab 17).
Continuous values are aligned to tokens: BOARD position = (W/120, L/120), part position = (x/W, y/L, w/32, h/32).
Hidden state at position j predicts token j+1 AND the numbers/rotation of token j; the numbers of token j-1 are fed
back as input at position j. `allowed_next` masks invalid transitions so every decoded sequence parses.

## Deviations from the proposal (all deliberate, documented)
| Proposal | Here | Why |
|---|---|---|
| Blender renders | Own GPU ray-cast renderer (`synth/render.py`) | Blender not installed; exact occlusion; ~25ms/board; no image storage needed. Blender backend is a TODO. |
| 42.55M total params | 43.6M total (trainable 21.54M matches 21.55M) | Real DINOv2 ViT-S/14 is 22.06M, not 21M. |
| Stored dataset of 10k boards | Boards rendered on the fly from seeds | Saves ~48GB; same determinism. |
| YOLO-style B1 | Conv grid detector on frozen DINOv2 patches | No YOLO dependency; same detect-lift-merge-template structure. |
| One pooled token per view | Default as proposed; `pool: grid` option adds a 4x4 patch grid | First run shows the single token is not enough (see STATUS). |
| Part order | (y,x) sort, as proposed | Near-equal y can reorder parts between runs; consider row-bucketed ordering if this hurts. |

## Randomisation flags (ablation switches, `data.randomize`)
`lighting, glare, blur, mask_color, background, noise` (each bool). Pose-calibration noise: `pose_rot_noise_deg`, `pose_trans_noise_mm` (train only).
