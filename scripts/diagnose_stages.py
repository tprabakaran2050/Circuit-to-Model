"""Per-stage diagnosis of B1 and Board2CAD on the same val boards.

usage: PYTHONPATH=src python scripts/diagnose_stages.py [--n-boards 64] [--K 4]
Writes docs/results/diagnose/diagnose.json and REPORT.md (tables are rendered from the same rounded numbers).
"""
import argparse
import json
import time
import traceback
from collections import Counter, defaultdict
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment

from board2cad.baselines.b1_detect_place import GridDetector, PATCH, decode_grid, detections_to_board
from board2cad.cli import load_config
from board2cad.eval.match import hidden_parts, match_parts
from board2cad.grammar import EOS, PAD, PKG_OFFSET
from board2cad.model.backbone import Backbone
from board2cad.model.board2cad import Board2CAD, ModelConfig
from board2cad.packages import ALL_PACKAGES, PACKAGES
from board2cad.schema import Board, Part
from board2cad.synth.dataset import make_batch
from board2cad.synth.generate import generate_board, split_seeds

ap = argparse.ArgumentParser()
ap.add_argument("--n-boards", type=int, default=64)
ap.add_argument("--K", type=int, default=4)
ap.add_argument("--bs", type=int, default=8)
ap.add_argument("--out", default="docs/results/diagnose")
a = ap.parse_args()

torch.manual_seed(0)
np.random.seed(0)
dev = "cuda"
tc, mc_cfg, dc = load_config("configs/base.yaml")  # data defaults are identical in all configs used
seeds = split_seeds(2000, 64, 128, 0)
val = seeds["val"][:a.n_boards]
K = a.K
R = lambda v: round(float(v), 4)  # noqa: E731
safe = lambda n, d: n / d if d else float("nan")  # noqa: E731
NOT = {}  # stage -> reason


def fail(stage, e):
    NOT.setdefault(stage, f"{type(e).__name__}: {e}")
    print(f"[{stage}] FAILED: {NOT[stage]}\n{traceback.format_exc()}", flush=True)


def load_model(run, ckpt):
    cfg = json.loads(Path(run, "config.json").read_text())["model"]
    cfg["pretrained"] = False
    m = Board2CAD(ModelConfig(**cfg)).to(dev)
    m.load_state_dict(torch.load(Path(run, ckpt), map_location=dev))
    return m.eval()


# ---- models ---------------------------------------------------------------------------------
models = {}
for name, run, ck in (("p5_aux16b", "runs/p5_aux16b", "stage1.pt"), ("base", "runs/base", "stage2.pt")):
    try:
        models[name] = load_model(run, ck)
    except Exception as e:  # noqa: BLE001
        fail(f"load_{name}", e)
bb = Backbone(mc_cfg.backbone, True, 0).to(dev).eval()
det = GridDetector().to(dev)
det.load_state_dict(torch.load("runs/b1_rot/detector.pt", map_location=dev))
det.eval()

# ---- accumulators -----------------------------------------------------------------------------
Z = lambda: defaultdict(int)  # noqa: E731
A = {"n_parts": [], "cnt": Z(), "hidden": Z(), "px": defaultdict(list), "per_board": defaultdict(list)}
B11 = {"gt": Z(), "pred": Z(), "tp": Z()}
TOLS_B1, TOLS_B2 = (1, 2, 4, 8), (2, 4, 8, 16)


class Pf:  # precision/recall accumulator over boards for one (tol, ignore_type) setting
    def __init__(self):
        self.tp = self.fp = self.fn = 0
        self.err = []
        self.pk = {"tp": Z(), "pred": Z(), "gt": Z()}
        self.npred = self.ngt = 0

    def add(self, pred, gt, tol, ignore_type):
        if ignore_type:
            pred = Board(pred.width, pred.length, [replace(p, pkg="x") for p in pred.parts])
            gt = Board(gt.width, gt.length, [replace(p, pkg="x") for p in gt.parts])
        pairs = match_parts(pred, gt, tol)
        self.tp += len(pairs)
        self.fp += len(pred.parts) - len(pairs)
        self.fn += len(gt.parts) - len(pairs)
        self.npred += len(pred.parts)
        self.ngt += len(gt.parts)
        for p in pred.parts:
            self.pk["pred"][p.pkg] += 1
        for g in gt.parts:
            self.pk["gt"][g.pkg] += 1
        for i, j in pairs:
            self.pk["tp"][gt.parts[j].pkg] += 1
            self.err.append(float(np.hypot(pred.parts[i].x - gt.parts[j].x, pred.parts[i].y - gt.parts[j].y)))

    def row(self, label):
        p, r = safe(self.tp, self.tp + self.fp), safe(self.tp, self.tp + self.fn)
        f1 = 2 * p * r / (p + r) if p + r else 0.0
        return [label, self.tp, self.fp, self.fn, R(p), R(r), R(f1), R(np.median(self.err)) if self.err else "nan"]


def pf_set(tols):
    return {(t, ig): Pf() for t in tols for ig in (False, True)}


B12, D2 = {}, {}
B12 = pf_set(TOLS_B1)
D2 = {m: pf_set(TOLS_B2) for m in models}
n_pred = {"b1": [], **{m: [] for m in models}}
n_gt = []
hist = {m: Counter() for m in models}
hist_gt = Counter()
ms = {m: Counter() for m in models}  # multiset tp / pred / gt
D1 = {m: dict(tok_n=0, tok_ok=0, eos_n=0, eos_ok=0, eos_early=0, err_mm=[], rot_n=0, rot_ok=0, l1_sum=0.0, l1_n=0,
              xy_l1_sum=0.0, xy_n=0) for m in models}
C = {"gt": Z(), "pred": Z(), "tp": Z(), "obj_tp": 0, "obj_pred": 0, "obj_gt": 0, "model_f1": []}
D3 = {k: {tol: Pf() for tol in TOLS_B2} for k in ("center", "rank_mean")}
D3_l1 = {k: dict(sum=0.0, n=0, xy=0.0, nxy=0) for k in ("center", "rank_mean")}
D3_l1_ig = {k: {tol: Pf() for tol in TOLS_B2} for k in ("center", "rank_mean")}

# prior: mean normalised (x, y) by sort rank over train boards
tr = [generate_board(int(s), dc.gen).canonical() for s in seeds["train"]]
mxr = max(len(b.parts) for b in tr)
S, N = np.zeros((mxr, 2)), np.zeros(mxr)
for b in tr:
    for i, p in enumerate(b.parts):
        S[i] += (p.x / b.width, p.y / b.length)
        N[i] += 1
prior = np.where(N[:, None] > 0, S / np.maximum(N[:, None], 1), 0.5)


def empty_if_none(p, gt):
    return p if p is not None else Board(gt.width, gt.length, [])


# ---- helpers ------------------------------------------------------------------------------------
def b1_detect(batch):
    imgs = batch["images"].flatten(0, 1).float().div(255).to(dev)
    with torch.no_grad(), torch.autocast("cuda", torch.bfloat16):
        _, patches, g = bb(imgs)
        out = det(patches.float(), g)
    return decode_grid(out)


def part_cells(board, cams, vis, k):
    pts = np.array([[p.x, p.y, PACKAGES[p.pkg].z] for p in board.parts])
    uv, _ = cams.project(pts)
    return [(i, uv[k, i]) for i in range(len(board.parts)) if vis[k, i] >= 4]


def stage_A(board, cams, vis):
    A["n_parts"].append(len(board.parts))
    hid = hidden_parts(vis)
    pts = np.array([[p.x, p.y, PACKAGES[p.pkg].z] for p in board.parts])
    _, depth = cams.project(pts)
    c = Counter(p.pkg for p in board.parts)
    for pk in ALL_PACKAGES:
        A["per_board"][pk].append(c[pk])
    for i, p in enumerate(board.parts):
        A["cnt"][p.pkg] += 1
        A["hidden"][p.pkg] += int(hid[i])
        for k in range(cams.K):
            if vis[k, i] >= 4:
                A["px"][p.pkg].append(cams.f * np.sqrt(p.w * p.h) / depth[k, i])


def stage_B11(board, cams, vis, dets):
    for k in range(cams.K):
        gts = part_cells(board, cams, vis, k)
        for i, _ in gts:
            B11["gt"][board.parts[i].pkg] += 1
        for d in dets[k]:
            B11["pred"][d.pkg] += 1
        if not gts or not dets[k]:
            continue
        cost = np.full((len(dets[k]), len(gts)), 1e6)
        for pi, d in enumerate(dets[k]):
            for gi, (i, uv) in enumerate(gts):
                if d.pkg == board.parts[i].pkg and max(abs(int(d.u // PATCH) - int(uv[0] // PATCH)),
                                                       abs(int(d.v // PATCH) - int(uv[1] // PATCH))) <= 1:
                    cost[pi, gi] = np.hypot(d.u - uv[0], d.v - uv[1])
        for pi, gi in zip(*linear_sum_assignment(cost)):
            if cost[pi, gi] < 1e6:
                B11["tp"][board.parts[gts[gi][0]].pkg] += 1


def aux_stage(model, memory, batch):
    """Per-cell object/package precision and recall, same cell targets as Board2CAD._aux_loss."""
    tokens, coords, kind, poses = batch["tokens"], batch["coords"], batch["kind"], batch["poses"]
    B, Kv = poses.shape[:2]
    G, res = model.cfg.pool_grid, batch["images"].shape[-1]
    logit = model.aux_head(memory.reshape(B, Kv, 1 + G * G, -1)[:, :, 1:]).float().reshape(-1, 1 + len(ALL_PACKAGES))
    W, L = coords[:, 1, 0] * 120, coords[:, 1, 1] * 120
    part = kind == 2
    pkg = (tokens - PKG_OFFSET).clamp(0, len(ALL_PACKAGES) - 1)
    pts = torch.stack([coords[..., 0] * W[:, None], coords[..., 1] * L[:, None], model.pkg_z[pkg]], -1)
    uv, z = model.project_points(poses, pts, res, model.cfg.fov_deg)
    ok = part[:, None] & (z > 0) & (uv >= 0).all(-1) & (uv < res).all(-1)
    ij = (uv * G / res).floor().long().clamp(0, G - 1)
    flat = ij[..., 1] * G + ij[..., 0]
    bi, ki, ni = ok.nonzero(as_tuple=True)
    idx = (bi * Kv + ki) * (G * G) + flat[bi, ki, ni]
    obj = torch.zeros(B * Kv * G * G, device=dev, dtype=torch.bool)
    cls = torch.zeros(B * Kv * G * G, dtype=torch.long, device=dev)
    obj[idx] = True
    cls[idx] = pkg[bi, ni]
    pred = logit[:, 0] > 0
    pcls = logit[:, 1:].argmax(-1)
    C["obj_tp"] += int((pred & obj).sum())
    C["obj_pred"] += int(pred.sum())
    C["obj_gt"] += int(obj.sum())
    for ci, pk in enumerate(ALL_PACKAGES):
        g = obj & (cls == ci)
        pp = pred & (pcls == ci)
        C["gt"][pk] += int(g.sum())
        C["pred"][pk] += int(pp.sum())
        C["tp"][pk] += int((g & pp).sum())  # cell is an object of class ci and predicted object of class ci
    C["model_f1"].append(model._aux_loss(memory, batch)[3])


def d1_stage(m, model, memory, batch):
    t, c, r, kd = batch["tokens"], batch["coords"], batch["rot"], batch["kind"]
    logits, cpred, rlog, _ = model.decoder(t, model._shifted_inputs(c, r, kd), memory)
    logits, cpred = logits.float(), cpred.float()
    tgt, pred = t[:, 1:], logits[:, :-1].argmax(-1)
    pk, eos = tgt >= PKG_OFFSET, tgt == EOS
    d = D1[m]
    d["tok_n"] += int(pk.sum())
    d["tok_ok"] += int((pk & (pred == tgt)).sum())
    d["eos_n"] += int(eos.sum())
    d["eos_ok"] += int((eos & (pred == EOS)).sum())
    d["eos_early"] += int((pk & (pred == EOS)).sum())
    part = kd == 2
    W, L = c[:, 1, 0] * 120, c[:, 1, 1] * 120
    dx = (cpred[..., 0] - c[..., 0]) * W[:, None]
    dy = (cpred[..., 1] - c[..., 1]) * L[:, None]
    d["err_mm"] += torch.hypot(dx, dy)[part].tolist()
    d["rot_n"] += int(part.sum())
    d["rot_ok"] += int((rlog.argmax(-1) == r)[part].sum())
    sel = kd > 0  # training l_coord definition (x, y, w, h incl. the board position)
    d["l1_sum"] += float((cpred[sel] - c[sel]).abs().sum())
    d["l1_n"] += int(sel.sum()) * 4
    d["xy_l1_sum"] += float((cpred[part][:, :2] - c[part][:, :2]).abs().sum())
    d["xy_n"] += int(part.sum()) * 2


def dummy(gt, kind):
    xs = []
    for i, g in enumerate(gt.parts):
        if kind == "center":
            nx, ny = 0.5, 0.5
        else:
            nx, ny = prior[min(i, mxr - 1)]
        xs.append(Part(g.pkg, nx * gt.width, ny * gt.length, g.rot, g.w, g.h))
    return Board(gt.width, gt.length, xs)


def d3_stage(gt):
    for kd in D3:
        pb = dummy(gt, kd)
        for tol in TOLS_B2:
            D3[kd][tol].add(pb, gt, tol, False)
            D3_l1_ig[kd][tol].add(pb, gt, tol, True)
        s = sum(abs(p.x - g.x) / gt.width + abs(p.y - g.y) / gt.length for p, g in zip(pb.parts, gt.parts))
        D3_l1[kd]["sum"] += s
        D3_l1[kd]["n"] += 4 * (len(gt.parts) + 1)  # w,h,board position exact (0 error), as in training l_coord
        D3_l1[kd]["xy"] += s
        D3_l1[kd]["nxy"] += 2 * len(gt.parts)


# ---- main loop ------------------------------------------------------------------------------------
t0 = time.time()
for s in range(0, len(val), a.bs):
    batch = make_batch(val[s:s + a.bs], dc, K, dev, salt=12345, train=False)
    imgs, poses = batch["images"].to(dev), batch["poses"]
    try:
        dets_all = b1_detect(batch)
    except Exception as e:  # noqa: BLE001
        fail("B1", e)
        dets_all = None
    memories = {}
    for m, model in models.items():
        try:
            with torch.no_grad(), torch.autocast("cuda", torch.bfloat16):
                memories[m] = model.encode(imgs, poses)
                if m == "p5_aux16b" and "C" not in NOT:
                    try:
                        aux_stage(model, memories[m], batch)
                    except Exception as e:  # noqa: BLE001
                        fail("C", e)
                if f"D1_{m}" not in NOT:
                    try:
                        d1_stage(m, model, memories[m], batch)
                    except Exception as e:  # noqa: BLE001
                        fail(f"D1_{m}", e)
                if f"D2_{m}" not in NOT:
                    try:
                        gens = model.generate(imgs, poses)
                    except Exception as e:  # noqa: BLE001
                        fail(f"D2_{m}", e)
                        gens = None
        except Exception as e:  # noqa: BLE001
            fail(f"D1_{m}", e)
            continue
        if f"D2_{m}" not in NOT:
            for gt, pred in zip(batch["boards"], gens):
                pred = empty_if_none(pred, gt)
                n_pred[m].append(len(pred.parts))
                for (t_, ig), acc in D2[m].items():
                    acc.add(pred, gt, t_, ig)
                cp, cg = Counter(p.pkg for p in pred.parts), Counter(p.pkg for p in gt.parts)
                hist[m].update(cp)
                ms[m]["tp"] += sum(min(cp[k], cg[k]) for k in cg)
                ms[m]["pred"] += len(pred.parts)
                ms[m]["gt"] += len(gt.parts)
    for bi, (board, cams, vis) in enumerate(zip(batch["boards"], batch["cams"], batch["vis"])):
        vis = vis.cpu().numpy()
        stage_A(board, cams, vis)
        n_gt.append(len(board.parts))
        hist_gt.update(p.pkg for p in board.parts)
        d3_stage(board)
        if dets_all is not None:
            dets = dets_all[bi * K:(bi + 1) * K]
            stage_B11(board, cams, vis, dets)
            pred = detections_to_board(dets, cams, board.width, board.length)
            n_pred["b1"].append(len(pred.parts))
            for (t_, ig), acc in B12.items():
                acc.add(pred, board, t_, ig)
    print(f"{s + len(batch['boards'])}/{len(val)} boards {time.time() - t0:.0f}s", flush=True)

# ---- tables ---------------------------------------------------------------------------------------
stages = {}


def stage(key, desc, tables):
    stages[key] = {"desc": desc, "tables": tables}


def tbl(name, headers, rows):
    return {"name": name, "headers": headers, "rows": rows}


def prf_pkg(tp, pred, gt, label_pred="pred"):
    rows = []
    for pk in ALL_PACKAGES:
        p, r = safe(tp[pk], pred[pk]), safe(tp[pk], gt[pk])
        rows.append([pk, gt[pk], pred[pk], tp[pk], R(p), R(r)])
    p, r = safe(sum(tp.values()), sum(pred.values())), safe(sum(tp.values()), sum(gt.values()))
    rows.append(["ALL", sum(gt.values()), sum(pred.values()), sum(tp.values()), R(p), R(r)])
    return rows


# A
npart = np.array(A["n_parts"])
rows = []
for pk in ALL_PACKAGES:
    pb = A["per_board"][pk]
    rows.append([pk, A["cnt"][pk], R(np.mean(pb)), int(np.min(pb)), int(np.max(pb)),
                 R(safe(A["hidden"][pk], A["cnt"][pk])), R(np.median(A["px"][pk])) if A["px"][pk] else "nan"])
rows.append(["ALL", int(npart.sum()), R(npart.mean()), int(npart.min()), int(npart.max()),
             R(safe(sum(A["hidden"].values()), npart.sum())),
             R(np.median(sum(A["px"].values(), [])))])
stage("A", f"GT parts on {len(npart)} val boards (K={K}); hidden = invisible (<4 px) in all K views (as hidden_recall); "
      "px = median over visible (view, part) of f*sqrt(w*h)/depth.",
      [tbl("A", ["pkg", "count", "mean_per_board", "min_per_board", "max_per_board", "hidden_frac", "median_px_size"], rows)])

# B1.1
if "B1" in NOT:
    stages["B1.1"] = {"desc": f"not measured: {NOT['B1']}", "tables": []}
else:
    rows = prf_pkg(B11["tp"], B11["pred"], B11["gt"])
    stage("B1.1", "Per-view detector output before lift/merge vs GT parts visible (>=4 px) in that view; "
          "hit = same pkg and within 1 grid cell (14 px), Hungarian; counts summed over views.",
          [tbl("B1.1", ["pkg", "gt", "pred", "tp", "precision", "recall"], rows)])

# B1.2
if "B1" in NOT:
    stages["B1.2"] = {"desc": f"not measured: {NOT['B1']}", "tables": []}
else:
    rows = [B12[(t, ig)].row(f"tol {t} mm{' type-ignored' if ig else ''}") for ig in (False, True) for t in TOLS_B1]
    acc = B12[(2, False)]
    pk_rows = [[pk, acc.pk["gt"][pk], acc.pk["pred"][pk], acc.pk["tp"][pk], R(safe(acc.pk["tp"][pk], acc.pk["pred"][pk])),
                R(safe(acc.pk["tp"][pk], acc.pk["gt"][pk]))] for pk in ALL_PACKAGES]
    stage("B1.2", "Final merged B1 board vs GT, Hungarian on type+centre; centre error = median over matched parts; "
          "per-pkg table at 2 mm.",
          [tbl("B1.2 tolerance sweep", ["setting", "tp", "fp", "fn", "precision", "recall", "f1", "median_center_err_mm"], rows),
           tbl("B1.2 per pkg @2mm", ["pkg", "gt", "pred", "tp", "precision", "recall"], pk_rows),
           tbl("B1.2 count per board", ["", "mean"], [["predicted", R(np.mean(n_pred["b1"]))], ["GT", R(np.mean(n_gt))]])])

# C
if "p5_aux16b" not in models or "C" in NOT:
    stages["C"] = {"desc": f"not measured: {NOT.get('C', NOT.get('load_p5_aux16b'))}", "tables": []}
else:
    rows = prf_pkg(C["tp"], C["pred"], C["gt"])
    p, r = safe(C["obj_tp"], C["obj_pred"]), safe(C["obj_tp"], C["obj_gt"])
    stage("C", "p5_aux16b aux head per (view, 16x16 cell): pred cell = obj logit>0 with argmax class; "
          "tp = GT cell of class c predicted as object of class c; objectness-only row ignores class.",
          [tbl("C per pkg", ["pkg", "gt_cells", "pred_cells", "tp", "precision", "recall"], rows),
           tbl("C objectness", ["metric", "value"],
               [["precision", R(p)], ["recall", R(r)], ["f1", R(2 * p * r / (p + r) if p + r else 0)],
                ["f1 via model._aux_loss (mean of batches)", R(np.mean(C["model_f1"]))]])])

# D1
rows = []
for m in models:
    d = D1[m]
    if f"D1_{m}" in NOT:
        rows.append([m, f"not measured: {NOT[f'D1_{m}']}"] + [""] * 9)
        continue
    e = np.array(d["err_mm"])
    rows.append([m, R(safe(d["tok_ok"], d["tok_n"])), d["tok_n"], d["eos_ok"], d["eos_n"], d["eos_early"],
                 R(e.mean()), R(np.median(e)), R(safe(d["rot_ok"], d["rot_n"])),
                 R(safe(d["xy_l1_sum"], d["xy_n"])), R(safe(d["l1_sum"], d["l1_n"]))])
for m in ("p5_aux16b", "base"):
    if m not in models:
        rows.append([m, f"not measured: {NOT.get('load_' + m)}"] + [""] * 9)
stage("D1", "Teacher-forced decoder on val: next-token accuracy on package positions (unconstrained argmax), "
      "EOS positions predicted right, early-EOS errors, x/y error in mm over part positions, rotation accuracy, "
      "normalised xy L1 and the training l_coord-style L1 (x,y,w,h incl. board position).",
      [tbl("D1", ["model", "pkg_token_acc", "pkg_positions", "eos_correct", "eos_positions", "early_eos_wrong",
                  "xy_err_mm_mean", "xy_err_mm_median", "rot_acc", "xy_l1_norm", "l1_train_def"], rows)])

# D2
d2_tables = []
for m in models:
    if f"D2_{m}" in NOT:
        d2_tables.append(tbl(f"D2 {m}", ["status"], [[f"not measured: {NOT[f'D2_{m}']}"]]))
        continue
    rows = [D2[m][(t, ig)].row(f"tol {t} mm{' type-ignored' if ig else ''}") for ig in (False, True) for t in TOLS_B2]
    mp, mr = safe(ms[m]["tp"], ms[m]["pred"]), safe(ms[m]["tp"], ms[m]["gt"])
    rows.append(["type multiset (no distance)", ms[m]["tp"], ms[m]["pred"] - ms[m]["tp"], ms[m]["gt"] - ms[m]["tp"],
                 R(mp), R(mr), R(2 * mp * mr / (mp + mr) if mp + mr else 0), "n/a"])
    d2_tables.append(tbl(f"D2 {m} free-running", ["setting", "tp", "fp", "fn", "precision", "recall", "f1",
                                                  "median_center_err_mm"], rows))
    d2_tables.append(tbl(f"D2 {m} count and type histogram", ["pkg", "gt_total", "pred_total"],
                         [[pk, hist_gt[pk], hist[m][pk]] for pk in ALL_PACKAGES]
                         + [["ALL", sum(hist_gt.values()), sum(hist[m].values())],
                            ["mean parts/board", R(np.mean(n_gt)), R(np.mean(n_pred[m]))]]))
for m in ("p5_aux16b", "base"):
    if m not in models:
        d2_tables.append(tbl(f"D2 {m}", ["status"], [[f"not measured: {NOT.get('load_' + m)}"]]))
stage("D2", "Free-running greedy generate vs GT; type-ignored rows treat all pkgs as one type; "
      "multiset row matches on type only (no distance); histograms are totals over all boards.", d2_tables)

# D3
rows = []
for kd, lab in (("center", "GT types, centre = board centre"), ("rank_mean", "GT types, centre = train mean per sort rank")):
    for ig, acc_d in ((False, D3[kd]), (True, D3_l1_ig[kd])):
        for tol in TOLS_B2:
            r_ = acc_d[tol].row("")
            rows.append([lab + (" (type-ignored)" if ig else ""), tol, r_[1], r_[2], r_[3], r_[4], r_[5], r_[6]])
l1rows = [[lab, R(D3_l1[kd]["xy"] / D3_l1[kd]["nxy"]), R(D3_l1[kd]["sum"] / D3_l1[kd]["n"])]
          for kd, lab in (("center", "board centre"), ("rank_mean", "train mean per rank"))]
l1rows.append(["train log (docs: coord L1)", "n/a", 0.078])
for m in models:
    if f"D1_{m}" not in NOT:
        l1rows.append([f"{m} teacher-forced (D1)", R(safe(D1[m]["xy_l1_sum"], D1[m]["xy_n"])),
                       R(safe(D1[m]["l1_sum"], D1[m]["l1_n"]))])
stage("D3", "Dummy predictors with GT package list and wrong-by-construction centres: F1 at tol 2/4/8/16 mm and "
      "coord L1 (normalised) vs the models' D1 numbers; the 0.078 row is the figure quoted in CLAUDE.md, not measured here.",
      [tbl("D3 F1 by tolerance", ["predictor", "tol_mm", "tp", "fp", "fn", "precision", "recall", "f1"], rows),
       tbl("D3 coord L1", ["predictor", "xy_l1_norm", "l1_train_def"], l1rows)])

# ---- write ------------------------------------------------------------------------------------------
out = Path(a.out)
out.mkdir(parents=True, exist_ok=True)
res = {"meta": {"n_boards": len(val), "K": K, "salt": 12345, "seed": 0, "val_seeds": [int(x) for x in val],
                "models_loaded": list(models), "not_measured": NOT, "runtime_s": R(time.time() - t0)},
       "stages": stages}
(out / "diagnose.json").write_text(json.dumps(res, indent=1))
md = [f"# Stage diagnosis ({len(val)} val boards, K={K}, salt 12345)\n"]
for key, st in stages.items():
    md.append(f"## {key}\n\n{st['desc']}\n")
    for t in st["tables"]:
        md.append(f"**{t['name']}**\n")
        md.append("| " + " | ".join(t["headers"]) + " |")
        md.append("|" + "---|" * len(t["headers"]))
        md += ["| " + " | ".join(str(c) for c in r) + " |" for r in t["rows"]]
        md.append("")
(out / "REPORT.md").write_text("\n".join(md))
print(f"done {time.time() - t0:.0f}s, not measured: {NOT}")
