"""Offline statistical checker for benchmark tables, paired cluster bootstrap intervals,
mixed-source T4 stratification, and the 149-item T3 prompt-range sensitivity table."""
from pathlib import Path
import os, csv, collections, math, json

if not __debug__:
    raise RuntimeError("Run recheck_results.py without -O or PYTHONOPTIMIZE")

for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[k] = "1"
import numpy as np

R = Path(__file__).resolve().parent / "results"
E = R / "evidence"
CAL = R / "calibrated"


def rows(p: Path):
    with p.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def eq(a, b, tol=1e-7):
    assert math.isclose(float(a), float(b), rel_tol=0, abs_tol=tol), f"{a} != {b}"


def paired_cluster_ci(diff_vec: np.ndarray, groups: np.ndarray, seed: int, n_boot: int = 10000):
    gi, ii = np.unique(groups, return_inverse=True)
    sr, nr = np.bincount(ii, weights=diff_vec), np.bincount(ii)
    js = np.random.default_rng(seed).integers(len(gi), size=(n_boot, len(gi)))
    q = np.quantile(sr[js].sum(1) / nr[js].sum(1), [0.025, 0.975])
    return float(q[0]), float(q[1])


def _cascade_paired(anc, key):
    if key == ("t4", "b210"):
        sp = anc["b210_t4_spread"]
        sel = np.zeros(len(sp), dtype=bool)
        sel[np.argsort(-sp)[: len(sp) // 2]] = True
        with np.load(E / "T4_scores.npz") as zt4:
            m1, m2 = zt4["current1_metric"][:, :2, 0], zt4["current2_metric"][:, :2, 0]
    else:
        pref = "arch_t3" if key[1] == "archive" else "b210_t3"
        s_anc, m1, m2 = anc[f"{pref}_anc_snr"], anc[f"{pref}_m1"], anc[f"{pref}_m2"]
        sel = np.zeros(len(s_anc), dtype=bool)
        sel[np.argsort(s_anc)[: len(s_anc) // 2]] = True
    return 0.5 * (np.where(sel, m1[:, 1], m1[:, 0]).mean() + np.where(sel, m2[:, 1], m2[:, 0]).mean())


def _verify_calibrated_row(r, npz_p: Path, is_t4: bool, sign: float) -> int:
    mode = r["口径标识"]
    with np.load(npz_p, allow_pickle=False) as z:
        eq(len(z["frame_group"]), r["样本数"])
        eq(len(np.unique(z["frame_group"])), r["分组数"])
        k0, k1 = ("r0", "r1") if is_t4 else ("e0", "e1")
        e0, e1, ug, thg = z[f"{k0}_grpo"], z[f"{k1}_grpo"], z["util_grpo"], z["dev_th_grpo"]
        e0_l, e1_l, ul, thl = z[f"{k0}_sft"], z[f"{k1}_sft"], z["util_sft"], z["dev_th_sft"]
        n = e0.shape[1]
        half = n // 2
        score, act, sft, rnd_l, casc_l = [], [], [], [], []
        for j in range(2):
            if mode == "exact50":
                ord_g = np.lexsort((np.arange(n), -ug[j]))
                ord_l = np.lexsort((np.arange(n), -ul[j]))
                ord_c = np.lexsort((np.arange(n), -z["spread7"] if is_t4 else z["snr0_grpo"][j]))
                vm, vl, vc = e0[j].copy(), e0_l[j].copy(), e0[j].copy()
                vm[ord_g[:half]] = e1[j, ord_g[:half]]
                vl[ord_l[:half]] = e1_l[j, ord_l[:half]]
                vc[ord_c[:half]] = e1[j, ord_c[:half]]
                score.append(float(vm.mean())); act.append(float(half))
                sft.append(float(vl.mean())); casc_l.append(float(vc.mean()))
                rnd_l.append(float(0.5 * (e0[j].mean() + e1[j].mean())))
            else:
                cg, cl = ug[j] > thg[j], ul[j] > thl[j]
                q_op = float(cg.mean())
                score.append(float(np.where(cg, e1[j], e0[j]).mean()))
                act.append(float(np.count_nonzero(cg)))
                sft.append(float(np.where(cl, e1_l[j], e0_l[j]).mean()))
                rnd_l.append(float((1.0 - q_op) * e0[j].mean() + q_op * e1[j].mean()))
            eq(score[-1], r[("主实验", "复验")[j]])

        p0 = float(e0.mean())
        for val, col in ((p0, "仅首轮"), (np.mean(rnd_l), "等量随机"), (np.mean(sft), "监督策略"),
                         (np.mean(score), "RadioThink"), (np.mean(act), "平均复看数"), (np.mean(act) / n, "平均复看比例"),
                         (sign * (np.mean(score) - p0), "相对首轮改善"), (sign * (np.mean(score) - np.mean(rnd_l)), "相对等量随机改善")):
            eq(val, r[col])
        if mode == "exact50":
            eq(np.mean(casc_l), r["不确定度级联"])
        return 2 * n


def _verify_paired_row(r, anc, t: str, gid: str, sign: float) -> int:
    mode = r["口径标识"]
    seeds = (4103, 4407) if t == "t3" else (4231, 4537)
    with np.load(R / "runs" / t / "paired" / f"{gid}_paired.npz", allow_pickle=False) as z:
        assert "target" not in z.files
        n = len(z["group"])
        eq(n, r["样本数"])
        score, act, sft = [], [], []
        for j, seed in enumerate(seeds):
            k = f"{t}_grpo{seed}_{mode}"
            m = z[k + "_metric"][:, 0]
            assert np.isfinite(m).all()
            score.append(m.mean(dtype="f8"))
            act.append(np.count_nonzero(z[k + "_act"]))
            sft.append(z[f"{t}_lora{seed}_{mode}_metric"][:, 0].mean(dtype="f8"))
            eq(score[-1], r[("主实验", "复验")[j]])
        for val, col in ((np.mean(score), "RadioThink"), (np.mean(act), "平均复看数"), (np.mean(sft), "监督策略"),
                         (np.mean(act) / n, "平均复看比例"), (sign * (np.mean(score) - float(r["仅首轮"])), "相对首轮改善"),
                         (sign * (np.mean(score) - float(r["等量随机"])), "相对等量随机改善")):
            eq(val, r[col])
        if mode == "exact50":
            eq(_cascade_paired(anc, (t, gid)), r["不确定度级联"])
        return 2 * n


def check_primary_calibrated():
    main = rows(R / "01_主结果.csv")
    assert len(main) == 12
    anc = np.load(CAL / "cascade_anchors.npz")
    cal_map = {
        ("t3", "virtual_sdr"): (CAL / "virtual_sdr_t3_parameter_val.npz", False),
        ("t4", "archival_sc"): (CAL / "archival_t4_subband_val.npz", True),
        ("t4", "virtual_sdr"): (CAL / "virtual_sdr_t4_subband_val.npz", True),
    }
    records = 0
    for r in main:
        t, gid = r["任务"].lower(), r["集合标识"]
        sign = 1.0 if t == "t4" else -1.0
        records += (
            _verify_calibrated_row(r, *cal_map[(t, gid)], sign)
            if (t, gid) in cal_map
            else _verify_paired_row(r, anc, t, gid, sign)
        )

    idx_rows = rows(CAL / "archival_t4_row_index.csv")
    with np.load(CAL / "archival_t4_subband_val.npz", allow_pickle=False) as z4:
        g4 = z4["frame_group"]
        targets = z4["targets"]
        assert targets.shape == (1200, 3)
        assert len(idx_rows) == len(g4) == 1200
        n_rml = sum(x["reference_origin"] == "radioml_derived" for x in idx_rows)
        n_gen = sum(x["reference_origin"] == "rrc_generated" for x in idx_rows)
        assert (n_rml, n_gen) == (74, 1126)
        for i, x in enumerate(idx_rows):
            assert int(x["row_id"]) == i and int(x["group_id"]) == int(g4[i])
            expected = "radioml_derived" if g4[i] < 400000 else "rrc_generated"
            assert x["reference_origin"] == expected, f"Wrong origin at mixed T4 row {i}"
            assert int(x["transform_seed"]) == 2026122355
            for field, value in zip(("fc_norm", "bw_norm", "fs_hz"), targets[i]):
                eq(x[field], value)
    sub = np.sort(np.random.default_rng(2026122302).choice(1200, 150, replace=False))
    with np.load(CAL / "fair_7cand_per_item.npz", allow_pickle=False) as fair:
        np.testing.assert_array_equal(g4[sub], fair["archival_g4"])
        assert int((g4[sub] < 400000).sum()) == 8
    print("PASS [Table 3 & Fig. 7] 12 primary rows (74 RadioML + 1,126 generated T4 index verified),", records, "window scores")


def check_fair_7cand_llms():
    tbl = rows(R / "02_同题对照.csv")
    assert len(tbl) == 34
    z = np.load(CAL / "fair_7cand_per_item.npz")
    field_specs = (("Err", 3, 0, 1.0), ("Sym", 3, 1, 1.0), ("SNR", 3, 2, 1.0), ("Roll", 3, 3, 1.0),
                   ("CFO_1e3", 3, 4, 1e3), ("Hit_pct", 3, 5, 100.0), ("Corr", 4, 0, 1.0),
                   ("Corr64", 4, 1, 1.0), ("BW", 4, 3, 1.0), ("FC_kHz", 4, 4, 1.0))
    checked_cells = 0
    for r in tbl:
        scope = "archival" if r["测试集"] == "单载波归档集" else "b210"
        mk = r["模型标识"]
        assert int(r["解析失败"]) == 0
        mats = {3: z[f"{scope}_t3_{mk}"], 4: z[f"{scope}_t4_{mk}"]}
        means = {3: np.nanmean(mats[3], axis=0), 4: np.nanmean(mats[4], axis=0)}
        for col, tid, idx, scale in field_specs:
            eq(means[tid][idx] * scale, r[col])
        checked_cells += len(field_specs)
        if mk != "radiothink_active":
            s3, s4 = (20261223, 20261223) if mk == "radiothink_0pct" else (202603, 202604)
            lo3, hi3 = paired_cluster_ci(mats[3][:, 0] - z[f"{scope}_t3_radiothink_active"][:, 0], z[f"{scope}_g3"], s3)
            lo4, hi4 = paired_cluster_ci(z[f"{scope}_t4_radiothink_active"][:, 0] - mats[4][:, 0], z[f"{scope}_g4"], s4)
            for v, col in ((lo3, "T3优势区间下限"), (hi3, "T3优势区间上限"), (lo4, "T4优势区间下限"), (hi4, "T4优势区间上限")):
                eq(v, r[col])
            checked_cells += 4

    sens = rows(R / "tables/12_T3越界题149题敏感性.csv")
    methods = {r["模型标识"] for r in tbl if r["测试集"] == "单载波归档集"}
    assert len(sens) == len(methods) == 17
    assert {sr["模型标识"] for sr in sens} == methods
    keep = z["archival_y3"][:, 0] <= 0.45
    assert keep.shape == (150,) and int(keep.sum()) == 149
    panel_path = CAL / "fair_7cand_raw/archival_fair_panel.jsonl"
    items = [json.loads(line) for line in panel_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    t3_items = [item for item in items if item["task"] == "T3A"]
    assert len(t3_items) == len(keep)
    assert t3_items[int(np.flatnonzero(~keep)[0])]["qid"] == "T3A_2053"
    eq(z["archival_y3"][~keep, 0].item(), 0.50)
    act149 = z["archival_t3_radiothink_active"][keep, 0]
    g3_149 = z["archival_g3"][keep]
    for sr in sens:
        mk = sr["模型标识"]
        m_all = z[f"archival_t3_{mk}"]
        eq(m_all[:, 0].mean(), sr["Err_150"])
        eq(m_all[keep, 0].mean(), sr["Err_149"])
        eq(m_all[:, 5].mean() * 100.0, sr["Hit_150_pct"])
        eq(m_all[keep, 5].mean() * 100.0, sr["Hit_149_pct"])
        checked_cells += 4
        if mk != "radiothink_active":
            sd = 20261223 if mk == "radiothink_0pct" else 202603
            diff149 = m_all[keep, 0] - act149
            eq(diff149.mean(), sr["T3_149优势均值"])
            lo, hi = paired_cluster_ci(diff149, g3_149, sd)
            eq(lo, sr["T3_149优势下限"])
            eq(hi, sr["T3_149优势上限"])
            checked_cells += 3
        else:
            assert all(sr[h] == "" for h in ("T3_149优势均值", "T3_149优势下限", "T3_149优势上限"))
    print("PASS [Table 4, Table S3 & 149-Item Check] 17-row benchmark & 149-item sensitivity verified,", checked_cells, "cells")


def check_ablation():
    ab = rows(next((R / "tables").glob("01_*.csv")))
    assert len(ab) == 486
    for r in ab:
        a = [float(r[k]) for k in ("种子一分数", "种子二分数") if r[k]]
        if a:
            eq(sum(a) / len(a), r["主指标均值"])
    retrain = rows(R / "03_支路消融.csv")
    for r in retrain:
        t = r["任务"]
        for k, field in (("train_control", "完整"), ("train_" + r["键"], "去掉后重训")):
            item, = [s for s in ab if s["任务"] == t and s["测试集"] == "b210" and s["口径"] == "exact50" and s["键"] == k]
            eq(item["主指标均值"], r[field])
    print("PASS [Tables 5-6 & S6-S7] 486 ablation entries and", len(retrain), "dual-seed retraining comparisons")


def check_b210():
    calls = rows(E / "calls.csv")
    assert len(calls) == 1440
    paired = rows(R / "05_B210配对检验.csv")
    nrows = 0
    for t, seeds in (("T3", (4103, 4407)), ("T4", (4231, 4537))):
        with np.load(E / (t + "_scores.npz"), allow_pickle=False) as z:
            clusters, gi = np.unique(z["group"], return_inverse=True)
            m, n = len(clusters), len(gi)
            ar, s = np.arange(n), (1 if t == "T4" else -1)
            assert n == 360 and m == (24 if t == "T4" else 25)
            boot = np.random.default_rng(20261220 + int(t[-1])).multinomial(m, [1 / m] * m, size=10000)
            draws = np.concatenate([np.ones((1, m), int), np.ones((m, m), int) - np.eye(m, dtype=int), boot], axis=0)
            w = draws[:, gi].astype("int16")
            den, half = w.sum(1), (w.sum(1) // 2)[:, None]
            v = collections.defaultdict(list)
            for j, seed in enumerate(seeds):
                key = f"current{j + 1}"
                y = z[key + "_metric"][:, :, 0]
                assert np.isfinite(y).all()
                v["首轮"].append((w @ y[:, 0]) / den)
                for a, pol in enumerate(("SFT", "GRPO")):
                    q = z[key + "_scores"][:, a, :]
                    high, action = q.max(1), q.argmax(1) + 1
                    order = np.lexsort((np.random.default_rng(5731).random(n), -high))
                    best = y[ar, action]
                    delta = best - y[:, 0]
                    ow = w[:, order]
                    cw = ow.cumsum(1, dtype=np.int16)
                    pick = np.minimum(ow, (half - (cw - ow)).clip(min=0)).astype("int16")
                    assert np.all(pick.sum(1) == half[:, 0])
                    call = high > z[key + "_threshold"][a]
                    v[pol + "半数"].append((w @ y[:, 0] + pick @ delta[order]) / den)
                    v[pol + "阈值"].append((w @ np.where(call, best, y[:, 0])) / den)
                    if pol != "GRPO":
                        continue
                    v["全量"].append((w @ best) / den)
                    for b, action_counts in (("半数", pick), ("阈值", ow * call[order])):
                        rnd = (w @ y[:, 0]) / den
                        for i in range(1, y.shape[1]):
                            count = action_counts[:, action[order] == i].sum(1)
                            rnd += count / den * ((w @ (y[:, i] - y[:, 0])) / den)
                        v["随机" + b].append(rnd)
                    ranks = np.argsort(order) + 1
                    real = sorted([k for k in calls if k["任务"] == t and int(k["初始种子"]) == seed], key=lambda k: int(k["窗口"]))
                    assert len(real) == n
                    for i, row in enumerate(real):
                        idx = action[i] if ranks[i] <= 180 else 0
                        for val, col in ((i, "窗口"), (ranks[i], "排名"), (z["group"][i], "帧"), (idx, "半数动作"),
                                         (y[i, idx], "半数得分"), (action[i] if call[i] else 0, "阈值动作"),
                                         (y[i, 0], "首轮"), (high[i], "复看优先级"), (s * delta[i] if idx else 0, "实际改善")):
                            eq(val, row[col])
            avg_d = {k: np.mean(vv, axis=0) for k, vv in v.items()}
            checks = lambda b: [(f"GRPO{b}", f"随机{b}"), (f"GRPO{b}", "首轮"), (f"GRPO{b}", f"SFT{b}"), (f"GRPO{b}", "全量"), (f"SFT{b}", "首轮")]
            for b in ("半数", "阈值"):
                expected = [r for r in paired if r["口径"] == b and r["任务"] == t]
                assert len(expected) == 5
                for r, (a, c) in zip(expected, checks(b)):
                    gain = s * (avg_d[a] - avg_d[c])
                    lo, hi = np.quantile(gain[m + 1 :], [0.025, 0.975])
                    for val, col in ((gain[0], "改善"), (avg_d[a][0], "方案"), (avg_d[c][0], "对照"), (lo, "下限"),
                                     (hi, "上限"), (gain[1 : m + 1].min(), "去一帧最小"), (gain[1 : m + 1].max(), "去一帧最大")):
                        eq(val, r[col])
                    nrows += 1
    assert nrows == len(paired) == 20
    print("PASS [Table S8] 1,440 live USRP B210 decisions and 20 paired tests with 10,000 frame resamples")


def check_supplement_boundary_and_coarse():
    bnd = rows(R / "S1_边界压力测试.csv")
    assert len(bnd) == 12
    for r in bnd:
        t, mode, group = r["任务"].lower(), r["口径标识"], r["集合标识"]
        seeds = (4103, 4407) if t == "t3" else (4231, 4537)
        with np.load(R / "runs" / t / "paired" / (group + "_paired.npz"), allow_pickle=False) as z:
            eq(np.mean([z[f"{t}_grpo{s}_{mode}_metric"][:, 0].mean(dtype="f8") for s in seeds]), r["RadioThink"])

    items = rows(R / "comparison/paired_external.csv")
    table = rows(R / "comparison/external_summary.csv")
    groups = collections.defaultdict(lambda: collections.defaultdict(list))
    for r in items:
        groups[(r["panel"], r["task"], r["family"])][r["seed"]].append(r)
    assert len(groups) == len(table) == 62 and len(items) == 7300
    aliases = json.loads((E / "aliases.json").read_text(encoding="utf-8-sig"))
    sel = rows(R / "S4_粗锚点敏感性对照.csv")
    assert len(sel) == 24
    for r in sel:
        split = "b210" if r["测试集"] == "B210 实测" else "archive"
        c, = [z for z in table if z["panel"] == split and z["task"] == r["任务"] and aliases.get(z["family"]) == r["系统"]]
        eq(c["n"], r["题数"]); eq(c["m1"], r["主指标值"])
    print("PASS [Tables S1 & S4-S5] OOD boundary stress cohorts and 7,300-entry 18-model coarse-anchor sensitivity audit")


if __name__ == "__main__":
    check_primary_calibrated()
    check_fair_7cand_llms()
    check_ablation()
    check_b210()
    check_supplement_boundary_and_coarse()
