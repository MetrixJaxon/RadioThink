"""D0: Metadata-shortcut & encoder-dependence diagnostics on the existing v2 RadioBridge/RadioThink checkpoints.

Runs on one node with 4 GPUs (py311 runtime). Produces RUN/d0_diag/d0_diagnosis.json.
  1. Metadata counterfactuals on archival + B210 coexistence (T5) and hierarchy (T1) panels.
  2. Turn-1 / Turn-2 sub-band predictions on archival + B210 bridge panels, plus model-steered refinement.
  3. Frozen-encoder linear probes with original vs neutralized metadata conditioning.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

V2 = Path("./workspace_data/RadioThink_Full_v1/fovea_grpo_v2_20261213T013000Z")
B210 = Path("./workspace_data/RadioThink_Full_v1/usrp_b210_ota_20261215")
sys.path.insert(0, str(V2 / "src"))

from fovea_v2_config import (  # noqa: E402
    ADJUDICATION_STATES, FAMILY_NAMES, FROZEN_FULL_ENCODER_PT, ORDER_BINS, SCHEME_NAMES,
    apply_group_derotation_filter, phys_bin_idx_to_value, phys_probs256_to_expectation,
)

T5_BODY = "Adjudicate physical identifiability and coexistence state of this RF observation."
T1_BODY = "Deconstruct 3-level modulation hierarchy (Scheme -> Family -> Order) with low-SNR identifiability deferral."
TB_BODY = "Estimate off-center carrier offset fc_norm and occupied bandwidth bw_norm, and trigger deterministic DSP recovery."


def fmt(fs, fsk, clen, rms, body):
    fs_s = f"{float(fs) / 1e6:.4f}MHz" if (int(fsk) and float(fs) > 0) else "UNKNOWN"
    return f"[PHY] fs={fs_s}; clk={int(fsk)}; N={int(clen)}; rms={float(rms):.4f}\n[TASK] {body}"


def worker(gid, adapters, cmd_q, res_q):
    from f1_train_neural_fovea_v2_sft_20gpu import RadioThinkFoveaV2LLM
    torch.cuda.set_device(gid)
    dev = torch.device(f"cuda:{gid}")
    model = RadioThinkFoveaV2LLM(encoder_pt=FROZEN_FULL_ENCODER_PT, device=dev, lora_r=32, lora_alpha=64.0)
    sds = {k: torch.load(str(v), map_location="cpu", weights_only=True) for k, v in adapters.items()}
    cur = None
    model.eval()
    res_q.put(("READY",))
    while True:
        job = cmd_q.get()
        if job is None:
            res_q.put(("BYE",))
            return
        kind = job[0]
        if kind == "GEN":
            _, tag, iq, cond, prompts, bs = job
            if cur != tag:
                model.load_trainable_state_dict(sds[tag])
                cur = tag
            out = []
            for i in range(0, len(prompts), bs):
                j = min(len(prompts), i + bs)
                it = torch.from_numpy(np.asarray(iq[i:j], np.float32)).to(dev)
                ct = torch.from_numpy(np.asarray(cond[i:j], np.float32)).to(dev)
                fd, fc, t1d, t1c, ac = model.generate_foveated_closed_loop(it, ct, prompts[i:j], return_turn1_caps=True)
                for a, b, c, d, e in zip(fd, fc, t1d, t1c, ac):
                    out.append((a, [(int(x), np.asarray(y, np.float32)) for x, y in b], c, [(int(x), np.asarray(y, np.float32)) for x, y in d], e))
            res_q.put(("OK", out))
        elif kind == "FEAT":
            _, iq, cond, bs = job
            feats = []
            with torch.no_grad():
                for i in range(0, len(iq), bs):
                    j = min(len(iq), i + bs)
                    it = torch.from_numpy(np.asarray(iq[i:j], np.float32)).to(dev)
                    ct = torch.from_numpy(np.asarray(cond[i:j], np.float32)).to(dev)
                    eo = model.encoder.encode_full(it, ct[:, 0], ct[:, 1] > 0.5, return_layers=(12,), burst_len=ct[:, 2],
                                                   log10_rms_override=torch.log10(torch.clamp(ct[:, 3], min=1e-5)))
                    h = eo["layers"][12]
                    feats.append(torch.cat([h.mean(1), h.std(1)], -1).float().cpu().numpy())
            res_q.put(("OK", np.concatenate(feats, 0)))


class Pool:
    def __init__(self, adapters, n=4):
        import torch.multiprocessing as mp
        ctx = mp.get_context("spawn")
        self.n = n
        self.cq = [ctx.Queue() for _ in range(n)]
        self.rq = [ctx.Queue() for _ in range(n)]
        self.ps = [ctx.Process(target=worker, args=(g, adapters, self.cq[g], self.rq[g])) for g in range(n)]
        for p in self.ps:
            p.start()
        for g in range(n):
            assert self.rq[g].get()[0] == "READY"

    def _split(self, N):
        return [((N * g) // self.n, (N * (g + 1)) // self.n) for g in range(self.n)]

    def gen(self, tag, iq, cond, prompts, bs=64):
        sp = self._split(len(prompts))
        for g, (lo, hi) in enumerate(sp):
            self.cq[g].put(("GEN", tag, np.ascontiguousarray(iq[lo:hi]), np.ascontiguousarray(cond[lo:hi]), prompts[lo:hi], bs))
        out = []
        for g in range(self.n):
            st, o = self.rq[g].get()
            out.extend(o)
        return out

    def feat(self, iq, cond, bs=128):
        sp = self._split(len(iq))
        for g, (lo, hi) in enumerate(sp):
            self.cq[g].put(("FEAT", np.ascontiguousarray(iq[lo:hi]), np.ascontiguousarray(cond[lo:hi]), bs))
        return np.concatenate([self.rq[g].get()[1] for g in range(self.n)], 0)

    def close(self):
        for q in self.cq:
            q.put(None)
        for g in range(self.n):
            self.rq[g].get()
            self.ps[g].join()


def parse_json(txt):
    s = txt.strip()
    i0, i1 = s.find("{"), s.rfind("}")
    if i0 != -1 and i1 > i0:
        try:
            o = json.loads(s[i0:i1 + 1])
            return o if isinstance(o, dict) else {}
        except Exception:
            return {}
    return {}


ADJ = {s: i for i, s in enumerate(ADJUDICATION_STATES)}
FAM = {s: i for i, s in enumerate(FAMILY_NAMES)}


def t5_preds(outs):
    pr = np.zeros(len(outs), np.int64)
    for i, (txt, *_rest) in enumerate(outs):
        av = str(parse_json(txt).get("adjudication", ""))
        if av in ADJ:
            pr[i] = ADJ[av]
        else:
            for k, v in ADJ.items():
                if k in txt:
                    pr[i] = v
                    break
    return pr


def t1_fams(outs):
    pr = np.full(len(outs), -1, np.int64)
    for i, (txt, *_r) in enumerate(outs):
        fv = str(parse_json(txt).get("family", ""))
        if fv in FAM:
            pr[i] = FAM[fv]
    return pr


def variants(cond, rng):
    v = {"orig": cond.copy()}
    c = cond.copy(); c[:, 3] = 0.05; v["rms_const"] = c
    c = cond.copy(); c[:, 3] = cond[rng.permutation(len(cond)), 3]; v["rms_perm"] = c
    c = cond.copy(); c[:, 2] = 4096.0; v["len_const"] = c
    c = cond.copy(); c[cond[:, 1] > 0.5, 0] = 2.0e6; v["fs_const"] = c
    c = cond.copy(); c[:, 3] = 0.05; c[:, 2] = 4096.0; c[cond[:, 1] > 0.5, 0] = 2.0e6; v["all_neutral"] = c
    return v


def t5_metrics(pr, y):
    cm = np.zeros((5, 5), np.int64)
    for a, b in zip(y, pr):
        cm[int(a), int(b)] += 1
    rec = [round(100.0 * cm[k, k] / max(1, cm[k].sum()), 2) for k in range(5)]
    clean_to_coll = round(100.0 * cm[0, 3] / max(1, cm[0].sum()), 2)
    return {"acc": round(100.0 * float(np.mean(pr == y)), 2), "recall_per_class": rec,
            "clean_to_collision_pct": clean_to_coll, "confusion": cm.tolist()}


def probe_fit_eval(Xtr, ytr, tests, n_cls=5, epochs=300):
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
    Xt = torch.tensor((Xtr - mu) / sd, dtype=torch.float32)
    yt = torch.tensor(ytr, dtype=torch.long)
    W = torch.zeros(Xt.shape[1], n_cls, requires_grad=True)
    b = torch.zeros(n_cls, requires_grad=True)
    opt = torch.optim.LBFGS([W, b], lr=0.5, max_iter=epochs)

    def closure():
        opt.zero_grad()
        loss = torch.nn.functional.cross_entropy(Xt @ W + b, yt) + 1e-3 * W.square().sum()
        loss.backward()
        return loss
    opt.step(closure)
    res = {}
    for name, (X, y) in tests.items():
        p = ((torch.tensor((X - mu) / sd, dtype=torch.float32) @ W + b).argmax(1)).numpy()
        res[name] = t5_metrics(p, y)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--subband-src", required=True)
    args = ap.parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, args.subband_src)
    from subband_refine import refine_batch
    from b210_like_metrics import quasi_rho

    t0 = time.time()
    rng = np.random.default_rng(20261217)
    adapters = {"GRPO_v2": V2 / "f2_bayes_grpo/checkpoints/best_fovea_grpo.pt",
                "SFT_v2": V2 / "f1_fovea_sft/checkpoints/best_fovea_sft.pt"}
    pool = Pool({k: str(v) for k, v in adapters.items()})
    doc = {"t5": {}, "t1": {}, "bridge": {}, "probe": {}}

    # ---------------- T5 panels ----------------
    with np.load(V2 / "val_panels/task5_adjudication_panel.npz", allow_pickle=False) as d:
        ev = np.flatnonzero(d["role"] == 1)
        a_iq, a_y = d["iq"][ev], d["label"][ev]
        a_cond = np.stack([d["fs_eff_hz"][ev], d["fs_known"][ev], d["clean_len"][ev], d["pre_rms"][ev]], 1).astype(np.float32)
        fit = np.flatnonzero(d["role"] == 0)
        f_iq, f_y = d["iq"][fit], d["label"][fit]
        f_cond = np.stack([d["fs_eff_hz"][fit], d["fs_known"][fit], d["clean_len"][fit], d["pre_rms"][fit]], 1).astype(np.float32)
    with np.load(B210 / "val_panels/task5_adjudication_panel.npz", allow_pickle=True) as d:
        b_iq, b_y, b_sub = d["iq"], d["label"], d["subkind"].astype(str)
        b_cond = np.stack([d["fs_eff_hz"], d["fs_known"], d["clean_len"], d["pre_rms"]], 1).astype(np.float32)

    # per-class metadata signature (documents the leak)
    sig = {}
    for nm, cond, y in (("archival_eval", a_cond, a_y), ("archival_fit", f_cond, f_y), ("b210", b_cond, b_y)):
        sig[nm] = {ADJUDICATION_STATES[k]: {"fs_unique": np.unique(cond[y == k, 0]).round(0).tolist()[:6],
                                             "fsk_unique": np.unique(cond[y == k, 1]).tolist(),
                                             "len_unique": np.unique(cond[y == k, 2]).tolist()[:6],
                                             "rms_unique_n": int(len(np.unique(cond[y == k, 3]))),
                                             "rms_median": float(np.median(cond[y == k, 3]))} for k in range(5)}
    doc["t5_metadata_signature"] = sig

    for nm, iq, cond, y in (("archival", a_iq, a_cond, a_y), ("b210", b_iq, b_cond, b_y)):
        doc["t5"][nm] = {}
        vs = variants(cond, rng)
        base = None
        for tag in ("GRPO_v2", "SFT_v2"):
            for vn, vc in vs.items():
                if tag == "SFT_v2" and vn not in ("orig", "all_neutral"):
                    continue
                outs = pool.gen(tag, iq, vc, [fmt(*vc[i], T5_BODY) for i in range(len(vc))])
                pr = t5_preds(outs)
                m = t5_metrics(pr, y)
                if vn == "orig":
                    base = pr
                m["flip_vs_orig_pct"] = round(100.0 * float(np.mean(pr != base)), 2)
                if nm == "b210":
                    m["calibrated_clean_acc"] = round(100.0 * float(np.mean(pr[b_sub == "b210_calibrated_clean"] == 0)), 2)
                    m["wild_wifi_clean_acc"] = round(100.0 * float(np.mean(pr[b_sub == "wild_commercial_wifi_clean"] == 0)), 2)
                doc["t5"][nm][f"{tag}/{vn}"] = m
                print(f"[T5 {nm} {tag}/{vn}] acc={m['acc']} rec={m['recall_per_class']} flip={m['flip_vs_orig_pct']} ({time.time()-t0:.0f}s)", flush=True)
        json.dump(doc, open(out_dir / "d0_diagnosis.json", "w"), indent=1)

    # ---------------- T1 panels ----------------
    with np.load(V2 / "val_panels/task1_hierarchy_panel.npz", allow_pickle=False) as d:
        ev = np.flatnonzero(d["role"] == 1)
        sel = np.sort(rng.choice(ev, size=min(2400, len(ev)), replace=False))
        t_iq, t_fam, t_snr = d["iq"][sel], d["family_id"][sel], d["snr_db"][sel]
        t_cond = np.stack([d["fs_eff_hz"][sel], d["fs_known"][sel], d["clean_len"][sel], d["pre_rms"][sel]], 1).astype(np.float32)
    with np.load(B210 / "val_panels/task1_hierarchy_panel.npz", allow_pickle=True) as d:
        h_iq, h_fam, h_snr, h_pa = d["iq"], d["family_id"], d["snr_db"], d["is_pa_compression"]
        h_cond = np.stack([d["fs_eff_hz"], d["fs_known"], d["clean_len"], d["pre_rms"]], 1).astype(np.float32)
    for nm, iq, cond, fam, snr in (("archival", t_iq, t_cond, t_fam, t_snr), ("b210", h_iq, h_cond, h_fam, h_snr)):
        doc["t1"][nm] = {}
        vs = variants(cond, rng)
        base = None
        for vn in ("orig", "rms_perm", "all_neutral"):
            outs = pool.gen("GRPO_v2", iq, vs[vn], [fmt(*vs[vn][i], T1_BODY) for i in range(len(iq))])
            pf = t1_fams(outs)
            if vn == "orig":
                base = pf
            m_hi = snr >= 4.0
            doc["t1"][nm][vn] = {"family_acc_snr4": round(100.0 * float(np.mean(pf[m_hi] == fam[m_hi])), 2),
                                 "flip_vs_orig_pct": round(100.0 * float(np.mean(pf != base)), 2)}
            print(f"[T1 {nm} {vn}] {doc['t1'][nm][vn]} ({time.time()-t0:.0f}s)", flush=True)
    json.dump(doc, open(out_dir / "d0_diagnosis.json", "w"), indent=1)

    # ---------------- Bridge panels: turn-1, turn-2, refined ----------------
    for nm, pth in (("archival", V2 / "val_panels/task3_4_param_recovery_panel.npz"), ("b210", B210 / "val_panels/task3_4_param_recovery_panel.npz")):
        with np.load(pth, allow_pickle=False) as p:
            cor, ref = p["bridge_eval_cor_iq"], p["bridge_eval_ref_iq"]
            fs_b, ft, bt = p["bridge_eval_fs_hz"], p["bridge_eval_fc_norm"], p["bridge_eval_bw_norm"]
            cond = np.stack([fs_b, p["bridge_eval_fs_known"], p["bridge_eval_len"], p["bridge_eval_rms"]], 1).astype(np.float32)
        outs = pool.gen("GRPO_v2", cor, cond, [fmt(*cond[i], TB_BODY) for i in range(len(cor))])
        fc0, bw0, fc2, bw2 = (np.zeros(len(cor)) for _ in range(4))
        for i, (txt, caps, t1t, t1c, act) in enumerate(outs):
            fc0[i] = float(np.clip(phys_probs256_to_expectation(t1c[0][1], "fc_norm"), -0.25, 0.25)) if len(t1c) >= 1 else 0.0
            bw0[i] = float(np.clip(phys_probs256_to_expectation(t1c[1][1], "bw_norm"), 0.03, 0.46)) if len(t1c) >= 2 else 0.22
            fc2[i] = float(np.clip(phys_probs256_to_expectation(caps[0][1], "fc_norm"), -0.25, 0.25)) if len(caps) >= 1 else fc0[i]
            bw2[i] = float(np.clip(phys_probs256_to_expectation(caps[1][1], "bw_norm"), 0.03, 0.46)) if len(caps) >= 2 else bw0[i]
        fr = refine_batch(cor, fc0, bw2)
        res = {}
        for lab, fcv, bwv in (("turn1", fc0, bw0), ("turn2", fc2, bw2), ("refined", fr, bw2), ("oracle", ft, bt)):
            rho = quasi_rho(apply_group_derotation_filter(cor, fcv, bwv), ref)
            res[lab] = {"fc_mae_cps": round(float(np.mean(np.abs(fcv - ft))), 5),
                        "fc_median_abs_cps": round(float(np.median(np.abs(fcv - ft))), 5),
                        "fc_mae_khz": round(float(np.mean(np.abs(fcv - ft) * fs_b) / 1e3), 2),
                        "rho": round(float(np.mean(rho)), 4)}
        doc["bridge"][nm] = res
        np.savez_compressed(out_dir / f"bridge_{nm}_preds.npz", fc0=fc0, bw0=bw0, fc2=fc2, bw2=bw2, fr=fr, ft=ft, bt=bt, fs=fs_b)
        print(f"[Bridge {nm}] {res} ({time.time()-t0:.0f}s)", flush=True)
    json.dump(doc, open(out_dir / "d0_diagnosis.json", "w"), indent=1)

    # ---------------- Frozen-encoder linear probes ----------------
    def neutral(c):
        c = c.copy(); c[:, 3] = 0.05; c[:, 2] = 4096.0; c[c[:, 1] > 0.5, 0] = 2.0e6
        return c
    Xf_o, Xa_o, Xb_o = pool.feat(f_iq, f_cond), pool.feat(a_iq, a_cond), pool.feat(b_iq, b_cond)
    Xf_n, Xa_n, Xb_n = pool.feat(f_iq, neutral(f_cond)), pool.feat(a_iq, neutral(a_cond)), pool.feat(b_iq, neutral(b_cond))
    Xb_p = pool.feat(b_iq, variants(b_cond, rng)["rms_perm"])
    cos = np.sum(Xb_o * Xb_p, 1) / (np.linalg.norm(Xb_o, axis=1) * np.linalg.norm(Xb_p, axis=1) + 1e-9)
    doc["probe"]["feature_cosine_orig_vs_rmsperm_b210"] = round(float(np.mean(cos)), 5)
    doc["probe"]["train_orig_meta"] = probe_fit_eval(Xf_o, f_y, {"archival_eval": (Xa_o, a_y), "b210": (Xb_o, b_y)})
    doc["probe"]["train_neutral_meta"] = probe_fit_eval(Xf_n, f_y, {"archival_eval": (Xa_n, a_y), "b210": (Xb_n, b_y)})
    print(f"[Probe] {json.dumps(doc['probe'])[:1500]}", flush=True)
    pool.close()
    doc["wall_seconds"] = round(time.time() - t0, 1)
    json.dump(doc, open(out_dir / "d0_diagnosis.json", "w"), indent=1)
    (out_dir / "D0_DONE").write_text("ok\n")
    print("D0_COMPLETE", flush=True)


if __name__ == "__main__":
    main()
