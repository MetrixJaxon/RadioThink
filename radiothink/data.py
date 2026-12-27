"""PyTorch Dataset wrapper for four-subband complex baseband scene archives."""
from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import torch
from torch.utils.data import Dataset


class MultiSubbandSceneDataset(Dataset):
    def __init__(self, scene_npz: Path, cand16_npz: Optional[Path] = None):
        z = np.load(scene_npz, allow_pickle=False)
        self.obs_iq = z["obs_iq"].astype(np.float32)
        self.ref_iq = z["ref_iq"].astype(np.float32)
        self.prompts = [str(x) for x in z["prompts"]]
        self.wide_cands = z["wide_cands"].astype(np.float32)
        self.wide_feats = z["wide_feats"].astype(np.float32)
        self.zoom_iq = z["zoom_iq"].astype(np.float32)
        self.zoom_diag = z["zoom_diag"].astype(np.float32)
        self.soi_slot = z["soi_slot"].astype(np.int64)
        self.blk_slot = z["blk_slot"].astype(np.int64)
        self.soi_fc = z["soi_fc"].astype(np.float32)
        self.soi_bw = z["soi_bw"].astype(np.float32)
        self.soi_params4 = z["soi_params4"].astype(np.float32)
        self.soi_scheme = z["soi_scheme"].astype(np.int64)
        self.soi_family = z["soi_family"].astype(np.int64)
        self.soi_order = z["soi_order"].astype(np.int64)
        self.rule_id = z["rule_id"].astype(np.int64)
        self.oracle_corr64 = z["oracle_corr64"].astype(np.float32) if "oracle_corr64" in z.files else np.full(len(self.obs_iq), 0.85, dtype=np.float32)

        if cand16_npz is not None and Path(cand16_npz).is_file():
            c = np.load(cand16_npz, allow_pickle=False)
            k_c16 = "zoom_cands16_v5b" if "zoom_cands16_v5b" in c.files else "zoom_cands16"
            self.zoom_cands16 = c[k_c16].astype(np.float32)
            self.zoom_cand_feats16 = c["zoom_cand_feats16"].astype(np.float32)
        elif "zoom_cands16" in z.files:
            self.zoom_cands16 = z["zoom_cands16"].astype(np.float32)
            self.zoom_cand_feats16 = z["zoom_cand_feats16"].astype(np.float32)
        else:
            raise FileNotFoundError(f"Missing 16-candidate carrier bank sidecar for {scene_npz}")

    def __len__(self) -> int:
        return len(self.obs_iq)

    def __getitem__(self, idx: int) -> Dict[str, object]:
        return {
            "obs_iq": self.obs_iq[idx],
            "ref_iq": self.ref_iq[idx],
            "prompt": self.prompts[idx],
            "wide_cands": self.wide_cands[idx],
            "wide_feats": self.wide_feats[idx],
            "zoom_iq": self.zoom_iq[idx],
            "zoom_diag": self.zoom_diag[idx],
            "zoom_cands16": self.zoom_cands16[idx],
            "zoom_cand_feats16": self.zoom_cand_feats16[idx],
            "soi_slot": int(self.soi_slot[idx]),
            "blk_slot": int(self.blk_slot[idx]),
            "soi_fc": float(self.soi_fc[idx]),
            "soi_bw": float(self.soi_bw[idx]),
            "soi_params4": self.soi_params4[idx],
            "soi_scheme": int(self.soi_scheme[idx]),
            "soi_family": int(self.soi_family[idx]),
            "soi_order": int(self.soi_order[idx]),
            "rule_id": int(self.rule_id[idx]),
            "oracle_corr64": float(self.oracle_corr64[idx]),
        }


def collate_scenes(batch: List[Dict[str, object]]) -> Dict[str, object]:
    out: Dict[str, object] = {"prompts": [str(b["prompt"]) for b in batch]}
    tensor_keys = [
        "obs_iq", "ref_iq", "wide_cands", "wide_feats",
        "zoom_iq", "zoom_diag", "zoom_cands16", "zoom_cand_feats16",
        "soi_params4",
    ]
    for k in tensor_keys:
        out[k] = torch.as_tensor(np.stack([b[k] for b in batch], axis=0), dtype=torch.float32)
    for k in ("soi_slot", "blk_slot", "soi_scheme", "soi_family", "soi_order", "rule_id"):
        out[k] = torch.tensor([int(b[k]) for b in batch], dtype=torch.long)
    for k in ("soi_fc", "soi_bw", "oracle_corr64"):
        out[k] = torch.tensor([float(b[k]) for b in batch], dtype=torch.float32)
    return out
