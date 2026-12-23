"""Unified zero-padding HDF5 waveform shard writer, DuckDB Snappy Parquet builder, and Chinese Matplotlib helper for RadioThink_DSP_Clean_v1."""
import base64
import hashlib
import html
import os
import shutil
import zipfile
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import duckdb
import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np
import pandas as pd

AUTHORIZED_PREFIX = "./workspace_data/RadioThink_DSP_Clean_v1/"

UNIFIED_CLEAN_COLUMNS = [
    "burst_id",
    "dataset_id",
    "parent_recording_id",
    "raw_container_ref",
    "scene_or_group",
    "rf_center_mhz",
    "chunk_idx",
    "raw_start",
    "raw_end",
    "burst_type",
    "fc_offset_hz",
    "fc_norm",
    "bw_10db_hz",
    "bw_norm",
    "est_sym_rate_norm",
    "duration_ms",
    "inband_snr_db",
    "decimation_M",
    "sample_rate_known",
    "fs_eff_hz",
    "osr_eff",
    "clean_num_samples",
    "pre_norm_rms",
    "dc_removed",
    "dc_power_ratio",
    "envelope_occupancy",
    "transient_guard_us",
    "amp_kurtosis",
    "sweep_or_chirp_score",
    "ofdm_cp_corr_peak",
    "ofdm_cp_lag_us",
    "ofdm_cp_zscore",
    "nyquist_edge_rel_db",
    "h5_shard",
    "h5_offset",
]


class UnifiedShardWriter:
    """Writes variable-length complex64 bursts into flat 1D HDF5 shards with zero padding waste."""

    def __init__(
        self,
        waveforms_dir: Path,
        shard_prefix: str,
        schema_tag: str,
        max_samples_per_shard: int = 67_108_864,
        min_samples: int = 1024,
    ):
        resolved = waveforms_dir.resolve().as_posix()
        if not resolved.startswith(AUTHORIZED_PREFIX):
            raise PermissionError(f"Refusing to write outside {AUTHORIZED_PREFIX}: {resolved}")
        self.waveforms_dir = waveforms_dir
        self.waveforms_dir.mkdir(parents=True, exist_ok=True)
        self.shard_prefix = shard_prefix
        self.schema_tag = schema_tag
        self.max_samples_per_shard = max_samples_per_shard
        self.min_samples = min_samples

        self.shard_idx = 0
        self._buf_arrays: List[np.ndarray] = []
        self._buf_offsets: List[int] = []
        self._buf_lengths: List[int] = []
        self._buf_ids: List[bytes] = []
        self._cur_samples = 0
        self.written_shards: List[Dict] = []

    @property
    def current_shard_name(self) -> str:
        return f"{self.shard_prefix}_{self.shard_idx:04d}.h5"

    def add_burst(self, burst_id: str, split: str, iq_norm: np.ndarray) -> Tuple[str, int]:
        if split != "train":
            raise PermissionError(f"Fatal split violation: attempted to write split='{split}' into train shard!")
        iq = np.ascontiguousarray(iq_norm, dtype=np.complex64)
        n = int(iq.shape[0])
        if iq.ndim != 1 or n < self.min_samples:
            raise ValueError(f"Invalid burst shape {iq.shape} (min_samples={self.min_samples}) for {burst_id}")
        if not np.all(np.isfinite(iq)):
            raise ValueError(f"Non-finite samples detected in {burst_id}")

        if self._cur_samples > 0 and (self._cur_samples + n) > self.max_samples_per_shard:
            self.flush()

        shard_name = self.current_shard_name
        offset = self._cur_samples
        self._buf_arrays.append(iq)
        self._buf_offsets.append(offset)
        self._buf_lengths.append(n)
        self._buf_ids.append(burst_id.encode("ascii"))
        self._cur_samples += n
        return shard_name, offset

    def flush(self):
        if not self._buf_arrays:
            return
        shard_path = self.waveforms_dir / self.current_shard_name
        flat_iq = np.concatenate(self._buf_arrays, axis=0).astype(np.complex64, copy=False)
        offsets = np.asarray(self._buf_offsets, dtype=np.int64)
        lengths = np.asarray(self._buf_lengths, dtype=np.int64)
        ids_arr = np.asarray(self._buf_ids, dtype="S48")

        tmp_path = shard_path.with_suffix(".h5.tmp")
        with h5py.File(tmp_path, "w") as f:
            f.attrs["schema"] = self.schema_tag
            f.attrs["num_bursts"] = int(len(lengths))
            f.attrs["total_complex64_samples"] = int(flat_iq.shape[0])
            chunk_len = min(int(flat_iq.shape[0]), 262144)
            f.create_dataset("iq", data=flat_iq, dtype=np.complex64, chunks=(chunk_len,))
            f.create_dataset("h5_offset", data=offsets, dtype=np.int64)
            f.create_dataset("clean_num_samples", data=lengths, dtype=np.int64)
            f.create_dataset("burst_id", data=ids_arr)
        tmp_path.replace(shard_path)

        self.written_shards.append(
            {
                "h5_shard": shard_path.name,
                "num_bursts": int(len(lengths)),
                "total_samples": int(flat_iq.shape[0]),
                "file_bytes": int(shard_path.stat().st_size),
            }
        )
        self.shard_idx += 1
        self._buf_arrays.clear()
        self._buf_offsets.clear()
        self._buf_lengths.clear()
        self._buf_ids.clear()
        self._cur_samples = 0

    def close(self) -> List[Dict]:
        self.flush()
        return list(self.written_shards)


def write_parquet_via_duckdb(rows: List[Dict], out_parquet: Path, columns: Optional[List[str]] = None):
    out_parquet.parent.mkdir(parents=True, exist_ok=True)
    cols = columns or (list(rows[0].keys()) if rows else UNIFIED_CLEAN_COLUMNS)
    df = pd.DataFrame(rows, columns=cols) if rows else pd.DataFrame(columns=cols)
    con = duckdb.connect(":memory:")
    con.execute("SET threads=1")
    con.register("tbl_view", df)
    tmp_pq = out_parquet.with_suffix(".parquet.tmp")
    con.execute(f"COPY tbl_view TO '{tmp_pq.as_posix()}' (FORMAT PARQUET, COMPRESSION SNAPPY)")
    con.close()
    tmp_pq.replace(out_parquet)


def configure_chinese_matplotlib(run_root: Path) -> str:
    candidates = [
        run_root / "scratch" / "fonts" / "simhei.ttf",
        Path("./assets/fonts/simhei.ttf"),
    ]
    chosen_name = "DejaVu Sans"
    for fp in candidates:
        if fp.is_file():
            font_manager.fontManager.addfont(str(fp))
            prop = font_manager.FontProperties(fname=str(fp))
            chosen_name = prop.get_name()
            break
    plt.rcParams["font.sans-serif"] = [chosen_name, "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    return chosen_name


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for blk in iter(lambda: f.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()


def build_lightweight_report_zip(run_root: Path, zip_name: str, report_prefix: str) -> Path:
    zip_path = run_root / zip_name
    include_files: List[Path] = []
    for rel_dir in ("src", "manifests", "tables", "figures"):
        d = run_root / rel_dir
        if d.is_dir():
            for fp in sorted(d.rglob("*")):
                if fp.is_file() and "__pycache__" not in fp.parts:
                    include_files.append(fp)
    for top_name in (f"{report_prefix}.html", f"{report_prefix}.md", "README.md"):
        fp = run_root / top_name
        if fp.is_file():
            include_files.append(fp)

    sums = [f"{sha256_file(fp)}  {fp.relative_to(run_root).as_posix()}" for fp in sorted(include_files, key=lambda x: x.relative_to(run_root).as_posix())]
    sums_path = run_root / "SHA256SUMS.txt"
    sums_path.write_text("\n".join(sums) + "\n", encoding="utf-8")
    include_files.append(sums_path)

    tmp_zip = zip_path.with_suffix(".zip.tmp")
    with zipfile.ZipFile(tmp_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for fp in sorted(include_files, key=lambda x: x.relative_to(run_root).as_posix()):
            zf.write(fp, arcname=fp.relative_to(run_root).as_posix())
    tmp_zip.replace(zip_path)
    return zip_path


def write_self_contained_report(
    run_root: Path,
    report_prefix: str,
    title: str,
    intro_paragraphs: List[str],
    sections: List[Tuple[str, str, Optional[pd.DataFrame]]],
    figure_items: List[Dict],
):
    md_parts = [f"# {title}\n"]
    html_parts = [f"<h1>{html.escape(title)}</h1>"]
    for p in intro_paragraphs:
        md_parts.append(p + "\n")
        html_parts.append(f"<p>{html.escape(p)}</p>")

    for sec_title, sec_desc, df in sections:
        md_parts.append(f"\n## {sec_title}\n")
        html_parts.append(f"<h2>{html.escape(sec_title)}</h2>")
        if sec_desc:
            md_parts.append(sec_desc + "\n")
            html_parts.append(f"<p>{html.escape(sec_desc)}</p>")
        if df is not None and not df.empty:
            cols = [str(c) for c in df.columns]
            md_lines = ["| " + " | ".join(cols) + " |", "| " + " | ".join(["---"] * len(cols)) + " |"]
            h_rows = []
            for _, row in df.iterrows():
                vals = [str(row[c]) if pd.notna(row[c]) else "" for c in df.columns]
                md_lines.append("| " + " | ".join(vals) + " |")
                h_rows.append("<tr>" + "".join(f"<td>{html.escape(v)}</td>" for v in vals) + "</tr>")
            md_parts.append("\n".join(md_lines) + "\n")
            th_s = "".join(f"<th>{html.escape(c)}</th>" for c in cols)
            html_parts.append(f'<div class="table-wrap"><table><thead><tr>{th_s}</tr></thead><tbody>{"".join(h_rows)}</tbody></table></div>')

    if figure_items:
        md_parts.append(f"\n## 物理核验实测图集（共 {len(figure_items)} 张）\n")
        html_parts.append(f"<h2>物理核验实测图集（共 {len(figure_items)} 张）</h2>")
        for idx, item in enumerate(figure_items, start=1):
            png_p = run_root / "figures" / f"{item['stem']}.png"
            b64 = base64.b64encode(png_p.read_bytes()).decode("ascii")
            cap = f"图 {idx:02d}｜{item['caption_zh']}"
            md_parts.append(f"![{item['stem']}](figures/{item['stem']}.png)\n\n*{cap}*\n")
            html_parts.append(
                f'<figure class="fig-card"><img loading="lazy" src="data:image/png;base64,{b64}" alt="{html.escape(item["stem"])}"/>'
                f"<figcaption>{html.escape(cap)}</figcaption></figure>"
            )

    (run_root / f"{report_prefix}.md").write_text("\n".join(md_parts), encoding="utf-8")
    css = """
    body { font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", "PingFang SC", "Microsoft YaHei", sans-serif;
           max-width: 1360px; margin: 24px auto; padding: 0 24px; color: #1e2430; background: #f4f6f9; line-height: 1.62; }
    h1 { color: #0f2942; border-bottom: 3px solid #1abc9c; padding-bottom: 10px; font-size: 1.6rem; }
    h2 { color: #163a5f; margin-top: 30px; border-left: 5px solid #2980b9; padding-left: 12px; font-size: 1.25rem; }
    p { background: #ffffff; padding: 12px 16px; border-radius: 6px; box-shadow: 0 1px 3px rgba(0,0,0,0.04); }
    .table-wrap { overflow-x: auto; margin: 14px 0 22px 0; background: #fff; border-radius: 6px; box-shadow: 0 1px 4px rgba(0,0,0,0.06); }
    table { border-collapse: collapse; width: 100%; font-size: 0.85rem; white-space: nowrap; }
    th { background: #1b365d; color: #ffffff; padding: 8px 10px; text-align: left; }
    td { padding: 6px 10px; border-bottom: 1px solid #e6ebf1; }
    tr:nth-child(even) td { background: #f8fafd; }
    .fig-card { background: #ffffff; padding: 14px; margin: 18px 0; border-radius: 8px; box-shadow: 0 2px 6px rgba(0,0,0,0.07); }
    .fig-card img { width: 100%; height: auto; border-radius: 4px; display: block; }
    figcaption { margin-top: 8px; font-size: 0.88rem; color: #34495e; font-weight: 500; }
    """
    html_doc = (
        f"<!DOCTYPE html><html lang='zh-CN'><head><meta charset='utf-8'/><title>{html.escape(title)}</title>"
        f"<style>{css}</style></head><body>" + "\n".join(html_parts) + "</body></html>"
    )
    (run_root / f"{report_prefix}.html").write_text(html_doc, encoding="utf-8")
