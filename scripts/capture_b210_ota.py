#!/usr/bin/env python3
"""Dual-transmitter simultaneous 2.42 GHz USRP B210 over-the-air capture and Zadoff-Chu alignment."""
from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from scipy import signal

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from radiothink.demod import get_constellation, rrc_taps
from radiothink.dsp import SUBBAND_CENTERS


def zadoff_chu_preamble(length: int = 511, root: int = 29) -> np.ndarray:
    n = np.arange(length, dtype=np.float64)
    return np.exp(-1j * math.pi * root * n * (n + 1.0) / float(length)).astype(np.complex64)


def build_capture_schedule() -> List[Dict[str, object]]:
    plan: List[Dict[str, object]] = []
    rx_paths = [("RX0_RF_A_Whip", 0), ("RX1_RF_B_Coax", 1)]
    rates_hz = [1.0e6, 2.0e6]
    sir_tiers_db = [-3.0, -8.0, -13.0]
    mods = ["BPSK", "QPSK", "16-QAM", "64-QAM", "2-FSK"]
    cell_id = 0
    for rx_name, rx_idx in rx_paths:
        for fs_hz in rates_hz:
            for tier_idx, nom_sir in enumerate(sir_tiers_db):
                for mod_name in mods:
                    for rep in range(5):
                        plan.append({
                            "scene_id": len(plan),
                            "cell_id": cell_id,
                            "burst_rep": rep,
                            "rx_path": rx_name,
                            "rx_ant_idx": rx_idx,
                            "fs_hz": fs_hz,
                            "sir_tier_idx": tier_idx,
                            "nominal_sir_db": nom_sir,
                            "mod_name": mod_name,
                        })
                    cell_id += 1
    return plan


def synthesize_modulated_payload(
    rng: np.random.Generator,
    mod_name: str,
    sps: int = 10,
    rolloff: float = 0.35,
    n_syms: int = 192,
) -> Tuple[np.ndarray, np.ndarray]:
    if mod_name == "2-FSK":
        syms = rng.choice([-1.0, 1.0], size=n_syms).astype(np.complex64)
        freq = np.repeat(np.real(syms), sps)
        phase = np.cumsum(freq) * (math.pi * 0.35 / float(sps))
        wav = np.exp(1j * phase).astype(np.complex64)
        return syms, wav
    const = get_constellation(mod_name)
    if const is None:
        raise ValueError(f"Unsupported modulation: {mod_name}")
    syms = const[rng.integers(0, len(const), size=n_syms)].astype(np.complex64)
    h_rrc = rrc_taps(sps, rolloff, span_sym=8)
    wav = signal.upfirdn(h_rrc, syms, up=sps).astype(np.complex64)
    wav /= max(float(np.sqrt(np.mean(np.abs(wav) ** 2))), 1e-9)
    return syms, wav


def build_dual_tx_buffers(
    rng: np.random.Generator,
    mod_name: str,
    nominal_sir_db: float,
    pre_pad: int = 256,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
    zc = zadoff_chu_preamble(511, root=29)
    guard = np.zeros(128, dtype=np.complex64)
    tx_syms, soi_bb = synthesize_modulated_payload(rng, mod_name, sps=10, rolloff=0.35, n_syms=192)
    _, cmp_bb = synthesize_modulated_payload(rng, "QPSK" if mod_name != "QPSK" else "16-QAM", sps=12, rolloff=0.35, n_syms=192)

    n_pay = 1536
    soi_seg = soi_bb[:n_pay]
    cmp_seg = cmp_bb[:n_pay]
    t_ax = np.arange(n_pay, dtype=np.float64)

    cfo_soi = float(rng.uniform(-0.0102, 0.0102))
    cfo_cmp = float(rng.uniform(-0.0095, 0.0095))
    fc_soi = float(SUBBAND_CENTERS[0] + cfo_soi)
    fc_cmp = float(SUBBAND_CENTERS[2] + cfo_cmp)
    fc_jam = float(SUBBAND_CENTERS[1])
    fc_spr = float(SUBBAND_CENTERS[3])

    amp_soi = 10.0 ** (nominal_sir_db / 20.0)
    tx0_pay = (
        amp_soi * soi_seg * np.exp(2j * math.pi * fc_soi * t_ax)
        + 0.9 * amp_soi * cmp_seg * np.exp(2j * math.pi * fc_cmp * t_ax)
    ).astype(np.complex64)

    jam_noise = (rng.standard_normal(n_pay) + 1j * rng.standard_normal(n_pay)) / math.sqrt(2.0)
    h_jam = signal.firwin(65, cutoff=0.065, fs=1.0)
    jam_bb = signal.fftconvolve(jam_noise, h_jam, mode="same")
    jam_bb /= max(float(np.sqrt(np.mean(np.abs(jam_bb) ** 2))), 1e-9)
    spur_bb = sum(np.exp(2j * math.pi * (m * 0.014) * t_ax) for m in range(-2, 3)) / math.sqrt(5.0)
    tx1_pay = (
        1.0 * jam_bb * np.exp(2j * math.pi * fc_jam * t_ax)
        + 0.30 * amp_soi * spur_bb * np.exp(2j * math.pi * fc_spr * t_ax)
    ).astype(np.complex64)

    tx0 = np.concatenate([guard, zc, guard, tx0_pay, guard]) * 0.35
    tx1 = np.concatenate([guard, np.zeros_like(zc), guard, tx1_pay, guard]) * 0.35
    return tx0.astype(np.complex64), tx1.astype(np.complex64), tx_syms, zc, fc_soi


def align_and_slice_rx(rx_raw: np.ndarray, zc: np.ndarray, pre_pad: int = 256) -> np.ndarray:
    corr = np.abs(signal.correlate(rx_raw, zc, mode="valid"))
    pk = int(np.argmax(corr))
    pay_start = pk + len(zc) + 128 + pre_pad
    seg = rx_raw[pay_start : pay_start + 1024]
    if len(seg) < 1024:
        seg = np.pad(seg, (0, 1024 - len(seg)))
    seg = seg - np.mean(seg)
    seg = seg / max(float(np.sqrt(np.mean(np.abs(seg) ** 2))), 1e-12)
    return np.stack([seg.real, seg.imag], axis=0).astype(np.float16)


def run_uhd_capture(args: argparse.Namespace, plan: List[Dict[str, object]]) -> None:
    import uhd

    usrp = uhd.usrp.MultiUSRP(f"{args.uhd_args},master_clock_rate={args.master_clock_hz}")
    for ch in (0, 1):
        usrp.set_tx_freq(uhd.types.TuneRequest(args.rf_freq_hz), ch)
        usrp.set_rx_freq(uhd.types.TuneRequest(args.rf_freq_hz), ch)
        usrp.set_tx_gain(args.tx_gain_db, ch)
        usrp.set_rx_gain(args.rx_gain_db, ch)
    usrp.set_rx_antenna("RX2", 0)
    usrp.set_rx_antenna("RX2", 1)

    st_args = uhd.usrp.StreamArgs("fc32", "sc16")
    st_args.channels = [0, 1]
    tx_streamer = usrp.get_tx_stream(st_args)
    rx_streamer = usrp.get_rx_stream(st_args)

    obs_list, syms_list, fc_list = [], [], []
    rng = np.random.default_rng(args.seed)

    for item in plan:
        fs_hz = float(item["fs_hz"])
        for ch in (0, 1):
            usrp.set_tx_rate(fs_hz, ch)
            usrp.set_rx_rate(fs_hz, ch)
        time.sleep(0.01)

        tx0, tx1, tx_syms, zc, fc_soi = build_dual_tx_buffers(
            rng, str(item["mod_name"]), float(item["nominal_sir_db"])
        )
        tx_buf = np.vstack([tx0, tx1])
        rx_buf = np.zeros((2, len(tx0) + 2048), dtype=np.complex64)

        now_s = usrp.get_time_now().get_real_secs()
        t_fire = uhd.types.TimeSpec(now_s + 0.025)

        rx_cmd = uhd.types.StreamCmd(uhd.types.StreamMode.num_done)
        rx_cmd.num_samps = rx_buf.shape[1]
        rx_cmd.stream_now = False
        rx_cmd.time_spec = t_fire
        rx_streamer.issue_stream_cmd(rx_cmd)

        tx_md = uhd.types.TXMetadata()
        tx_md.has_time_spec = True
        tx_md.time_spec = t_fire
        tx_md.start_of_burst = True
        tx_md.end_of_burst = True
        tx_streamer.send(tx_buf, tx_md)

        rx_md = uhd.types.RXMetadata()
        rx_streamer.recv(rx_buf, rx_md, timeout=0.5)
        rx_ch = rx_buf[int(item["rx_ant_idx"])]

        obs_list.append(align_and_slice_rx(rx_ch, zc))
        syms_list.append(tx_syms)
        fc_list.append(fc_soi)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.output,
        obs_iq=np.stack(obs_list, axis=0),
        tx_syms=np.stack(syms_list, axis=0),
        soi_fc=np.array(fc_list, dtype=np.float32),
    )
    print(f"Saved {len(obs_list)} simultaneous dual-TX captures to {args.output}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Simultaneous dual-TX USRP B210 2.42 GHz OTA capture utility.")
    parser.add_argument("--uhd-args", type=str, default="type=b200")
    parser.add_argument("--rf-freq-hz", type=float, default=2.42e9)
    parser.add_argument("--master-clock-hz", type=float, default=16.0e6)
    parser.add_argument("--tx-gain-db", type=float, default=52.0)
    parser.add_argument("--rx-gain-db", type=float, default=42.0)
    parser.add_argument("--seed", type=int, default=20261226)
    parser.add_argument("--output", type=Path, default=ROOT / "data/b210_simultaneous_raw.npz")
    parser.add_argument("--show-schedule", action="store_true", help="Print the 60-cell x 5-burst capture schedule and exit.")
    args = parser.parse_args()

    plan = build_capture_schedule()
    if args.show_schedule:
        print(f"Scheduled {len(plan)} simultaneous dual-TX captures across {plan[-1]['cell_id'] + 1} factorial cells.")
        for sample in (plan[0], plan[25], plan[-1]):
            print(" ", sample)
        return
    run_uhd_capture(args, plan)


if __name__ == "__main__":
    main()
