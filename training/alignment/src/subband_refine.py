"""Model-steered sub-band carrier refinement (neural coarse search region -> deterministic spectral fine estimate)."""
import math
import numpy as np


def _derot_lpf(z, fc, bw, n_taps=129):
    n = np.arange(len(z))
    zd = z * np.exp(-1j * 2 * math.pi * fc * n)
    cut = float(np.clip(0.62 * bw, 0.03, 0.45))
    m = np.arange(n_taps) - (n_taps - 1) / 2
    h = 2 * cut * np.sinc(2 * cut * m) * np.kaiser(n_taps, 5.653)
    h /= h.sum()
    return np.convolve(np.pad(zd, ((n_taps - 1) // 2,), mode="reflect"), h, mode="valid")[: len(z)]


def coarse_band_center(z, fc0, bw0, nfft=8192, search_scale=0.75, min_search=0.02):
    L = len(z)
    seg = 256
    w = np.hanning(seg)
    acc = np.zeros(nfft)
    cnt = 0
    for st in range(0, L - seg + 1, seg // 2):
        acc += np.abs(np.fft.fft(z[st:st + seg] * w, n=nfft)) ** 2
        cnt += 1
    psd = np.fft.fftshift(acc / max(cnt, 1))
    f = np.fft.fftshift(np.fft.fftfreq(nfft))
    df = 1.0 / nfft
    bw_eff = float(np.clip(bw0, 0.02, 0.48))
    half_w = max(1, int(round(0.5 * bw_eff / df)))
    cs = np.concatenate([[0.0], np.cumsum(psd)])
    rad = max(min_search, search_scale * bw_eff)
    k_lo = max(int(np.searchsorted(f, fc0 - rad)), half_w)
    k_hi = min(int(np.searchsorted(f, fc0 + rad)), nfft - half_w - 1)
    if k_hi <= k_lo:
        return float(fc0)
    ks = np.arange(k_lo, k_hi + 1)
    energy = cs[ks + half_w + 1] - cs[ks - half_w]
    k_best = int(ks[np.argmax(energy)])
    sl = slice(k_best - half_w, k_best + half_w + 1)
    wts = np.clip(psd[sl] - np.percentile(psd, 20), 0.0, None)
    if wts.sum() <= 0:
        return float(f[k_best])
    return float(np.sum(wts * f[sl]) / np.sum(wts))


def power_law_residual(s, max_res=0.012, nfft=65536, min_pmr=8.0):
    """Non-data-aided M-th power spectral-line residual carrier estimator (M in {2,4}); returns 0 if no line found."""
    best = (0.0, 0.0)
    s = s / max(np.sqrt(np.mean(np.abs(s) ** 2)), 1e-12)
    for M in (2, 4):
        sp = np.abs(np.fft.fftshift(np.fft.fft(s ** M, n=nfft)))
        f = np.fft.fftshift(np.fft.fftfreq(nfft))
        m = np.abs(f) <= M * max_res
        k = int(np.argmax(np.where(m, sp, 0.0)))
        pmr = sp[k] / max(np.median(sp), 1e-12)
        if pmr > best[1]:
            best = (f[k] / M, pmr)
    return best[0] if best[1] >= min_pmr else 0.0


def refine_fc_in_band(iq_2xL, fc0, bw0, use_power_law=True):
    z = iq_2xL[0].astype(np.float64) + 1j * iq_2xL[1].astype(np.float64)
    fc1 = coarse_band_center(z, fc0, bw0)
    if not use_power_law:
        return fc1
    s = _derot_lpf(z, fc1, bw0)
    return fc1 + power_law_residual(s)


def refine_batch(iq_b2l, fc0, bw0, **kw):
    return np.array([refine_fc_in_band(iq_b2l[i], float(fc0[i]), float(bw0[i]), **kw) for i in range(len(fc0))])
