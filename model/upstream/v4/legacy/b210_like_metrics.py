import numpy as np


def quasi_rho(s_hat_b2l, s_ref_b2l, block_len=64):
    zh = s_hat_b2l[:, 0].astype(np.float64) + 1j * s_hat_b2l[:, 1].astype(np.float64)
    zr = s_ref_b2l[:, 0].astype(np.float64) + 1j * s_ref_b2l[:, 1].astype(np.float64)
    n, L = zh.shape
    nb = L // block_len
    zh_b = zh[:, : nb * block_len].reshape(n, nb, block_len)
    zr_b = zr[:, : nb * block_len].reshape(n, nb, block_len)
    nh = np.sqrt(np.maximum(np.sum(np.abs(zh_b) ** 2, axis=(1, 2)), 1e-18))
    nr = np.sqrt(np.maximum(np.sum(np.abs(zr_b) ** 2, axis=(1, 2)), 1e-18))
    bi = np.sum(zh_b * np.conj(zr_b), axis=2)
    return np.sum(np.abs(bi), axis=1) / (nh * nr)
