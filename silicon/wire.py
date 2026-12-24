"""Binary wire format ("KALMAN01") packer/unpacker shared by ARM64, C, and Python oracles."""

from __future__ import annotations

import pathlib
import struct
from dataclasses import dataclass

import numpy as np

KALMAN_MAGIC = 0x31304E414D4C414B  # b"KALMAN01" little-endian


@dataclass(frozen=True)
class StateSpaceParams:
    """Linear Gaussian state-space system matrices (Koopman & Durbin 2000).

    y_t     = Z * alpha_t + d + eps_t,   eps_t ~ N(0, diag(H))
    alpha_{t+1} = T_mat * alpha_t + c + eta_t, eta_t ~ N(0, Q_star)
    alpha_1 ~ N(a1, P1)
    """

    Z: np.ndarray       # (p, m)
    d: np.ndarray       # (p,)
    H: np.ndarray       # (p,) diagonal measurement variance
    T_mat: np.ndarray   # (m, m)
    c: np.ndarray       # (m,)
    Q_star: np.ndarray  # (m, m) = R Q R^T
    a1: np.ndarray      # (m,)
    P1: np.ndarray      # (m, m)

    def pack_bytes(self, p: int, m: int) -> bytes:
        parts = [
            np.ascontiguousarray(self.Z, dtype=np.float64).reshape(p, m),
            np.ascontiguousarray(self.d, dtype=np.float64).reshape(p),
            np.ascontiguousarray(self.H, dtype=np.float64).reshape(p),
            np.ascontiguousarray(self.T_mat, dtype=np.float64).reshape(m, m),
            np.ascontiguousarray(self.c, dtype=np.float64).reshape(m),
            np.ascontiguousarray(self.Q_star, dtype=np.float64).reshape(m, m),
            np.ascontiguousarray(self.a1, dtype=np.float64).reshape(m),
            np.ascontiguousarray(self.P1, dtype=np.float64).reshape(m, m),
        ]
        return b"".join(arr.tobytes() for arr in parts)


def write_problem_bin(
    path: pathlib.Path,
    Y: np.ndarray,
    params_list: list[StateSpaceParams],
    mode: int = 0,
) -> pathlib.Path:
    """Serialize observations Y (T, p) and 1+ parameter blocks to KALMAN01 binary format."""
    Y64 = np.ascontiguousarray(Y, dtype=np.float64)
    if Y64.ndim == 1:
        Y64 = Y64[:, None]
    T, p = Y64.shape
    m = int(np.asarray(params_list[0].a1).shape[0])
    n_evals = len(params_list)
    if mode == 0 and n_evals != 1:
        raise ValueError("mode=0 requires exactly 1 parameter block")

    hdr = struct.pack("<8Q", KALMAN_MAGIC, T, p, m, mode, n_evals, 0, 0)
    payload = bytearray(hdr)
    payload.extend(Y64.tobytes())
    for prm in params_list:
        payload.extend(prm.pack_bytes(p, m))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(bytes(payload))
    return path


def read_mode0_output(path: pathlib.Path) -> dict:
    """Read Mode 0 (full filter + smoother) output binary."""
    raw = path.read_bytes()
    loglik, n_obs, T, p, m, compute_ns = struct.unpack_from("<d5Q", raw, 0)
    arr = np.frombuffer(raw, dtype=np.float64, offset=48)
    off = 0
    a_filt = arr[off : off + T * m].reshape(T, m).copy()
    off += T * m
    a_smooth = arr[off : off + T * m].reshape(T, m).copy()
    off += T * m
    v_innov = arr[off : off + T * p].reshape(T, p).copy()
    off += T * p
    F_var = arr[off : off + T * p].reshape(T, p).copy()
    return {
        "loglik": float(loglik),
        "n_obs": int(n_obs),
        "T": int(T),
        "p": int(p),
        "m": int(m),
        "compute_ns": int(compute_ns),
        "a_filt": a_filt,
        "a_smooth": a_smooth,
        "v_innov": v_innov,
        "F_var": F_var,
    }


def read_mode1_output(path: pathlib.Path) -> dict:
    """Read Mode 1 (batch parameter sweep) output binary."""
    raw = path.read_bytes()
    n_evals, T, p, compute_ns = struct.unpack_from("<4Q", raw, 0)
    logliks = np.frombuffer(raw, dtype=np.float64, offset=32, count=n_evals).copy()
    return {
        "n_evals": int(n_evals),
        "T": int(T),
        "p": int(p),
        "compute_ns": int(compute_ns),
        "logliks": logliks,
    }
