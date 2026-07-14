#!/usr/bin/env python3
"""窓特徴量と分類器の共通部品 (leave-one-bearing-out 評価用)。

前作 (CWRU) と同じ 3 系統を、振動と電流それぞれに適用する:
  A: 時間統計 4 個 (log RMS / 尖度 / クレストファクタ / log p2p)
  B: 物理特徴 (欠陥次数の harmonic_score)
  C: 帯域エネルギー 16 個 (log バンドパワー)

窓は 1 秒・重なりなし。1 測定 (約 4 秒) から 4 窓、1 個体 80 窓。
物理特徴の分解能は 1Hz で、BPFO (76.3Hz) と軸 3 次 (75.0Hz) は
隣接ビンになる。diagnose_vib.harmonic_score の軸高調波ガードで
軸ビンを除外して計算するが、窓のスペクトル漏れまでは防げない
(分離は完全ではない。記事の「省いていること」参照)。
物理特徴の個数は振動 3 (OR/IR/FTF) に対し電流 6 (AM 復調と EPVA の
2 通り x 3)。センサ比較としては電流側に多めに持たせている。
"""

import numpy as np
from scipy.signal import butter, hilbert, periodogram, sosfiltfilt, welch
from scipy.stats import kurtosis
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from diagnose_vib import BAND, harmonic_score
from paderborn import FS, FTF_ORDER, ORDERS, Record

WIN = FS          # 1 秒窓
N_WIN = 4         # 1 測定から使う窓数
SEED = 20260714

_SOS_VIB = butter(4, BAND, btype="bandpass", fs=FS, output="sos")
_SOS_LP = butter(4, 1_000.0, btype="lowpass", fs=FS, output="sos")


def windows(x: np.ndarray, n: int = N_WIN) -> list[np.ndarray]:
    # フィルタは窓単位でかける (窓端の過渡は次数 4 の IIR で数百サンプル、
    # 1 秒窓 64,000 点に対して 1% 未満なので許容し、前作と処理順をそろえる)
    return [x[i * WIN:(i + 1) * WIN] for i in range(min(n, x.size // WIN))]


def feats_naive(w: np.ndarray) -> list[float]:
    w = w - w.mean()
    rms = np.sqrt(np.mean(w ** 2))
    return [np.log10(rms + 1e-30),
            kurtosis(w),
            np.abs(w).max() / (rms + 1e-30),
            np.log10(np.ptp(w) + 1e-30)]


def feats_bands(w: np.ndarray, n_bands: int = 16) -> list[float]:
    f, pxx = welch(w, fs=FS, nperseg=4096)
    edges = np.linspace(0, f[-1], n_bands + 1)
    return [np.log10(pxx[(f >= lo) & (f < hi)].sum() + 1e-30)
            for lo, hi in zip(edges[:-1], edges[1:])]


def _env_scores(env: np.ndarray, f_shaft: float, orders: dict) -> list[float]:
    env = env - env.mean()
    f, pxx = periodogram(env, fs=FS)      # 1 秒窓 -> 1Hz/bin
    out = [harmonic_score(f, pxx, o * f_shaft, f_shaft=f_shaft)
           for o in orders.values()]
    out.append(harmonic_score(f, pxx, FTF_ORDER * f_shaft, n_harm=1))
    return out


def feats_physics_vib(w: np.ndarray, f_shaft: float) -> list[float]:
    """振動: 共振帯エンベロープの OR/IR/FTF スコア (3 個)。"""
    env = np.abs(hilbert(sosfiltfilt(_SOS_VIB, w)))
    return _env_scores(env, f_shaft, ORDERS)


def feats_physics_cur(w1: np.ndarray, w2: np.ndarray,
                      f_shaft: float) -> list[float]:
    """電流: AM 復調と EPVA の OR/IR/FTF スコア (6 個)。"""
    i1 = sosfiltfilt(_SOS_LP, w1)
    i2 = sosfiltfilt(_SOS_LP, w2)
    am = np.abs(hilbert(i1))
    i3 = -(i1 + i2)
    alpha = (2 * i1 - i2 - i3) / 3.0
    beta = (i2 - i3) / np.sqrt(3.0)
    park = np.hypot(alpha, beta)
    return (_env_scores(am, f_shaft, ORDERS)
            + _env_scores(park, f_shaft, ORDERS))


def extract(rec: Record) -> list[dict]:
    """1 測定 -> 窓ごとの特徴量セット一式。"""
    f_shaft = rec.rpm / 60.0
    out = []
    for wv, w1, w2 in zip(windows(rec.vib), windows(rec.cur1), windows(rec.cur2)):
        out.append({
            "vib_A": feats_naive(wv),
            "vib_B": feats_physics_vib(wv, f_shaft),
            "vib_C": feats_bands(wv),
            "cur_A": feats_naive(w1),
            "cur_B": feats_physics_cur(w1, w2, f_shaft),
            "cur_C": feats_bands(w1),
        })
    return out


def make_clf():
    return make_pipeline(StandardScaler(),
                         LogisticRegression(max_iter=5000, random_state=SEED))
