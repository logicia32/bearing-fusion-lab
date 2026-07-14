#!/usr/bin/env python3
"""電流に何が見えるかを、事前に決めた 3 つの見方だけで観察する。

「見えるまで特徴を掘る」ことを避けるため、見方は結果を見る前に
以下へ固定した。いずれもベアリング故障の電流診断 (MCSA) の教科書的な
最小構成で、凝った特徴設計はしない。

  1. 電流スペクトルそのもの — 何が支配的かを確認する
     (基本波 100Hz とその高調波、インバータ由来の床)。
  2. 電流の振幅復調 — 1kHz 低域通過 -> Hilbert エンベロープ。
     キズ -> トルク変動 -> 電流の振幅変調、という経路を想定し、
     変調スペクトルに欠陥周波数が立つかを振動と同じ harmonic_score
     で点数化する。
  3. Park ベクトルの大きさ (EPVA) — 2 相から第 3 相を補完
     (三相和ゼロを仮定) して Park 変換し、ベクトル長のスペクトルを
     見る。理想的な対称三相なら基本波が消え、変調成分が直接残る。
"""

import sys

import numpy as np
from scipy.signal import butter, hilbert, sosfiltfilt, welch

from diagnose_vib import harmonic_score
from paderborn import (BY_CODE, FS, F_ELECTRIC, FTF_ORDER, N_REP, ORDERS,
                       Record, available_codes, load)

LP_CUT = 1_000.0   # 復調前の低域通過 [Hz] (基本波と変調側帯波を残す)
NPERSEG = 1 << 17


def _lowpass(x: np.ndarray, fs: float = FS, cut: float = LP_CUT) -> np.ndarray:
    sos = butter(4, cut, btype="lowpass", fs=fs, output="sos")
    return sosfiltfilt(sos, x)


def current_spectrum(rec: Record) -> tuple[np.ndarray, np.ndarray]:
    return welch(rec.cur1, fs=FS, nperseg=NPERSEG)


def am_envelope_spectrum(rec: Record) -> tuple[np.ndarray, np.ndarray]:
    env = np.abs(hilbert(_lowpass(rec.cur1)))
    env -= env.mean()
    return welch(env, fs=FS, nperseg=NPERSEG)


def park_modulus_spectrum(rec: Record) -> tuple[np.ndarray, np.ndarray]:
    i1, i2 = _lowpass(rec.cur1), _lowpass(rec.cur2)
    i3 = -(i1 + i2)                      # 三相和ゼロを仮定して補完
    i_alpha = (2 * i1 - i2 - i3) / 3.0   # Clarke 変換
    i_beta = (i2 - i3) / np.sqrt(3.0)
    mod = np.hypot(i_alpha, i_beta)
    mod -= mod.mean()
    return welch(mod, fs=FS, nperseg=NPERSEG)


def _scores(f: np.ndarray, pxx: np.ndarray, f_shaft: float) -> dict:
    out = {k: harmonic_score(f, pxx, o * f_shaft, f_shaft=f_shaft)
           for k, o in ORDERS.items()}
    out["FTF"] = harmonic_score(f, pxx, FTF_ORDER * f_shaft, n_harm=1)
    return out


def main() -> None:
    if not available_codes():
        sys.exit("展開済みデータがありません。先に python download_paderborn.py を実行してください。")
    print(f"見方 2: 低域通過 {LP_CUT:.0f}Hz -> 包絡 / 見方 3: Park ベクトル長。"
          f"各個体 {N_REP} 測定の平均\n")
    print(f"{'code':<6} {'真値':<6} "
          f"{'AM復調 OR/IR/FTF [dB]':>24} {'EPVA OR/IR/FTF [dB]':>22}   "
          f"AM argmax / EPVA argmax")
    for code in available_codes():
        b = BY_CODE[code]
        acc = {"am": {"OR": [], "IR": [], "FTF": []},
               "pk": {"OR": [], "IR": [], "FTF": []}}
        for rep in range(1, N_REP + 1):
            rec = load(code, rep)
            f_shaft = rec.rpm / 60.0
            for key, spec in (("am", am_envelope_spectrum),
                              ("pk", park_modulus_spectrum)):
                f, pxx = spec(rec)
                for k, v in _scores(f, pxx, f_shaft).items():
                    acc[key][k].append(v)
        m = {key: {k: np.mean(v) for k, v in d.items()} for key, d in acc.items()}
        am_best = max(("OR", "IR"), key=lambda k: m["am"][k])
        pk_best = max(("OR", "IR"), key=lambda k: m["pk"][k])
        print(f"{code:<6} {b.element or 'none':<6} "
              f"{m['am']['OR']:>7.1f}/{m['am']['IR']:>5.1f}/{m['am']['FTF']:>5.1f}"
              f"  {m['pk']['OR']:>7.1f}/{m['pk']['IR']:>5.1f}/{m['pk']['FTF']:>5.1f}"
              f"      -> {am_best} / {pk_best}")
    rec = load(available_codes()[0], 1)
    f, pxx = current_spectrum(rec)
    mmask = (f >= 5) & (f <= 500)
    idx = np.argsort(pxx[mmask])[::-1][:5]
    print(f"\n参考 (見方 1) {rec.code} rep1 の電流スペクトル上位: "
          + ", ".join(f"{f[mmask][i]:.1f}Hz" for i in idx))


if __name__ == "__main__":
    main()
