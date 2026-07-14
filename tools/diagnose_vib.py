#!/usr/bin/env python3
"""振動エンベロープ解析で実損傷の部位 (外輪/内輪) を言い当てる。

前作 (CWRU, bearing-diag-lab/tools/diagnose.py) と同じ型:
  帯域通過 -> Hilbert エンベロープ -> スペクトル -> 欠陥次数の
  1..3 次高調波スコア (ピーク/近傍床 dB) -> argmax。機械学習なし。

違いは対象が放電加工の人工キズではなく、寿命試験でできた実損傷
(疲労ピッチング・異物圧痕) であること。実損傷には転動体クラスは
存在しない (論文: 寿命試験 108 個で転動体損傷は観察されず) ため、
候補は OR/IR の 2 つ。健全個体はスコアの絶対値で別途確認する。
"""

import sys

import numpy as np
from scipy.signal import butter, hilbert, sosfiltfilt, welch

from paderborn import (BASE_CONDITION, FS, MANIFEST, N_REP, ORDERS, Record,
                       available_codes, load)

# 共振帯の決め打ち。最初の 1 個体 (KI04) を眺めた段階で決め、残りの個体を
# 見る前に固定した値。band_sweep.py の掃引は全結果が出たあとの事後検証で、
# そちらを見て選び直すことはしていない (11 個体相手の帯域選択は当てはめになる)。
BAND = (1_000.0, 10_000.0)
N_HARMONICS = 3
NPERSEG = 1 << 17            # 0.49 Hz/bin (4 秒レコードで約 3 セグメント)
SEARCH = 0.025               # 探索窓 ±2.5% (メーカー差 1-2% を吸収)


def envelope_spectrum(x: np.ndarray, fs: float = FS,
                      band: tuple = BAND) -> tuple[np.ndarray, np.ndarray]:
    sos = butter(4, band, btype="bandpass", fs=fs, output="sos")
    xf = sosfiltfilt(sos, x)
    env = np.abs(hilbert(xf))
    env -= env.mean()
    return welch(env, fs=fs, nperseg=NPERSEG)


SHAFT_GUARD = 0.7            # 軸の整数次高調波の除外半幅 [Hz]


def harmonic_score(f: np.ndarray, pxx: np.ndarray, f0: float,
                   n_harm: int = N_HARMONICS,
                   f_shaft: float | None = None) -> float:
    """f0 の 1..n 次高調波での (ピーク / ±15Hz 中央値床) を dB で平均。

    f_shaft を渡すと、軸の整数次高調波 ±SHAFT_GUARD Hz をピーク探索から
    除外する。6203 は BPFO が 3.05 次で軸 3 次のすぐ隣にあり (差 1.4Hz)、
    探索窓 ±2.5% が偏心・アンバランス由来の軸高調波を誤って拾うため。
    真の BPFO/BPFI は除外帯の外に残る (最小間隔 1.4Hz > 0.7Hz)。"""
    scores = []
    for k in range(1, n_harm + 1):
        target = k * f0
        half = max(1.0, SEARCH * target)
        m_search = (f >= target - half) & (f <= target + half)
        m_peak = m_search.copy()
        # 床は探索窓の外だけで取る。ガードで探索から外した軸ビンが
        # 床側に混入して床を持ち上げるのを防ぐ (レビュー指摘)
        m_floor = (f >= target - 15) & (f <= target + 15) & ~m_search
        if f_shaft:
            n_lo = int(np.floor((target - 15) / f_shaft))
            for n in range(max(1, n_lo), int(np.ceil((target + 15) / f_shaft)) + 1):
                guard = np.abs(f - n * f_shaft) <= SHAFT_GUARD
                m_peak &= ~guard
                m_floor &= ~guard   # 床側も軸ビンを除外 (回転数が変わっても成立するように)
        if not m_peak.any() or not m_floor.any():
            continue
        scores.append(10 * np.log10(pxx[m_peak].max() / np.median(pxx[m_floor])))
    # 全次数で探索窓が取れない場合は argmax で選ばれないよう -inf を返す
    return float(np.mean(scores)) if scores else float("-inf")


def diagnose(rec: Record, band: tuple = BAND) -> dict:
    f_shaft = rec.rpm / 60.0
    f, pxx = envelope_spectrum(rec.vib, band=band)
    scores = {k: harmonic_score(f, pxx, o * f_shaft, f_shaft=f_shaft)
              for k, o in ORDERS.items()}
    return {"code": rec.code, "rep": rec.rep, "f_shaft": f_shaft, "scores": scores}


def main() -> None:
    codes = available_codes()
    if not codes:
        sys.exit("展開済みデータがありません。先に python download_paderborn.py を実行してください。")
    by_code = {b.code: b for b in MANIFEST}
    print(f"帯域 {BAND[0]:.0f}-{BAND[1]:.0f} Hz, 基準条件 {BASE_CONDITION}, "
          f"各個体 {N_REP} 測定の平均\n")
    print(f"{'code':<6} {'真値':<6} {'OR score':>9} {'IR score':>9}   判定 (20 測定の内訳)")
    hits = total = 0
    for code in codes:
        b = by_code[code]
        or_s, ir_s, votes = [], [], {"OR": 0, "IR": 0}
        for rep in range(1, N_REP + 1):
            d = diagnose(load(code, rep))
            or_s.append(d["scores"]["OR"])
            ir_s.append(d["scores"]["IR"])
            votes[max(d["scores"], key=d["scores"].get)] += 1
        best = max(votes, key=votes.get)
        truth = b.element
        mark = ""
        if b.group in ("real", "combined") and truth in ("OR", "IR"):
            total += 1
            ok = best == truth
            hits += ok
            mark = "✓" if ok else f"✗ (正解 {truth})"
        print(f"{code:<6} {truth or 'none':<6} {np.mean(or_s):>8.1f}dB "
              f"{np.mean(ir_s):>8.1f}dB   -> {best} "
              f"(OR {votes['OR']}/IR {votes['IR']}) {mark}")
    if total:
        print(f"\n実損傷 {total} 個体中 {hits} 個体正解 (argmax、しきい値なし)")


if __name__ == "__main__":
    main()
