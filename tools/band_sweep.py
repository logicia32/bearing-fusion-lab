#!/usr/bin/env python3
"""エンベロープ解析の共振帯候補を掃引して比較する。

diagnose_vib.py の BAND はここの結果を見て固定した。前作と同じく
「帯域の決め打ちがどれだけ結果を左右するか」を明示しておくための
スクリプト。判定は個体単位 (20 測定の多数決)。
"""

import numpy as np

from diagnose_vib import diagnose
from paderborn import BY_CODE, N_REP, available_codes, load

BANDS = [
    (500, 5_000),
    (1_000, 10_000),
    (2_000, 8_000),
    (5_000, 15_000),
    (10_000, 20_000),
    (20_000, 30_000),
]


def main() -> None:
    codes = [c for c in available_codes() if BY_CODE[c].group == "real"]
    healthy = [c for c in available_codes() if BY_CODE[c].group == "healthy"]
    print(f"対象: 実損傷 {len(codes)} 個体 (判定) + 健全 {len(healthy)} 個体 (床の確認)\n")
    header = f"{'帯域 [Hz]':<16}" + "".join(f"{c:>7}" for c in codes) + "   個体正解率  健全の平均スコア"
    print(header)
    for band in BANDS:
        marks, hits = [], 0
        for code in codes:
            votes = {"OR": 0, "IR": 0}
            for rep in range(1, N_REP + 1):
                d = diagnose(load(code, rep), band=band)
                votes[max(d["scores"], key=d["scores"].get)] += 1
            best = max(votes, key=votes.get)
            ok = best == BY_CODE[code].element
            hits += ok
            marks.append("✓" if ok else "✗")
        h_scores = []
        for code in healthy:
            for rep in range(1, N_REP + 1):
                d = diagnose(load(code, rep), band=band)
                h_scores.append(max(d["scores"].values()))
        h_mean = np.mean(h_scores) if h_scores else float("nan")
        label = f"{band[0]/1000:g}-{band[1]/1000:g} kHz"
        print(f"{label:<16}" + "".join(f"{m:>7}" for m in marks)
              + f"   {hits}/{len(codes)}      {h_mean:6.1f} dB")


if __name__ == "__main__":
    main()
