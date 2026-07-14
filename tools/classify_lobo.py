#!/usr/bin/env python3
"""個体またぎ (leave-one-bearing-out) の正直評価。

対象: 健全 6 + 実損傷 11 (外輪 5・内輪 6) = 17 個体、3 クラス。
複合損傷 KB は本編から外す (単一故障仮定の外側なので補足で扱う)。

評価は 2 通り:
  ランダム 5-fold — 窓を個体と無関係に混ぜる (前作で示したリークあり)
  LOBO           — 1 個体を丸ごとテストに出し、残り 16 個体で訓練。
                   同じ個体の窓・測定が訓練とテストに割れることはない。

特徴量 3 系統 x センサ (振動のみ / 電流のみ / 融合) を同じ分類器
(ロジスティック回帰) で比較する。
"""

import sys

import numpy as np
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import StratifiedKFold, cross_val_score

from features_pb import SEED, extract, make_clf
from paderborn import BY_CODE, MANIFEST, N_REP, available_codes, load

CLASSES = ["none", "OR", "IR"]

SENSOR_SETS = {
    "振動": ["vib_A", "vib_B", "vib_C"],
    "電流": ["cur_A", "cur_B", "cur_C"],
}
FAMILIES = {
    "A: 時間統計": ["vib_A", "cur_A"],
    "B: 物理特徴": ["vib_B", "cur_B"],
    "C: 帯域エネルギー": ["vib_C", "cur_C"],
}


def build():
    codes = [c for c in available_codes()
             if BY_CODE[c].group in ("healthy", "real")]
    if not codes:
        sys.exit("展開済みデータがありません。先に python download_paderborn.py を実行してください。")
    feats, labels, groups = [], [], []
    for code in codes:
        cls = BY_CODE[code].element if BY_CODE[code].group == "real" else "none"
        for rep in range(1, N_REP + 1):
            for w in extract(load(code, rep)):
                feats.append(w)
                labels.append(cls)
                groups.append(code)
    y = np.array(labels)
    g = np.array(groups)
    print(f"窓データセット: {len(feats)} 窓, 個体 {len(codes)}, "
          f"クラス内訳 {dict(zip(*np.unique(y, return_counts=True)))}")
    return feats, y, g, codes


def matrix(feats: list[dict], keys: list[str]) -> np.ndarray:
    return np.array([[v for k in keys for v in w[k]] for w in feats])


def eval_random(X, y) -> float:
    cv = StratifiedKFold(5, shuffle=True, random_state=SEED)
    return cross_val_score(make_clf(), X, y, cv=cv).mean()


def eval_lobo(X, y, g, codes):
    y_pred = np.empty_like(y)
    for code in codes:
        m = g == code
        clf = make_clf().fit(X[~m], y[~m])
        y_pred[m] = clf.predict(X[m])
    acc = float((y_pred == y).mean())
    per_bearing = {c: float((y_pred[g == c] == y[g == c]).mean()) for c in codes}
    cm = confusion_matrix(y, y_pred, labels=CLASSES)
    # 個体単位の多数決 (現場の装置が最終的に出す判定の単位)
    vote_hits = 0
    for code in codes:
        m = g == code
        vals, counts = np.unique(y_pred[m], return_counts=True)
        vote_hits += vals[np.argmax(counts)] == y[m][0]
    return acc, per_bearing, cm, int(vote_hits)


def main() -> None:
    feats, y, g, codes = build()

    combos = {}
    for name, keys in [("振動", ["vib_A"]), ("電流", ["cur_A"]),
                       ("融合", ["vib_A", "cur_A"])]:
        combos[(name, "A: 時間統計")] = keys
    for name, keys in [("振動", ["vib_B"]), ("電流", ["cur_B"]),
                       ("融合", ["vib_B", "cur_B"])]:
        combos[(name, "B: 物理特徴")] = keys
    for name, keys in [("振動", ["vib_C"]), ("電流", ["cur_C"]),
                       ("融合", ["vib_C", "cur_C"])]:
        combos[(name, "C: 帯域エネルギー")] = keys

    print(f"\n{'センサ':<4} {'特徴量':<14} {'ランダム5-fold':>12} {'LOBO':>8} {'個体多数決':>8}")
    results = {}
    for (sensor, family), keys in combos.items():
        X = matrix(feats, keys)
        r = eval_random(X, y)
        l, per, cm, votes = eval_lobo(X, y, g, codes)
        results[(sensor, family)] = (r, l, per, cm)
        print(f"{sensor:<4} {family:<14} {r:>11.1%} {l:>8.1%} {votes:>5}/{len(codes)}")

    for sensor, family in [("振動", "B: 物理特徴"), ("振動", "C: 帯域エネルギー"),
                           ("電流", "C: 帯域エネルギー"),
                           ("融合", "C: 帯域エネルギー")]:
        r, l, per, cm = results[(sensor, family)]
        print(f"\n--- {sensor} x {family} LOBO {l:.1%}")
        print(f"    混同行列 (行=真値 列=予測 {CLASSES})")
        for cls, row in zip(CLASSES, cm):
            print(f"      {cls:<5} {row}")
        worst = sorted(per.items(), key=lambda kv: kv[1])[:5]
        print("    個体別ワースト:",
              ", ".join(f"{c} {a:.0%}" for c, a in worst))


if __name__ == "__main__":
    main()
