#!/usr/bin/env python3
"""記事用の図を figures/ に生成する。

  fig1_vib_vs_current.png : 同じ個体を振動と電流 (EPVA) で見る 4 面対比
  fig2_score_matrix.png   : ハーモニックスコア行列 (17 個体 x OR/IR)
  fig3_lobo_bars.png      : ランダム分割 vs 個体またぎ (センサ x 特徴)

数字は全部この場で計算する (ハードコードしない)。
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from classify_lobo import build, eval_lobo, eval_random, matrix
from diagnose_vib import diagnose, envelope_spectrum
from observe_current import park_modulus_spectrum
from paderborn import BY_CODE, MANIFEST, N_REP, ORDERS, available_codes, load

plt.rcParams["font.family"] = ["IPAGothic", "IPAexGothic", "Noto Sans CJK JP", "sans-serif"]
plt.rcParams["axes.unicode_minus"] = False

FIG_DIR = Path(__file__).resolve().parent.parent / "figures"

LINE_STYLE = {
    "OR": dict(color="tab:blue", ls="--"),
    "IR": dict(color="tab:red", ls="--"),
}
LINE_NAME = {"OR": "BPFO (外輪)", "IR": "BPFI (内輪)"}


def _panel(ax, f, pxx, f_shaft, title):
    m = (f >= 2) & (f <= 200)
    db = 10 * np.log10(pxx[m] / np.median(pxx[m]))
    ax.plot(f[m], db, color="0.25", lw=0.8)
    for key, order in ORDERS.items():
        ax.axvline(order * f_shaft, lw=1.4, label=LINE_NAME[key], **LINE_STYLE[key])
    ax.set_ylabel("dB")
    ax.set_title(title, fontsize=10)
    ax.set_xlim(0, 200)
    ax.set_ylim(bottom=-5)


def fig1_contrast() -> None:
    panels = [
        ("K001", "正常"),
        ("KA16", "外輪ピッチング 損傷級2"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(11, 6.5), sharex=True)
    for j, (code, name) in enumerate(panels):
        rec = load(code, 1)
        f_shaft = rec.rpm / 60.0
        f, pxx = envelope_spectrum(rec.vib)
        _panel(axes[0, j], f, pxx, f_shaft, f"振動エンベロープ  {name} ({code})")
        f, pxx = park_modulus_spectrum(rec)
        _panel(axes[1, j], f, pxx, f_shaft, f"電流 Park ベクトル長  {name} ({code})")
    axes[0, 0].legend(loc="upper right", fontsize=8, ncol=2)
    for ax in axes[1]:
        ax.set_xlabel("周波数 [Hz]")
    fig.suptitle("同じベアリングを振動と電流で見る (破線 = 幾何から計算した欠陥周波数の 1 次)",
                 fontsize=11)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig1_vib_vs_current.png", dpi=150)
    plt.close(fig)
    print("fig1 done")


def fig2_scores() -> None:
    codes = [c for c in available_codes()
             if BY_CODE[c].group in ("healthy", "real")]
    score_keys = ["OR", "IR"]
    mat = np.zeros((2, len(codes)))
    for j, code in enumerate(codes):
        acc = []
        for rep in range(1, N_REP + 1):
            s = diagnose(load(code, rep))["scores"]
            acc.append([s[k] for k in score_keys])
        mat[:, j] = np.mean(acc, axis=0)

    fig, ax = plt.subplots(figsize=(11, 2.9))
    im = ax.imshow(mat, aspect="auto", cmap="viridis")
    ax.set_xticks(range(len(codes)), codes, rotation=30, ha="right")
    ax.set_yticks(range(2), ["OR スコア\n(BPFO)", "IR スコア\n(BPFI)"])
    for j, code in enumerate(codes):
        top = int(np.argmax(mat[:, j]))
        for i in range(2):
            ax.text(j, i, f"{mat[i, j]:.0f}", ha="center", va="center",
                    fontsize=9,
                    color="white" if mat[i, j] < mat.max() * 0.6 else "black",
                    fontweight="bold" if i == top else "normal")
        truth = {"healthy": None, "real": {"OR": 0, "IR": 1}.get(BY_CODE[code].element)}[
            BY_CODE[code].group]
        ec = "white" if truth is None or top == truth else "red"
        ax.add_patch(plt.Rectangle((j - 0.5, top - 0.5), 1, 1, fill=False,
                                   ec=ec, lw=2, clip_on=False))
    ax.set_title("ハーモニックスコア (基準条件 20 測定の平均, dB)。枠 = argmax 判定 (赤枠 = 誤り)",
                 fontsize=10)
    fig.colorbar(im, ax=ax, label="dB", pad=0.01)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig2_score_matrix.png", dpi=150)
    plt.close(fig)
    print("fig2 done")


def fig3_lobo() -> None:
    feats, y, g, codes = build()
    sets = [
        ("振動\n物理特徴", ["vib_B"]),
        ("振動\n帯域エネルギー", ["vib_C"]),
        ("電流\n帯域エネルギー", ["cur_C"]),
        ("融合\n帯域エネルギー", ["vib_C", "cur_C"]),
    ]
    rand_acc, lobo_acc = [], []
    for _, keys in sets:
        X = matrix(feats, keys)
        rand_acc.append(eval_random(X, y))
        lobo_acc.append(eval_lobo(X, y, g, codes)[0])

    x = np.arange(len(sets))
    w = 0.36
    fig, ax = plt.subplots(figsize=(8.5, 4.2))
    b1 = ax.bar(x - w / 2, rand_acc, w, label="ランダム分割 (リークあり)",
                color="tab:orange")
    b2 = ax.bar(x + w / 2, lobo_acc, w, label="個体またぎ (正直)",
                color="tab:blue")
    for bars in (b1, b2):
        for b in bars:
            ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.01,
                    f"{b.get_height():.1%}", ha="center", fontsize=9)
    ax.axhline(1 / 3, color="0.4", ls=":", lw=1)
    ax.text(3.42, 1 / 3 + 0.015, "あてずっぽう\n(3 クラス)", fontsize=7,
            ha="left", va="bottom", color="0.3")
    ax.set_xticks(x, [n for n, _ in sets])
    ax.set_ylim(0, 1.25)
    ax.set_ylabel("正解率")
    ax.set_title("センサを足しても、正直な評価では上がらない", fontsize=11)
    ax.legend(loc="upper right", fontsize=9)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig3_lobo_bars.png", dpi=150)
    plt.close(fig)
    print("fig3 done")


def main() -> None:
    FIG_DIR.mkdir(exist_ok=True)
    fig1_contrast()
    fig2_scores()
    fig3_lobo()


if __name__ == "__main__":
    main()
