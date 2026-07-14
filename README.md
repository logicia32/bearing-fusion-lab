# bearing-fusion-lab

Paderborn 大学 KAt Bearing DataCenter の公開データ（寿命試験による実損傷ベアリング）を使って、振動と電流で故障の種別がどこまで見えるかを確かめる実験の置き場です。エンベロープ解析による部位特定と、個体をまたぐ評価（leave-one-bearing-out）での振動・電流・融合の比較をやっています。

解説記事: [モータの電流でベアリングの故障は見えるのか ―― 実損傷の公開データで振動と比べる](https://zenn.dev/logicia32/articles/2026-07-14-bearing-current-fusion)

![ランダム分割と個体またぎの比較。融合×帯域エネルギーは98.3%から45.2%へ落ち、振動×物理特徴の62.1%が最も高い](figures/fig3_lobo_bars.png)

## 使い方

```bash
pip install -r requirements.txt
cd tools
python download_paderborn.py   # 公式サイトから 20 個体分の RAR (計約 3.2GB) を取得し、基準条件のみ展開
python paderborn.py            # 読み込み検証 (個体台帳と展開状況を表示)
python diagnose_vib.py         # 振動エンベロープ + 幾何計算の argmax 判定
python observe_current.py      # 電流の観察 3 種 (生スペクトル / 振幅復調 / Park ベクトル長)
python classify_lobo.py        # leave-one-bearing-out で振動 vs 電流 vs 融合を比較
python make_figs.py            # 記事の図 3 枚を figures/ に生成
```

展開には unrar コマンドが必要です（GPL 版 unrar-free は RAR5 を展開できないことがあるため non-free 版を推奨）。

補助スクリプト:

| ファイル | 中身 |
|---|---|
| `band_sweep.py` | 共振帯 6 通りの事後掃引。採用帯域 (1-10kHz) は最初の 1 個体で固定した値で、掃引は検証用 |
| `features_pb.py` | 窓特徴量 3 系統 (時間統計 / 物理特徴 / 帯域エネルギー) と分類器の共通部品 |

## 主な結果

- 振動エンベロープ + 幾何計算の argmax: 実損傷 11 個体中 10 正解 (機械学習なし・しきい値なし)
- 個体またぎ (LOBO): 物理特徴が最も頑健。振動単独 62.1% (個体単位の多数決 13/17)、電流を足した融合でも 62.4% (14/17) とほぼ同じで、電流を足す効果は誤差の範囲
- 同じ特徴でもランダム分割なら 98.3% (融合 × 帯域エネルギー) が、個体またぎでは 45.2% に低下
- 電流単独は最高 32.1% で 3 クラスのあてずっぽう水準 (元論文はウェーブレット特徴 + アンサンブルで 93.3% を報告しており、素朴な構成では届かない、が正確なところ)

数字の意味と落とし穴は記事のほうに書いています。

## データについて

計測データは再配布していません。`download_paderborn.py` が公式サイトから直接取得します (`data/` は git 管理外)。データのライセンスは CC BY-NC 4.0 で、非商用利用に限られ、出典の引用が必要です。商用利用は原著者への問い合わせが必要です。

- 出典: [Paderborn University, KAt Bearing DataCenter](https://mb.uni-paderborn.de/kat/forschung/bearing-datacenter) (Chair of Design and Drive Technology, Paderborn University)
- 参考文献: C. Lessmeier, J. K. Kimotho, D. Zimmer and W. Sextro, "Condition Monitoring of Bearing Damage in Electromechanical Drive Systems by Using Motor Current Signals of Electric Motors: A Benchmark Data Set for Data-Driven Classification," European Conference of the Prognostics and Health Management Society, 2016.

## 動作環境

Python 3.10 以降。依存は numpy / scipy / scikit-learn / matplotlib のみです。`make_figs.py` の日本語ラベルには IPA ゴシックなどの日本語フォントが必要です。

## License

MIT (このリポジトリのコードのみ。データは上記のとおり CC BY-NC 4.0)
