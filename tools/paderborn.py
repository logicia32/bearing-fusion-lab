#!/usr/bin/env python3
"""Paderborn (KAt) ベアリングデータのローダ。

データ出典: Paderborn University, KAt Bearing DataCenter (CC BY-NC 4.0)
  https://mb.uni-paderborn.de/kat/forschung/bearing-datacenter
  非商用利用に限る (商用利用は原著者への問い合わせが必要)。再配布もしない。
論文: Lessmeier, Kimotho, Zimmer, Sextro,
  "Condition Monitoring of Bearing Damage in Electromechanical Drive
   Systems by Using Motor Current Signals of Electric Motors: A Benchmark
   Data Set for Data-Driven Classification", PHM Society European
   Conference 2016.

.mat の中身は struct 1 つ (変数名 = ファイル名)。フィールド Y に 7 チャネル:
  force (4kHz) / phase_current_1,2 (64kHz) / speed (4kHz) /
  temp_2_bearing_module (1Hz) / torque (4kHz) / vibration_1 (64kHz)
電流と振動は同期収録。各測定は約 4 秒。
"""

from dataclasses import dataclass
from pathlib import Path
import os

import numpy as np
import scipy.io as sio

DATA_DIR = Path(os.environ.get("PADERBORN_DATA_DIR",
                               Path(__file__).resolve().parent.parent / "data"))

FS = 64_000          # 電流・振動の共通サンプリング周波数
BASE_CONDITION = "N15_M07_F10"   # 1500rpm / 0.7Nm / 1000N (論文 Table 6 の基準)
N_REP = 20           # 各条件の測定本数

# ---------------------------------------------------------------------------
# 個体台帳: 論文 Table 5 (実損傷)・Table 7 (健全) の転記。
# element は「支配的な損傷部位」(論文 7.4 節のクラス割当と同じ)。
# extent は損傷レベル 1-3 (Table 2 の正規化尺度)。healthy は 0。
# KI04/KI14 などは combination "M" = 副次損傷の併発あり (fact sheet 参照)。
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Bearing:
    code: str
    group: str          # healthy / real / combined
    element: str        # none / OR / IR / IR+OR / OR+IR
    mode: str           # 主損傷モード
    combination: str    # S: 単一 / R: 反復 / M: 複数 (healthy は "")
    extent: int
    characteristic: str  # single point / distributed
    note: str = ""


MANIFEST = [
    # --- 健全 (Table 7: 慣らし運転時間) -----------------------------------
    Bearing("K001", "healthy", "none", "", "", 0, "", "run-in >50h"),
    Bearing("K002", "healthy", "none", "", "", 0, "", "run-in 19h"),
    Bearing("K003", "healthy", "none", "", "", 0, "", "run-in 1h"),
    Bearing("K004", "healthy", "none", "", "", 0, "", "run-in 5h"),
    Bearing("K005", "healthy", "none", "", "", 0, "", "run-in 10h"),
    Bearing("K006", "healthy", "none", "", "", 0, "", "run-in 16h"),
    # --- 実損傷・外輪 (寿命試験) ------------------------------------------
    Bearing("KA04", "real", "OR", "fatigue: pitting", "S", 1, "single point"),
    Bearing("KA15", "real", "OR", "plastic deform.: indentations", "S", 1, "single point"),
    Bearing("KA16", "real", "OR", "fatigue: pitting", "R", 2, "single point"),
    Bearing("KA22", "real", "OR", "fatigue: pitting", "S", 1, "single point"),
    Bearing("KA30", "real", "OR", "plastic deform.: indentations", "R", 1, "distributed"),
    # --- 実損傷・内輪 (寿命試験) ------------------------------------------
    Bearing("KI04", "real", "IR", "fatigue: pitting", "M", 1, "single point"),
    Bearing("KI14", "real", "IR", "fatigue: pitting", "M", 1, "single point"),
    Bearing("KI16", "real", "IR", "fatigue: pitting", "S", 3, "single point"),
    Bearing("KI17", "real", "IR", "fatigue: pitting", "R", 1, "single point"),
    Bearing("KI18", "real", "IR", "fatigue: pitting", "S", 2, "single point"),
    Bearing("KI21", "real", "IR", "fatigue: pitting", "S", 1, "single point"),
    # --- 実損傷・複合 (内外輪両方。本編の分類からは外し、補足で扱う) ------
    Bearing("KB23", "combined", "IR+OR", "fatigue: pitting", "M", 2, "single point"),
    Bearing("KB24", "combined", "IR+OR", "fatigue: pitting", "M", 3, "distributed"),
    Bearing("KB27", "combined", "OR+IR", "plastic deform.: indentations", "M", 1, "distributed"),
]

BY_CODE = {b.code: b for b in MANIFEST}

# 6203 の欠陥次数 (軸回転 = 1)。幾何式から計算。
# 転動体 (BSF) は載せていない: 寿命試験の実損傷に転動体クラスが
# 存在しないため (論文 3.2 節「rolling elements の損傷は観察されず」)。
# メーカー 3 社 (FAG/MTK/IBU) 混在で幾何がわずかに違い、次数は 1-2% ばらつく
# (論文 3 章)。ここでは Table 1 の FAG 幾何 (ピッチ円 28.55mm, 玉 8 個,
# 玉径 6.75mm, 接触角 0°) を代表値にし、探索窓 ±2.5% で吸収する。
_R = 6.75 / 28.55
ORDERS = {
    "OR": 4 * (1 - _R),          # BPFO = 3.054 (論文の検証値 76.25Hz/25Hz = 3.05)
    "IR": 4 * (1 + _R),          # BPFI = 4.946 (同 123.3Hz/25Hz = 4.93)
}
FTF_ORDER = 0.5 * (1 - _R)       # 保持器 0.382

F_ELECTRIC = 100.0               # 電流基本波 [Hz] @1500rpm (極対数 4 x 25Hz)


@dataclass
class Record:
    code: str
    condition: str
    rep: int
    vib: np.ndarray      # 64kHz
    cur1: np.ndarray     # 64kHz
    cur2: np.ndarray     # 64kHz
    rpm: float           # speed チャネルの平均 [rpm]
    fs: int = FS

    @property
    def bearing(self) -> Bearing:
        return BY_CODE[self.code]


def _channels(path: Path) -> dict:
    m = sio.loadmat(path, squeeze_me=False)
    key = [k for k in m if not k.startswith("__")]
    if len(key) != 1:
        raise ValueError(f"{path.name}: 変数が 1 個でない {key}")
    s = m[key[0]]
    if s.dtype.names is None or "Y" not in s.dtype.names:
        raise ValueError(f"{path.name}: struct に Y がない (fields={s.dtype.names})")
    Y = s[0, 0]["Y"]
    out = {}
    for i in range(Y.shape[1]):
        ch = Y[0, i]
        out[str(ch["Name"][0])] = np.asarray(ch["Data"], dtype=float).ravel()
    return out


def load(code: str, rep: int, condition: str = BASE_CONDITION,
         data_dir: Path = DATA_DIR) -> Record:
    path = data_dir / code / f"{condition}_{code}_{rep}.mat"
    ch = _channels(path)
    need = {"vibration_1", "phase_current_1", "phase_current_2", "speed"}
    missing = need - ch.keys()
    if missing:
        raise ValueError(f"{path.name}: チャネル欠落 {missing}")
    return Record(
        code=code, condition=condition, rep=rep,
        vib=ch["vibration_1"], cur1=ch["phase_current_1"],
        cur2=ch["phase_current_2"], rpm=float(np.mean(ch["speed"])),
    )


def available_codes(data_dir: Path = DATA_DIR,
                    condition: str = BASE_CONDITION) -> list[str]:
    """展開済み .mat が 20 本そろっている個体コードの一覧。"""
    codes = []
    for b in MANIFEST:
        n = len(list((data_dir / b.code).glob(f"{condition}_{b.code}_*.mat"))) \
            if (data_dir / b.code).is_dir() else 0
        if n >= N_REP:
            codes.append(b.code)
    return codes


def load_all(condition: str = BASE_CONDITION, groups: tuple = ("healthy", "real"),
             data_dir: Path = DATA_DIR):
    """本編サブセット (既定: 健全+実損傷) を測定単位で順に返す。"""
    for b in MANIFEST:
        if b.group not in groups:
            continue
        for rep in range(1, N_REP + 1):
            yield load(b.code, rep, condition, data_dir)


def main() -> None:
    print(f"data_dir = {DATA_DIR}")
    print(f"{'code':<6} {'group':<9} {'element':<6} {'extent':>6}  展開済み .mat")
    for b in MANIFEST:
        d = DATA_DIR / b.code
        n = len(list(d.glob(f"{BASE_CONDITION}_{b.code}_*.mat"))) if d.is_dir() else 0
        print(f"{b.code:<6} {b.group:<9} {b.element:<6} {b.extent:>6}  {n}/{N_REP}")
    codes = available_codes()
    print(f"\n基準条件 {BASE_CONDITION} がそろっている個体: {len(codes)} / {len(MANIFEST)}")
    if codes:
        rec = load(codes[0], 1)
        print(f"例: {rec.code} rep1  vib {rec.vib.size} 点, "
              f"cur {rec.cur1.size} 点, 実測 {rec.rpm:.1f} rpm")


if __name__ == "__main__":
    main()
