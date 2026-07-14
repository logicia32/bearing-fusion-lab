#!/usr/bin/env python3
"""Paderborn (KAt) ベアリングデータの取得と展開。

公式サイトから個体ごとの RAR (各 ~160MB) を取得し、基準運転条件
N15_M07_F10 の 20 測定と fact sheet PDF だけを展開する。
全条件を展開すると ~16GB になるため、既定では基準条件に絞っている。

データは CC BY-NC 4.0 (非商用限定)。再配布はしない (このリポジトリには
スクリプトのみ)。展開には unrar コマンドが必要 (例: apt install unrar,
または https://www.rarlab.com/rar_add.htm の unrar。GPL 版 unrar-free は
RAR5 形式を展開できないことがあるので non-free 版を推奨)。

使い方:
  python download_paderborn.py            # 既定: 健全 6 + 実損傷 11 + 複合 3 = 20 個体
  python download_paderborn.py K001 KI04  # 個体を指定
"""

import shutil
import subprocess
import sys
from pathlib import Path
from urllib.request import Request, urlopen

from paderborn import BASE_CONDITION, DATA_DIR, MANIFEST

BASE_URL = "https://groups.uni-paderborn.de/kat/BearingDataCenter"
CHUNK = 1 << 20
RAR_MAGIC = b"Rar!"


def find_unrar() -> str:
    for name in ("unrar", "unrar-free"):
        path = shutil.which(name)
        if path:
            if name == "unrar-free":
                print("注意: unrar-free は RAR5 形式を展開できないことがあります"
                      " (失敗する場合は non-free 版 unrar を導入してください)")
            return path
    sys.exit("unrar が見つかりません。apt install unrar などで導入してください。")


def download(code: str, data_dir: Path) -> Path:
    dst = data_dir / f"{code}.rar"
    if dst.exists() and dst.stat().st_size > 0:
        with open(dst, "rb") as f:
            if f.read(4) == RAR_MAGIC:
                return dst
        print(f"  {dst.name} が RAR でないため取得し直します")
        dst.unlink()
    url = f"{BASE_URL}/{code}.rar"
    tmp = dst.with_suffix(".rar.part")
    print(f"  取得 {url}")
    req = Request(url, headers={"User-Agent": "Mozilla/5.0"})
    try:
        with urlopen(req, timeout=60) as resp, open(tmp, "wb") as f:
            expected = int(resp.headers.get("Content-Length", 0))
            got = 0
            while chunk := resp.read(CHUNK):
                f.write(chunk)
                got += len(chunk)
        if expected and got != expected:
            raise IOError(f"サイズ不一致: {got} != {expected}")
        with open(tmp, "rb") as f:
            if f.read(4) != RAR_MAGIC:
                raise IOError("RAR ヘッダでない (エラーページの可能性)")
        tmp.rename(dst)
    finally:
        tmp.unlink(missing_ok=True)
    return dst


def extract(code: str, rar: Path, data_dir: Path, unrar: str,
            condition: str = BASE_CONDITION) -> None:
    want = [f"{code}/{condition}_{code}_*.mat", f"{code}/{code}.pdf"]
    n_have = len(list((data_dir / code).glob(f"{condition}_{code}_*.mat"))) \
        if (data_dir / code).is_dir() else 0
    if n_have >= 20:
        return
    print(f"  展開 {rar.name} -> {code}/ ({condition} のみ)")
    subprocess.run([unrar, "x", "-inul", "-o+", str(rar), *want],
                   cwd=data_dir, check=True)


def main() -> None:
    codes = sys.argv[1:] or [b.code for b in MANIFEST]
    unknown = set(codes) - {b.code for b in MANIFEST}
    if unknown:
        sys.exit(f"台帳にないコード: {sorted(unknown)}")
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    unrar = find_unrar()
    for code in codes:
        print(code)
        rar = download(code, DATA_DIR)
        extract(code, rar, DATA_DIR, unrar)
    print("完了")


if __name__ == "__main__":
    main()
