"""接回去（M）：设计稿（docs/gen2/rejoin.md 前半）和登记里写死的数、各批清单，都是跑批这边用的。只用标准库。核对那边另有一份，从设计原文和旧记录里推，见 rejoin_stats.py。

  off  不换第一口，顺着滑照旧开着，L 每条前 10 个，110 局；除了多记的，应当和 L 逐位相同
  one  接回去：L 的 1,100 个停点，停法照 L 的顺着停，继续以后第一次采样喂停点那两帧
清单照 L 的 plan.json，一个字段都不改，文件名也照旧；唯一的键是"批/文件名"。
"""
import json
from pathlib import Path

DOC, DESIGN_SHA256, DESIGN_BYTES = "docs/gen2/rejoin.md", "0c054c3ae8a5edf58e6c1e59148c8e2fc43f98c9236842d62eea0b9b671a7b7f", 14161
OUT, L = "runs/gen2_rejoin", "runs/gen2_coast/one"
SEALS = {"F": ("runs/gen2_coast_seal_F.sha256", 2201), "L": ("runs/gen2_rejoin_seal_L.sha256", 1101), "A": ("runs/gen2_rejoin_seal_A.sha256", 1100)}      # 旧记录的封存清单，各几个文件
SEAL_SHA = {"F": "fd87edb99a630bef3177c514d418666ef84c881e7bbd7e07512a23a47800329c", "L": "54546ae1ebe6d0821284d10b745201096c9c6a84dc3bbdd74c985ca757bfd011", "A": "d9c803603c45a60a62bf9100d6f07a146bf145c10b0e4b81356c8bf338d8a689"}      # 清单自己的
BATCHES = ("off", "one")
OFF = 10                                                            # 不换第一口的：每条前几个


def tasks(name):
    T = json.loads((Path(L) / "plan.json").read_text())["tasks"]
    return {"off": [t for t in T if t["episode"] < OFF], "one": T}[name]


if __name__ == "__main__":
    n = {b: len(tasks(b)) for b in BATCHES}
    assert n == {"off": 110, "one": 1100} and len({f"{b}/{t['file']}" for b in BATCHES for t in tasks(b)}) == 1210 and {t["arm"] for t in tasks("one")} == {"C"}, n
    print(n)
