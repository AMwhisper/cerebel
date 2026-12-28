"""顺着停（L）：设计稿（docs/gen2/coast.md 前半）和登记里写死的数、各批清单，都是跑批这边用的。只用标准库。核对那边另有一份，从设计原文和旧记录里推，见 coast_stats.py。

停着、还没锁的时候，每次发命令以前看手上一步走了多少：走不到 SLOW、而且转不到 TURN，就锁住此刻实测的位姿；已经滑了 SLIDE 步也锁。不然这一步平移发 0，转动绕 z 轴发 TINY（发 0 控制器会沿用旧的朝向目标），爪子发 0。

  off/F  开关关着，F 的 C 那一支每条前 10 个，110 局；off/K  同，K 每档每条 3 个，24 局
  one    甲：F 的 1,100 个停点，停 4 秒，顺着停
  two    乙：K 原位七样全都偏 10、15 毫米，3,200 局，对准的第二次停顺着停
清单照旧记录的 plan.json，一个字段都不改，文件名也照旧；唯一的键是"批/文件名"。
"""
import json
from pathlib import Path

DOC, DESIGN_SHA256, DESIGN_BYTES = "docs/gen2/coast.md", "4a715d4f8bd464350379d404f9c730886f35ab0f3d3a9fb058f5e1fe0f8d6129", 14890
OUT, F, K, J = "runs/gen2_coast", "runs/gen2_pause/bcd", "runs/gen2_blur/here", "runs/gen2_align"
SEALS = {"F": ("runs/gen2_coast_seal_F.sha256", 2201), "K": ("runs/gen2_coast_seal_K.sha256", 3201), "J": ("runs/gen2_align_seal.sha256", 6253)}      # 旧记录的封存清单，各几个文件
SEAL_SHA = {"F": "fd87edb99a630bef3177c514d418666ef84c881e7bbd7e07512a23a47800329c", "K": "1703645d6d88cde3ae770b1014899580ae75da0a51e994176326b3bc2bcb9ab5", "J": "27d1e47f49f684712f99938acf16cc2585f6a47566477583942f70ce3b9433f9"}      # 清单自己的
BATCHES = ("off/F", "off/K", "one", "two")
SLOW, TURN, SLIDE, TINY = 0.001, 0.5, 20, 1e-6                      # 一步走不到几米、转不到几度算稳了；最多滑几步；滑的时候绕 z 轴转几弧度
OFF_F = 10                                                          # 关着的：F 每条前几个
OFF_K = {(10, 1): (64, 378, 15), (10, 2): (64, 378, 2), (10, 7): (64, 378, 4), (10, 9): (64, 378, 7),      # 关着的：K 每档每条，两个停过第二次的、一个没有的
         (15, 1): (64, 378, 13), (15, 2): (64, 378, 3), (15, 7): (3, 64, 4), (15, 9): (64, 378, 95)}
LEVELS = (10, 15)


def old_tasks(folder):
    return json.loads((Path(folder) / "plan.json").read_text())["tasks"]


def tasks(name):
    if name in ("off/F", "one"):
        return [t for t in old_tasks(F) if t["arm"] == "C" and (name == "one" or t["episode"] < OFF_F)]
    if name in ("off/K", "two"):
        T = [t for t in old_tasks(K) if t["blur"] == "all" and t["mm"] in LEVELS]
        return T if name == "two" else [t for t in T if t["episode"] in OFF_K[t["mm"], t["instr"]]]
    raise KeyError(name)


if __name__ == "__main__":
    n = {b: len(tasks(b)) for b in BATCHES}
    assert n == {"off/F": 110, "off/K": 24, "one": 1100, "two": 3200} and len({f"{b}/{t['file']}" for b in BATCHES for t in tasks(b)}) == 4434, n
    print(n)
