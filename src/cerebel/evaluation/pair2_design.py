"""碗也靠看第二版（Y2）：设计稿（docs/gen2/pair2.md 前半）和登记里写死的数、各批清单，都是跑批这边用的。除了这里写的，全照 Y 的 pair_design.py。

    from cerebel.evaluation.pair2_design import Y2      # 和 pair_design 一样用：Y2.tasks("main")、Y2.angles("bowl", 900)……
新的：编号 900～999，方向表另抽；清单里每一项多两个开关：near 规则乙报的那一步自己也要在区域里，whole 打分时没见过的也在分母里。正式的都开；只有 old 那 30 局关着 near，它要和 Y 的同名那 30 局逐位相同，方向表、滑的向量也用 Y 的。
三张表、手的外框照用 Y 量好的那一份，不重量。
"""
from pathlib import Path
from types import SimpleNamespace

from cerebel.evaluation import pair_design as yd
from cerebel.evaluation.pair2_own import own

START = 900
Y2 = own(yd, DOC="docs/gen2/pair2.md", DESIGN_SHA256="9db476dd834a5d2b74e5142358dc68bf7488a8b6f920f19a4c32c93f3ee4f98f", DESIGN_BYTES=10113, OUT="runs/gen2_pair2",
         SEALS={"runs/gen2_pair_seal.sha256": (1994, "1ee6bd784b694e81226645781d71a3dfd948669e7fa88b48c8ceada05a5b21f0"), **yd.SEALS},
         START=START, IDS=range(900, 1000), FIRST=range(900, 910), FED_IDS=range(900, 920), LOST_IDS=range(900, 940), AGED=range(800, 810), WHOLE=(900, 901),
         TABLE=Path(__file__).with_name("pair2_table.json"), ANGLE_SEED=20290101, JOBS={"blind": 12, "eye": 3},
         xd=SimpleNamespace(angles=lambda e: yd.angles(yd.MOVED, e), vector=lambda e: yd.vector(yd.SLIDE, e), task=None))      # 老编号：盘子挪的方向、拿着走滑的向量，照 Y
_task = Y2.task


def task(batch, cell, arm, e):
    return _task(batch, cell, arm, e) | {"near": batch != Y2.OLD, "whole": arm in Y2.EYED}


Y2.task = task


if __name__ == "__main__":
    n = {b: len(Y2.tasks(b)) for b in Y2.BATCHES}
    every = [t for b in Y2.BATCHES for t in Y2.tasks(b)]
    assert n == {"main": 1500, "check": 100, "gone_bowl": 40, "gone_plate": 40, "none_bowl": 10, "none_plate": 10, "old": 30, "time": 10} and len({Y2.path(t) for t in every}) == 1740 == sum(len(Y2.part(p)[1]) for p in Y2.PARTS), n
    old = {yd.path(t): t for t in yd.tasks("main")}
    for t in Y2.tasks("old"):                                       # 除了哪一批、开关，和 Y 的同一项一个字不差
        assert {k: v for k, v in t.items() if k not in ("near", "whole", "batch")} == {k: v for k, v in old[f"main/{t['file']}"].items() if k != "batch"} and not t["near"]
    assert all(t["near"] for t in every if t["batch"] != "old") and {t["seed"] for t in every if t["batch"] != "old"} == set(range(309900, 310000)) and yd.START == 800 and yd.OUT == "runs/gen2_pair"
    print(n, "一共", len(every))
