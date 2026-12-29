"""看得晚、看得抖（Q）：设计稿（docs/gen2/late.md 前半）和登记里写死的数、三批清单，都是跑批这边用的。只用标准库。核对那边另有一份，从设计原文和旧记录里推，见 late_stats.py。

每一支都是半路又挪（P）的更新，一个字不改，只是交给中间层的状态先换成“看到的”：晚几步、每个方向抖几毫米；push4 另外把手里拿着的随手推到现在，只改喂给模型的那一份。九格：原位 #1、#2、#7、#9；去抓第 10 步起滑 #1、#2、#7；拿起来就滑 #7、#9。
  zero  晚 0、抖 0、推开着，九格各前 10 个，90 局；应当和 P 的旧记录整局逐位相同，文件名也照 P
  low   低档，九格各 400 个
  rest  另外六支，九格各 200 个
每一项照 P 的 again_design.task（种子、起点、设施、噪声、滑的向量都是 P 同编号的，故意重的），另加 see（哪一支）、late（晚几步）、jitter（毫米）、sigma（米）、push（推不推）。唯一的键是"批/文件名"。
对照“准”是 P 看真值的旧记录：滑开的用 main 更新；原位 0～99 号用 still，100～399 号用 N 的原位。
"""
from typing import NamedTuple

from cerebel.evaluation import again_design as gd
from cerebel.evaluation import align_design as ad
from cerebel.evaluation.align_design import GOAL, INSTR, THING

DOC, DESIGN_SHA256, DESIGN_BYTES = "docs/gen2/late.md", "668532c47c5acbc88418f6179e31d4ddf72c1cfff82c176e26507380797e265f", 17249
OUT, P, N, J = "runs/gen2_late", gd.OUT, gd.N, gd.J
SEALS = {"runs/gen2_late_seal_again.sha256": (7491, "0096c089a86beedf460336ce5db4814903c7aeff076978d3bc336b587e5c7d3f"), **gd.SEALS}      # 旧记录的封存清单：几个文件，清单自己的；第一份是 P 的四批
BATCHES = ("zero", "low", "rest")
CELLS = tuple((None, k) for k in INSTR) + gd.CELLS                  # 九格：滑哪样，哪条指令
NOISE_SEED, REPORTS = 20270901, 1001                                # 抖的表：[种子, 指令, 编号] → [第几份报告, 七样, 三个方向] 的标准正态
SEVEN = 7                                                           # 碗、奶酪、酒瓶、盘子、柜子、炉灶、酒架
SITE_OF = (4, 4, 4, 4, 5, 5, 6)                                     # 每个标记点是哪一样上的
HOLD_GAP, HOLD_STILL = 0.002, 0.0005                                # 拿着：两指还隔着几米以上；一步变了不到几米
TEN = 10


class Arm(NamedTuple):
    late: int                                                       # 晚几步
    jitter: int                                                     # 每个方向抖几毫米
    push: bool                                                      # 手里拿着的，随不随手推
    many: int                                                       # 每格几个编号


ZERO = "zero"
ARMS = {ZERO: Arm(0, 0, True, TEN), "low": Arm(2, 2, False, ad.MANY), "late2": Arm(2, 0, False, ad.FEW), "jitter2": Arm(0, 2, False, ad.FEW), "high": Arm(4, 5, False, ad.FEW), "late4": Arm(4, 0, False, ad.FEW), "jitter5": Arm(0, 5, False, ad.FEW), "push4": Arm(4, 0, True, ad.FEW)}
WHICH = {"zero": (ZERO,), "low": ("low",), "rest": tuple(a for a in ARMS if a not in (ZERO, "low"))}


def task(k, e, see, slide=None):
    a, t = ARMS[see], gd.task(k, e, gd.AGAIN, slide, None if slide is None else gd.FIRST[slide])
    return t | {"see": see, "late": a.late, "jitter": a.jitter, "sigma": a.jitter / 1000, "push": a.push} | ({} if see == ZERO else {"file": t["file"].replace(f"_{gd.AGAIN}_", f"_{see}_")})


def tasks(name):
    return [task(k, e, see, a) for see in WHICH[name] for a, k in CELLS for e in range(ARMS[see].many) if e not in gd.LOST.get((a, k), ())]


source = gd.source                                                  # 滑的向量从哪一局读：和 P 同一个地方


if __name__ == "__main__":
    n = {b: len(tasks(b)) for b in BATCHES}
    assert n == {"zero": 90, "low": 3597, "rest": 10788} and len({f"{b}/{t['file']}" for b in BATCHES for t in tasks(b)}) == 14475 and THING != GOAL, n
    print(n)
