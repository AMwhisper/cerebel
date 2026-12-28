"""边走边对（N）：设计稿（docs/gen2/walk.md 前半）和登记里写死的数、方向表、各批清单，都是跑批这边用的。只用标准库。核对那边另有一份，从设计原文和旧记录里推，见 walk_stats.py。

  off    开关关着，原位，四条各前 10 个，40 局；除了多记的，应当和 J 的原位·现在逐位相同
  again  J 的对准重跑，挪了的五格各 4 个，20 局；应当和旧记录逐位相同
  align  补 J 的对准，同样五格，200～399 号，1,000 局：只给这次当对照，不写回 J 的目录
  walk   边走边对，九格（原位四条、挪抓三条、挪放两条），各 0～399 号，3,600 局
每一项照 J 的 align_design.task，新做法的 way 叫 walk；种子、起点、文件名都照 J，种子是故意重的。唯一的键是"批/文件名"。
方向表 walk_table.json 照 J 登记的公式取，每个键 400 行；J 的 align_table.json 只有前 200 行（7_1 有 400），不改它，也不去读它。
"""
import json
from functools import cache
from pathlib import Path

from cerebel.evaluation import align_design as ad
from cerebel.evaluation.align_design import ALIGN, GOAL, HERE, INSTR, NOW, THING

DOC, DESIGN_SHA256, DESIGN_BYTES = "docs/gen2/walk.md", "24c8badbf81b9e1cf4a0a94dd090e91dc702e95416a34f1a10701c299701d885", 18080
OUT, J = "runs/gen2_walk", "runs/gen2_align"
SEAL, SEALED, SEAL_SHA = "runs/gen2_align_seal.sha256", 6253, "27d1e47f49f684712f99938acf16cc2585f6a47566477583942f70ce3b9433f9"      # J 的封存清单，几个文件，清单自己的
BATCHES = ("off", "again", "align", "walk")
WALK = "walk"
GAIN, KEEP, GET = 0.27, 0.6, 0.4                                    # 多发 1 米命令，手最后多走几米；每步留着几成没走，走掉几成
UNIT, REACH = 0.27 * 0.05, 0.05                                     # 归一化的命令 1 = 手最后多走几米；命令 ±1 是几米
PUSH, DONE = 0.4, 1e-9                                              # 每步最多多发多少（归一化）；还欠不到几米就算加完
MOVED = tuple((a, k) for a in (THING, GOAL) for k in ad.WHO[a])     # 挪了的五格
CELLS = tuple((HERE, k) for k in INSTR) + MOVED                     # 九格
OFF, AGAIN = 10, (3, 57, 111, 165)
TABLE = Path(__file__).with_name("walk_table.json")


@cache
def table():
    return json.loads(TABLE.read_text())


def angles(k, layout, e):
    """这个编号这样挪的候选方向（弧度），照次序试。"""
    return table()[f"{k}_{int(layout == GOAL)}"][e]


def tasks(name):
    if name == "off":
        return [ad.task(HERE, NOW, k, e) for k in INSTR for e in range(OFF)]
    if name == "again":
        return [ad.task(a, ALIGN, k, e) for a, k in MOVED for e in AGAIN]
    if name == "align":
        return [ad.task(a, ALIGN, k, e) for a, k in MOVED for e in range(ad.FEW, ad.MANY)]
    if name == "walk":
        return [ad.task(a, WALK, k, e) for a, k in CELLS for e in range(ad.MANY)]
    raise KeyError(name)


if __name__ == "__main__":
    n = {b: len(tasks(b)) for b in BATCHES}
    assert n == {"off": 40, "again": 20, "align": 1000, "walk": 3600} and len({f"{b}/{t['file']}" for b in BATCHES for t in tasks(b)}) == 4660, n
    assert {k: len(v) for k, v in table().items()} == dict.fromkeys(("1_0", "2_0", "7_0", "7_1", "9_1"), 400) and all(len(r) == ad.TRIES for v in table().values() for r in v)
    print(n)
