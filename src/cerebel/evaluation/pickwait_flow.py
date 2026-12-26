"""拿起、停住、等我说放哪儿：现在采用的流程配置（Jingqi 2026-12-26 定，范围和代价见 docs/runtime.md，由来见 docs/gen2/retreat.md）。以后的新入口用它：

    run_pickwait(scene, kit, task, init, log, memory, **FLOW)

放完先抬手只在这个范围里打开：刚做完的是碗放炉子、放柜顶、放盘子，下一句是打开炉子，而且要移位。别的放法（酒瓶、抽屉、酒架、奶酪）没有测过，不打开。
技能卡片里不写这一条：卡片说做什么，怎么撤手归中间层。
"""
from cerebel.evaluation.pickwait_design import STOVE
from cerebel.evaluation.redirect_design import TEXT
from cerebel.runtime.pickwait import LiftOff

FLOW = {"lift_off": LiftOff(after=frozenset(TEXT.values()), before=frozenset({STOVE}), up=0.06, least=0.05, steps=20)}


if __name__ == "__main__":
    x = FLOW["lift_off"]
    assert x.after == {"put the bowl on the stove", "put the bowl on top of the cabinet", "put the bowl on the plate"} and x.before == {"turn on the stove"}
    print(f"放完先抬手：抬 {100 * x.up:.0f} 厘米，走 {x.steps} 步，至少净升 {100 * x.least:.0f} 厘米；{sorted(x.after)} 之后、{sorted(x.before)} 之前")
