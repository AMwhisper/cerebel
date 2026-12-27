"""新入口用的配置（设计见 docs/gen2/new_entry.md 第 2～4 节）：两条规矩都开。现在采用的 pickwait_flow.FLOW 不动；老入口、老流程都不用这一份。

    run_flow(scene, kit, task, init, log, **ENTRY)      # evaluation/stopgo.py

  放完一律退开      「放到哪儿」那三句报放好、停满以后马上抬手，不看下一句是什么、有没有下一句。抬法同 FLOW：抬 6 厘米，走 20 步，净升 5 厘米以上才算退开
  手里有碗不乱接话  没喊停的时候，外面来的话也先看手里有什么（runtime/pause.py 的 guard）
"""
from dataclasses import replace

from cerebel.evaluation.pickwait_flow import FLOW

ENTRY = {"lift_off": replace(FLOW["lift_off"], before=frozenset(), always=True), "guard": True}


if __name__ == "__main__":
    a, b = FLOW["lift_off"], ENTRY["lift_off"]
    assert (a.always, b.always, b.before) == (False, True, frozenset()) and (a.after, a.up, a.least, a.steps) == (b.after, b.up, b.least, b.steps)
    print(f"放完一律退开：{sorted(b.after)} 之后；没停的时候也看手里有什么：{ENTRY['guard']}")
