"""停、继续、换、取消 · 甲和补一（设计见 docs/gen2/stop_go.md）：核对用的清单。只用标准库。不是新实验：种子都是用过的，不报成功率。

  memory  第 8 节第 2 条：「教一次」第三关抽过的 25 回合，不套这一层                → runs/gen2_refuse/memory/
  wrap    第 8 节第 3 条：流程 105 回合里按编号从小到大取 30 个，套上、不喊停         → runs/gen2_refuse/flow/run/
  same    第 8 节第 4 条：F 的"停后重算"每条指令前 10 个编号，走真接口            → runs/gen2_pause/bcd/
  swap    补一：真仿真里停下来换个地方放，30 回合。明说、照卡片各 15，三个去向的编号 0～4；换之前与旧记录逐位比            → runs/gen2_refuse/flow/run/
第 2 条的流程 105 回合用 scripts/gen2_adopt.py --out，golden 用 scripts/refactor/run_golden.sh。
"""
from cerebel.evaluation import adopt_design as ad
from cerebel.evaluation import pause_design as pa
from cerebel.evaluation import pickwait_design as pd
from cerebel.evaluation.redirect_design import SOURCES

DESIGN = "docs/gen2/stop_go.md"
DESIGN_SHA256, DESIGN_BYTES = "5657f22b4697d0bae217e6bf01e5135c28ed43a8dd8249cf1b4c31c5498f59f3", 20090
BEFORE = "145e4a9"                                                  # 改之前的最后一个提交；合成检查从这里取旧代码
OUT, OLD_REFUSE, OLD_PAUSE = "runs/gen2_stopgo", "runs/gen2_refuse", "runs/gen2_pause"
WRAPS, SAME_N = 30, 10
BATCHES = ("memory", "wrap", "same", "swap")
NEXT = dict(zip(SOURCES, (*SOURCES[1:], SOURCES[0])))               # 炉子 → 柜顶 → 盘子 → 炉子
SWAP_N, SWAP_AT, SWAP_HOLD = 5, 10, 20                              # 换：每个去向几个编号；放的第几个动作做完喊停；停满几步喊换


def tasks(batch, stops=None):
    """每项 = 旧清单里的那一项，加 old（与哪个旧记录比）。stops：F 的停点 {"指令_回合": t}，只有 same 要。"""
    if batch == "memory":
        return [dict(t, old=f"{OLD_REFUSE}/memory/{t['file']}") for t in pd.tasks("memory")]
    if batch == "wrap":                                             # E 的旧做法用的是它自己的中间层，不在这里套
        flow = sorted((t for t in ad.tasks() if t["arm"] != "entry"), key=lambda t: t["episode"])      # 排序是稳定的：同一编号里按原来的先后
        return [dict(t, old=f"{OLD_REFUSE}/flow/run/{t['file']}") for t in flow[:WRAPS]]
    if batch == "same":
        return [dict(t, old=f"{OLD_PAUSE}/bcd/{t['file']}") for t in pa.tasks("bcd", stops) if t["arm"] == "C" and t["episode"] < SAME_N]
    if batch == "swap":                                             # to：换成哪儿，偶数编号是下一个，奇数编号是再下一个
        pick = [t for arm in ("on", "on_card") for t in ad.tasks() if t["arm"] == arm and t["episode"] < SWAP_N]
        return [dict(t, old=f"{OLD_REFUSE}/flow/run/{t['file']}", to=NEXT[NEXT[t["target"]]] if t["episode"] % 2 else NEXT[t["target"]], at=SWAP_AT, hold=SWAP_HOLD) for t in pick]
    raise KeyError(batch)


if __name__ == "__main__":
    w = tasks("wrap")
    n = {a: sum(t["arm"] == a for t in w) for a in ad.ARMS}
    assert len(w) == WRAPS and n["on"] and n["on_card"] and n["off"] and n["off_card"]
    s = tasks("swap")
    assert len(s) == 30 and all(t["to"] != t["target"] for t in s) and NEXT == {1: 5, 5: 9, 9: 1}
    print({"memory": len(tasks("memory")), "wrap": n, "swap": len(s)})
