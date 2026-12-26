"""拿起、停住、等我说放哪儿：设计稿（docs/gen2/pick_wait.md）里写死的数和各批清单。只用标准库。

一格 = 载体（拿起时给策略的那句话）× 从停住算起等多久 × 说的去向。起点 = 编号 % 50，都用 #1 任务的场景。
  b2     第 6 节第 1 条：B2 的种子 71000～71009，等 1 秒，三个去向，做完再停 20 步
  wait   第二关：96000～96199；载体"放到炉子"等 1、4、10 秒，"pick up the bowl"等 4 秒；做完停 3 秒，等 4 秒的再说"打开炉子"，做完停 1 秒
  card   第三关：编号 0～49 × 三个去向，照卡片做，与 wait 里"放到炉子"等 4 秒的那三格逐位比
  memory 第 6 节第 6 条：A 第三关抽 25 个回合重跑，与旧记录逐位比
"""
from cerebel.evaluation import memory_design as md
from cerebel.evaluation.redirect_design import NAMES, SOURCES, TEXT

DESIGN = "docs/gen2/pick_wait.md"
DESIGN_SHA256, DESIGN_BYTES = "b70343bf45a3f7e97606efcb95665c1d870bf4beeaaf43374bc4ff89f3d3a46f", 13065
PICK, STOVE, NEW = "拿起碗", "turn on the stove", "pick up the bowl"
CARRIERS = {"stove": TEXT[1], "new": NEW}
CARRIER_NAMES = {"stove": "“放到炉子”那句", "new": "“pick up the bowl”"}
STOVE_GOAL = [["turnon", "flat_stove_1"]]
CODES = (PICK, *(TEXT[k] for k in SOURCES), STOVE)                  # 记录里 instr 存它在这里的下标，−1 = 停住
PHRASE, SKILL, QUESTION = "备餐", "rule-2", "放到哪儿？"
OPTIONS = {NAMES[k]: TEXT[k] for k in SOURCES}                      # 炉子、柜顶、盘子
SECOND = 20                                                         # 每秒几步
WAITS, MAIN_WAIT = (20, 80, 200), 80
REST, LAST = 60, 20                                                 # 放好以后停几步；打开炉子以后停几步
STAY_FROM, STAY_TO, STAY_MOVE = 41, 60, 1e-3                        # "停住后还在位"的窗口（报完成之后第几步）和最大位移（米）
SCENE, STARTS, N, CARD_N, B2_N = 1, 50, 200, 50, 10
SEEDS = {"b2": 71000, "wait": 96000}
CELLS = (*(("stove", w, k) for w in WAITS for k in SOURCES), *(("new", MAIN_WAIT, k) for k in SOURCES))
GATE_MAIN, GATE_STAY = 150, 95                                      # 主数至少几个；在位至少占报完成的百分之几
CI_SEED, DRAWS = 20261230, 10_000
MEMORY = (*(("mem", "A", e) for e in (*range(10), 157)), *(("mem", "B", e) for e in (6, *range(10, 20))), ("lost", "B", 48), ("pre", "A", 0), ("pre", "B", 0))


def _task(group, carrier, wait, target, ep, seed, then=(), tail=REST, card=False):
    return {"group": group, "carrier": carrier, "wait": wait, "target": target, "episode": ep, "start": ep % STARTS, "seed": seed + ep, "scene": SCENE, "then": list(then), "tail": tail, "card": card,
            "file": f"{group}/{carrier}_w{wait:03d}_{target}_ep{ep:03d}.npz"}


def tasks(batch):
    after = {"then": (STOVE,), "tail": LAST}
    if batch == "b2":
        return [_task("steps", "stove", 20, k, e, SEEDS["b2"], tail=LAST) for k in SOURCES for e in range(B2_N)]
    if batch == "wait":
        return [_task("steps", c, w, k, e, SEEDS["wait"], **(after if w == MAIN_WAIT else {})) for c, w, k in CELLS for e in range(N)]
    if batch == "card":
        return [_task("card", "stove", MAIN_WAIT, k, e, SEEDS["wait"], card=True, **after) for k in SOURCES for e in range(CARD_N)]
    if batch == "memory":
        old = {(t["group"], t["system"], t["episode"]): t for t in md.tasks("memory")}
        return [old[k] for k in MEMORY]
    raise KeyError(batch)


if __name__ == "__main__":
    for b in ("b2", "wait", "card", "memory"):
        print(b, len(tasks(b)))
