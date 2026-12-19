"""任务链：写死的上层用的计划（任务 3、C1~C4），以及逐回合对照与阶段统计。由 scripts/run_chain.py 移来。"""
from cerebel.envs.libero.specs import OPEN_TOP_DRAWER, SPLIT_INSTRUCTIONS

OPEN, PUT = SPLIT_INSTRUCTIONS
MID, STOVE = "open the middle drawer of the cabinet", "turn on the stove"
CHAINS = {                                                          # 上层的计划：（指令, 前置条件）
    "task3": [(OPEN, None), (PUT, OPEN_TOP_DRAWER)],
    "C1": [(MID, None), (STOVE, None)],
    "C2": [(STOVE, None), ("put the bowl on the stove", None)],
    "C3": [("put the wine bottle on the rack", None), (MID, None)],
    "C4": [(STOVE, None), (MID, None)],
}
RESTORE = [(OPEN_TOP_DRAWER, OPEN)]                                 # 前置条件不成立时插入的指令


def intervened(e):
    """这个回合上层或中间层是否改变过执行（重新下达、插入、回到原指令、移位）。stalled 只报告不算。"""
    if "commands" in e:
        return (any(c["mode"] != "new" or c["reason"] == "precondition" for c in e["commands"])
                or any(x["kind"] == "reposition" for x in e["events"]))
    return any(x["kind"] == "stalled" for x in e["events"])        # 旧格式（只有 retry 模式）：stalled 即重新下达


def episode_key(e):
    """逐回合对照用：结果、总步数、全部事件。"""
    return (e["success"], e["steps"], [(x["kind"], x["instruction"], x["step"], x["instr_step"]) for x in e["events"]])


def stage_stats(e, n_stages):
    """上层的记录 → 每个阶段 {reached, done, steps（从阶段开始到完成，含插入的指令与移位）}。"""
    start = {t["stage"]: t["step"] for t in e["trace"] if t["what"] == "stage_start"}
    done = {t["stage"]: t["step"] for t in e["trace"] if t["what"] == "stage_done"}
    return [{"reached": i in start, "done": i in done, "steps": done[i] - start[i] if i in done else None}
            for i in range(n_stages)]
