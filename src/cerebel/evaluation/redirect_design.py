"""提起碗后换去向：设计稿（docs/gen2/redirect.md）里写死的数和各批清单。只用标准库。

来源 = 第一句（#1 炉子、#5 柜顶、#9 盘子）；分支 = 提起之后怎么办：
  O    原句继续            I<k>  立刻说第 k 句            H<k>  先手写保持 20 步再说第 k 句
  old  不分叉，从头限 300 步（旧结果复现）                hold  保持 200 步，不再说第二句（B1）
"""
DESIGN = "docs/gen2/redirect.md"
DESIGN_SHA256, DESIGN_BYTES = "a6a0b9e65a03c502e213e7925b5e2bf1d1a7f7baf6f345f08622fa85e23c4a6f", 16611
SOURCES = (1, 5, 9)                                                 # 指令在 instruction_specs 里的编号；记录里 instr 存它在这里的下标，−1 = 保持中
TEXT = {1: "put the bowl on the stove", 5: "put the bowl on top of the cabinet", 9: "put the bowl on the plate"}
NAMES = {1: "炉子", 5: "柜顶", 9: "盘子"}
BOWL = "akita_black_bowl_1"
GOAL = {1: [["on", BOWL, "flat_stove_1_cook_region"]], 5: [["on", BOWL, "wooden_cabinet_1_top_side"]], 9: [["on", BOWL, "plate_1"]]}
REF = {1: ("site", "flat_stove_1_cook_region"), 5: ("site", "wooden_cabinet_1_top_side"), 9: ("object", "plate_1")}      # 相对位置的参照；物体用它自己的坐标系
SUPPORT = {1: ("class", "flat_stove_1"), 5: ("body", "wooden_cabinet_1_base"), 9: ("class", "plate_1")}                    # 目标支撑：按类别或按刚体名
STAGES = FIRST, HOLD, SECOND = 0, 1, 2                              # 第一句 / 保持 / 第二句（O 分叉之后也记 SECOND）
SCENE = 1
LIFT, FIRST_MAX, BUDGET, WAIT, AFTER = 0.03, 300, 240, 20, 20       # 提起多少米算触发；第一句最多几步；分叉后几个策略步；等几步；报完成后再走几步
DONE_HOLD, SEED2, STARTS = 10, 1_000_000, 50
CUT, LONG = 8, 200                                                  # B0 短批：分叉后几个策略步；B1：保持几步
STILL_SPEED, NEED_N, NEED_RATE = 0.01, 40, 95                       # B1：手速（米/秒）；至少触发几个；合格的百分比
STABLE_FROM, STABLE_TO, STABLE_MOVE = 10, 20, 1e-3
HOLD_SUBSTEPS = 20
CI_SEED, DRAWS = 20261227, 10_000
BRANCHES = ("O", *(f"I{k}" for k in SOURCES), *(f"H{k}" for k in SOURCES))
SEEDS = {"cut": 60000, "hold": 61000, "formal": 71000}
OLD_N, CUT_N, HOLD_N, FORMAL_N = 20, 10, 50, 200
APPROVED = {"b0": True, "b1": True, "b2": False}


def _task(group, source, branch, ep, seed, scene=SCENE, cut=None, record=True):
    return {"group": group, "source": source, "branch": branch, "episode": ep, "start": ep % STARTS, "seed": seed, "scene": scene, "cut": cut, "record": record,
            "file": f"{group}/{source}_{branch}_ep{ep:03d}.npz"}


def tasks(batch):
    if batch == "b0":
        out = [_task("old", s, "old", i, 1000 * s + i, scene=s) for s in SOURCES for i in range(OLD_N)]
        out += [_task("cut", s, b, i, SEEDS["cut"] + i, cut=CUT) for s in SOURCES for b in BRANCHES for i in range(CUT_N)]
        return out + [_task(g, s, b, 0, SEEDS["cut"], cut=CUT, record=g == "repeat") for g in ("repeat", "off") for s in SOURCES for b in ("O", f"H{s}")]
    if batch == "b1":
        return [_task("hold", s, "hold", i, SEEDS["hold"] + i) for s in SOURCES for i in range(HOLD_N)]
    if batch == "b2":
        return [_task("steps", s, b, i, SEEDS["formal"] + i) for s in SOURCES for b in BRANCHES for i in range(FORMAL_N)]
    raise KeyError(batch)


def target(source, branch):
    """这一支最后要做的是第几条指令；保持批没有。"""
    return None if branch == "hold" else source if branch in ("O", "old") else int(branch[1:])


if __name__ == "__main__":
    for b in APPROVED:
        print(b, len(tasks(b)), "已批准" if APPROVED[b] else "没有批准")
