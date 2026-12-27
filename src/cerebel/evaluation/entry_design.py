"""新入口 · 甲（放完一律退开，手里有碗不乱接话）：设计稿（docs/gen2/new_entry.md 第 5～7 节）里写死的数和各批清单。只用标准库。

一个回合：拿起（借用"放到炉子"那句）→ 停住后第 20 步说放哪儿 → 停满那一步说下一句 → 移位走完再走 10 步，结束。两支只差两个开关：
  old  现在采用的配置（pickwait_flow.FLOW），两条规矩都关
  new  新配置（entry_flow.ENTRY），两条规矩都开
  same  第 6 节第 3 条：新配置，放完接开炉子；G 乙"不停"里每个去向实际抬过手的最小 10 个，和旧记录逐位比
  top   柜顶 220 个编号 × 两支；种子 = 104000 + 编号，起点 = 编号 % 50，下一句按编号轮流
  side  炉子、盘子各 44 个编号，只跑新的那支；种子 = 105000 + 编号
"""
from cerebel.evaluation import stopgo_b_design as bd
from cerebel.evaluation.pickwait_design import CODES, PICK, SCENE
from cerebel.evaluation.redirect_design import NAMES, TEXT

DESIGN = "docs/gen2/new_entry.md"
DESIGN_SHA256, DESIGN_BYTES = "cba45bc35d91f4d3d421c0a75aef043f8e77a6d02c362916b655a24a83bd7c53", 19764
OUT, OLD_B = "runs/gen2_entry", "runs/gen2_stopgo_b"
BATCHES = ("same", "top", "side")
ARMS = {"old": "现在", "new": "新"}
SAME = {1: (0, 1, 2, 4, 5, 6, 7, 8, 9, 10), 5: (0, 2, 4, 5, 6, 7, 8, 9, 10, 11), 9: (0, 2, 4, 5, 6, 7, 8, 9, 10, 11)}
OTHERS = {0: "open the middle drawer of the cabinet", 2: "put the wine bottle on top of the cabinet", 3: "open the top drawer of the cabinet", 4: "put the bowl in the top drawer of the cabinet", 6: "push the plate to the front of the stove", 7: "put the cream cheese in the bowl",
          10: "put the wine bottle on the rack"}
WIDE = (*CODES, *OTHERS.values())                                   # 记录里 instr 存它在这里的下标；前 5 个和 CODES 相同，旧下标不变
NEXT = (OTHERS[0], TEXT[1], OTHERS[2], OTHERS[3], OTHERS[4], TEXT[5], OTHERS[6], OTHERS[7], TEXT[9], OTHERS[10], PICK)      # 下一句，按编号轮流，次序写死
SHORT = dict(zip(NEXT, ("开中层抽屉", "碗放炉子", "酒瓶放柜顶", "开上层抽屉", "碗放上层抽屉", "碗放柜顶", "推盘子", "奶酪放碗里", "碗放盘子", "酒瓶放酒架", "拿起碗")))
TOP, SIDES, N_TOP, N_SIDE, STARTS = 5, (1, 9), 220, 44, 50
SEEDS = {"top": 104000, "side": 105000}
WAIT, TAIL = 20, 10                                                 # 停住后第几步说放哪儿；移位走完（或者决定不移）以后再走几步
NEED_PAIRS, NEED_EACH = 176, 10                                     # 证据够不够：适用、两支都走到移位的至少几对，每句至少几对
MAX_TOUCH, MAX_LOST, MAX_STUCK = 1, 2, 5                            # 判据：新的那支移位时碰碗最多几个，丢碗最多几个；没退开超过百分之几就停下来看
DRAG, FELL = 0.01, 0.03                                             # 只描述：移位里碗动了多少米以上、掉低多少米以上


def _task(batch, arm, k, i, seed, after):
    return {"arm": arm, "target": k, "episode": i, "seed": seed, "start": i % STARTS, "scene": SCENE, "carrier": "stove", "wait": WAIT, "then": [after], "tail": TAIL, "card": False, "file": f"steps/{arm}_{k}_ep{i:03d}.npz"}


def tasks(batch):
    if batch == "same":
        T = {(t["target"], t["episode"]): t for t in bd.tasks("flow")}
        return [dict(T[k, e], arm="new", file=f"steps/new_{k}_ep{e:03d}.npz", old=f"{OLD_B}/flow/{T[k, e]['file']}") for k in SAME for e in SAME[k]]
    if batch == "top":
        return [_task(batch, w, TOP, i, SEEDS[batch] + i, NEXT[i % len(NEXT)]) for i in range(N_TOP) for w in ARMS]
    if batch == "side":
        return [_task(batch, "new", k, i, SEEDS[batch] + i, NEXT[i % len(NEXT)]) for k in SIDES for i in range(N_SIDE)]
    raise KeyError(batch)


if __name__ == "__main__":
    assert len(set(NEXT)) == len(SHORT) == 11 and WIDE[:5] == CODES and set(NEXT) <= set(WIDE) and len(set(WIDE)) == 12
    print({b: len(tasks(b)) for b in BATCHES}, "每句", N_TOP // len(NEXT), "对；去向", NAMES)
