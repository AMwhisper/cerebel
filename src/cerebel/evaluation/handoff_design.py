"""小闭环"放碗后换指令"：设计稿（docs/gen2/handoff.md）里写死的数。只用标准库和 confirm_rules 的常量。

seed = 批次的起始种子 + 回合编号；起点编号 = 回合编号 % 50。
"""
from cerebel.evaluation.confirm_rules import HOLD_STEPS

DESIGN = "docs/gen2/handoff.md"
DESIGN_SHA256 = "515f1fa1d019c7d8a21c7d7129fe4912045b26e2f49854e04d4381bac295743f"     # 设计稿原文；结果追加在后面，原文是文件开头的 DESIGN_BYTES 个字节
DESIGN_BYTES = 12173

STOVE = "turn on the stove"
CHAINS = {"S": ("put the bowl on the stove", STOVE), "D": ("put the bowl in the top drawer of the cabinet", STOVE)}      # 第一段、第二段
INDEX = {"S": (1, 8), "D": (4, 8)}                                  # 两段在 instruction_specs 里的编号
ARMS = ("p10", "p20", "b")
HOLDS = {"p10": 10, "p20": 20, "b": HOLD_STEPS}                     # 第一段：条件要连续成立几步
NAMES = {"p10": "十步", "p20": "二十步", "b": "乙"}
SECOND_HOLD = 10                                                    # 第二段：谓词连续几步
SEED2, SEED2_NOISE = 1_000_000, 2_000_000                           # 第二段的种子 = 回合种子 + 它
STARTS = 50
POLICY, REPOSITION = 0, 1                                           # 逐步记录里 actor 的取值
PHASES = ("lift", "move_xy", "lower", "rotate")                     # 移位的相，与 Repositioner.PHASES 相同（测试核对）；记录里 phase 是下标，−1 = 不在移位

CKPT = "runs/libero/names_aug_objaug/ep0100.pt"                     # P1，默认中间层，增量控制
CKPT_SHA256, CKPT_EMA = "d2e15a41b00d8f4d942ddcf367572d1fde95cae9356ce9e75dae5ee396447a27", "f8d564210245ee25"

BATCHES = {
    "check": {"name": "核对批", "arms": ARMS, "seed": {"S": 1000, "D": 4000}, "n": 20, "second": False, "offset": SEED2, "approved": True},
    "baseline": {"name": "基线批", "arms": ("p10",), "seed": {"S": 31000, "D": 34000}, "n": 20, "second": True, "offset": SEED2, "approved": True},
    "formal": {"name": "正式批", "arms": ARMS, "seed": {"S": 51000, "D": 54000}, "n": 200, "second": True, "offset": SEED2, "approved": False},
    "noise": {"name": "噪声诊断", "arms": ("p10",), "seed": {"S": 51000, "D": 54000}, "n": 50, "second": True, "offset": SEED2_NOISE, "approved": False},
}
REPEATS = 5                                                         # 核对批关掉记录器重跑、基线批整条重跑：每条链回合 0～4
GATE_HANDOFF, GATE_SECOND = 15, 0.80                                # 基线批每条链的门槛：至少交接几个；交接的回合里第二段报完成的比例


def tasks(batch):
    """一批要跑的全部回合（主表），再加这批的重跑（group = off：记录器关着；repeat：同一种子整条重跑）。"""
    b = BATCHES[batch]
    job = lambda group, chain, arm, ep, record: {
        "group": group, "chain": chain, "arm": arm, "episode": ep, "start": ep % STARTS, "seed": b["seed"][chain] + ep, "second": b["second"],
        "offset": b["offset"], "record": record, "file": f"{group}/{chain}_{arm}_ep{ep:03d}.npz"}
    out = [job("steps", c, a, ep, True) for c in CHAINS for a in b["arms"] for ep in range(b["n"])]
    if batch == "check":
        out += [job("off", c, a, ep, False) for c in CHAINS for a in b["arms"] for ep in range(REPEATS)]
    if batch == "baseline":
        out += [job("repeat", c, a, ep, True) for c in CHAINS for a in b["arms"] for ep in range(REPEATS)]
    return out


if __name__ == "__main__":
    for k, b in BATCHES.items():
        t = tasks(k)
        print(b["name"], sum(x["group"] == "steps" for x in t), "回合，另有重跑", sum(x["group"] != "steps" for x in t))
