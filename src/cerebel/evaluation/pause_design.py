"""随时停、随时续 · 主实验：设计稿（docs/gen2/pause.md 第 1～10 节）里写死的数、停点的随机表和各批清单。只用标准库。

四支，到第 t 个任务步为止完全一样：
  A 原样              照常做
  B 停后接着做        停 80 步，先做完手上这一块剩下的动作，再照常
  C 停后重算          停 80 步，扔掉剩下的动作，用当时的状态重新算一块
  D 不停只重算        不停，第 t 步做完就扔掉剩下的动作，下一步重新算一块
任务步 = 策略发动作的步，停的 80 步只算环境步。停点 t = 1 + ⌊u × (T − 1)⌋，T = A 里谓词首次成立的任务步，没做成的取 300。
u 存在 pause_table.json（行 = 指令 0～10，列 = 回合 0～99），等于 default_rng(20270101).random((11, 100))，单元测试核对。

  old   第 6 节第 2 条：旧评估的种子（1000 × 指令 + 回合），11 条各 5 回合，只跑 A
  a     A 1,100 回合；种子 = 98000 + 100 × 指令 + 回合，起点 = 回合 % 50
  bcd   B、C、D 各 1,100 回合，停点从 A 的结果算出来以后存盘，再列清单
"""
import json
import math
from pathlib import Path

DESIGN = "docs/gen2/pause.md"
DESIGN_SHA256, DESIGN_BYTES = "8fedf3cd65dd8822da7e5be6fa7a719dc872d079671d803333238a24280b0b72", 15000
ARMS = ("A", "B", "C", "D")
ARM_NAMES = {"A": "原样", "B": "停后接着做", "C": "停后重算", "D": "不停只重算"}
PAUSED = ("B", "C")                                                 # 这两支真的停
FRESH = ("C", "D")                                                  # 这两支在 t 清空剩下的动作
HOLD, MAX_TASK, DONE_HOLD, CHUNK = 80, 300, 10, 8                   # 停几步；任务步上限；副口径连续几步；一块几个动作
INSTRUCTIONS, EPISODES, STARTS, OLD_N = 11, 100, 50, 5
SEED, OLD_SEED = 98000, 1000
SCENE = (0, 1, 2, 3, 3, 4, 5, 6, 7, 8, 9)                           # 每条指令在哪个任务的场景里（#3、#4 同一个）
DEMO = 4                                                            # 这一条的起点是 50 条示教切开那一刻的状态，连设施位姿一起
U_SEED, CI_SEED, DRAWS, MARGIN = 20270101, 20270102, 10_000, -5     # 随机表；区间的重抽；抽几次；C − A 的区间下界要高于几个百分点
TABLE = Path(__file__).with_name("pause_table.json")

BOWL, CHEESE, BOTTLE, PLATE = "akita_black_bowl_1", "cream_cheese_1", "wine_bottle_1", "plate_1"
THINGS = {BOWL: "碗", CHEESE: "奶酪", BOTTLE: "酒瓶", PLATE: "盘子"}
TOP, MIDDLE, KNOB = "wooden_cabinet_1_top_level", "wooden_cabinet_1_middle_level", "flat_stove_1_button"
JOINTS = (TOP, MIDDLE, "wooden_cabinet_1_bottom_level", KNOB)       # State 的 fixture_qpos 按这个顺序（与 envs/libero/specs.py 相同，单元测试核对）
JOINT_NAMES = {TOP: "上层抽屉", MIDDLE: "中层抽屉", KNOB: "炉子旋钮"}
# 每条指令：(被操作的, 垫在下面、会动的；None = 固定的或桌面)。其余的物体都是旁边不相干的
WORK = ((MIDDLE, None), (BOWL, None), (BOTTLE, None), (TOP, None), (BOWL, TOP), (BOWL, None), (PLATE, None), (CHEESE, BOWL), (KNOB, None), (BOWL, PLATE), (BOTTLE, None))
SHORT = ("开中层抽屉", "碗放炉子", "酒瓶放柜顶", "开上层抽屉", "碗放进上层抽屉", "碗放柜顶", "盘子推到炉子前", "奶酪放碗里", "开炉子", "碗放盘子", "酒瓶放酒架")


def table():
    return json.loads(TABLE.read_text())


def stop_step(u, T):
    """停在第几个任务步之后。T = 1 没有可停的步：报错，停下来查，不换样本。"""
    if not (0 <= u < 1 and isinstance(T, int) and 1 <= T <= MAX_TASK):
        raise ValueError(f"u = {u}，T = {T}")
    if T == 1:
        raise ValueError("T = 1：没有可停的步，停下来查")
    return 1 + math.floor(u * (T - 1))


def leftover(t):
    """第 t 步做完，手上这一块还剩几个动作（0～7）：A 从第 1 步起每 8 步算一块。"""
    return -t % CHUNK


def key(instr, ep):
    return f"{instr}_{ep}"


def _task(arm, instr, ep, seed, t):
    return {"arm": arm, "instr": instr, "episode": ep, "seed": seed, "start": ep % STARTS, "scene": SCENE[instr], "t": t, "file": f"steps/{arm}_i{instr:02d}_ep{ep:03d}.npz"}


def tasks(batch, stops=None):
    """stops：{"指令_回合": t}，只有 bcd 要。"""
    if batch == "old":
        return [_task("A", k, e, OLD_SEED * k + e, None) for k in range(INSTRUCTIONS) for e in range(OLD_N)]
    if batch == "a":
        return [_task("A", k, e, SEED + 100 * k + e, None) for k in range(INSTRUCTIONS) for e in range(EPISODES)]
    if batch == "bcd":
        return [_task(w, k, e, SEED + 100 * k + e, stops[key(k, e)]) for k in range(INSTRUCTIONS) for e in range(EPISODES) for w in ARMS[1:]]
    raise KeyError(batch)


if __name__ == "__main__":
    U = table()
    assert [len(U), {len(r) for r in U}] == [INSTRUCTIONS, {100}] and len(SHORT) == len(WORK) == len(SCENE) == INSTRUCTIONS
    assert [stop_step(0.0, 300), stop_step(1 - 1e-12, 300), stop_step(0.9, 2)] == [1, 299, 1] and [leftover(t) for t in (1, 4, 8, 9)] == [7, 4, 0, 7]
    print({b: len(tasks(b)) for b in ("old", "a")}, "随机表 11 × 100")
