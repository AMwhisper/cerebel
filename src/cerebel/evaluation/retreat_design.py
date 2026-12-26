"""放完先抬手，再移位：设计稿（docs/gen2/retreat.md）里写死的数和各批清单。只用标准库。

支：as_is 原样；retreat 退开（停满以后、移位之前插 20 步，目标高度加 6 厘米，净升高不到 5 厘米就交还）；wait 多等（同样插 20 步，高度加 0，不看升没升）。
  old    第 6 节第 2 条：C 的旧种子 96000～96009 × 三个去向，只跑原样，与 C 的旧记录从头到尾逐位比
  main   柜顶 原样、退开各 400，多等 200；炉子、盘子 原样、退开各 200。种子 = 97000 + 编号，起点 = 编号 % 50
"""
from cerebel.evaluation.pickwait_design import CARRIERS, LAST, MAIN_WAIT, SCENE, STARTS, STOVE
from cerebel.evaluation.redirect_design import NAMES, SOURCES, TEXT

DESIGN = "docs/gen2/retreat.md"
DESIGN_SHA256, DESIGN_BYTES = "c8a5252d9f32b3457569e71eda935665a8596825f2f1c5c554f2c196bacc2ab9", 12583
INSERT, RISE, NEED = 20, 0.06, 0.05                                 # 插几步；抬多高、至少净升多少才算退开（米）
WAYS = {"as_is": None, "retreat": RISE, "wait": 0.0}                # 插的那段目标高度加多少；None = 什么都不插
WAY_NAMES = {"as_is": "原样", "retreat": "退开", "wait": "多等"}
NOT_CLEAR = "not_clear"                                             # 没退开：交还的理由；整个回合的结束原因是 handback:not_clear
CABINET, OTHERS = 5, (1, 9)                                         # 柜顶；炉子、盘子
SEEDS = {"old": 96000, "main": 97000}
OLD_N, FULL_N, HALF_N = 10, 400, 200
ARMS = (("as_is", CABINET, FULL_N), ("retreat", CABINET, FULL_N), ("wait", CABINET, HALF_N), *((w, k, HALF_N) for k in OTHERS for w in ("as_is", "retreat")))
CI_SEED, DRAWS, MARGIN = 20261231, 10_000, -3                       # 第 2 条判据：区间下界要高于 −3 个百分点
STILL, STILL_MOVE = 10, 1e-3                                        # 碗静没静：插的最后几步；最多移动多少米
ORDER = ("as_is", "retreat", "wait")


def _task(way, target, ep, seed):
    return {"group": "steps", "way": way, "carrier": "stove", "wait": MAIN_WAIT, "target": target, "episode": ep, "start": ep % STARTS, "seed": seed + ep, "scene": SCENE, "then": [STOVE], "tail": LAST, "card": False,
            "file": f"steps/{way}_{target}_ep{ep:03d}.npz"}


def tasks(batch):
    if batch == "old":
        return [_task("as_is", k, e, SEEDS["old"]) for k in SOURCES for e in range(OLD_N)]
    if batch == "main":
        return [_task(w, k, e, SEEDS["main"]) for w, k, n in ARMS for e in range(n)]
    raise KeyError(batch)


def old_file(t):
    """这一回合在 C 第二关里的文件名。"""
    return f"steps/{t['carrier']}_w{t['wait']:03d}_{t['target']}_ep{t['episode']:03d}.npz"


if __name__ == "__main__":
    assert CARRIERS["stove"] == TEXT[1] and set(NAMES) == {CABINET, *OTHERS}
    for b in SEEDS:
        print(b, len(tasks(b)))
