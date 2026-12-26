"""把"放完先抬手"写进「拿起、停住」的流程：核对用的清单（任务见 docs/gen2/retreat.md"写进流程"一节）。只用标准库。不是新实验：种子都是用过的，只与旧记录逐位比。

  off       关着，明说：C 的 96000～96009 × 三个去向，等 4 秒                 → runs/gen2_pickwait/wait/
  off_card  关着，照旧的那张卡片：同样的种子抽 2 个编号 × 三个去向               → runs/gen2_pickwait/card/
  on        打开，明说：E 的 97000～97009 × 三个去向，另加柜顶 21、175、235 号  → runs/gen2_retreat/main/ 里退开那一支
  on_card   打开，照重新教的卡片：97000～97009 × 三个去向                      → 同一批退开的记录
  entry     E 自己的中间层和记录器：三支各抽 2 回合（柜顶 5、175 号）            → runs/gen2_retreat/main/ 里各自那一支
"""
from cerebel.evaluation import pickwait_design as pd
from cerebel.evaluation import retreat_design as rd
from cerebel.evaluation.redirect_design import SOURCES

BEFORE = "ad3397a"                                                  # 改之前的最后一个提交；合成检查从这里取旧代码
OUT, OLD_C, OLD_E = "runs/gen2_retreat_adopt", "runs/gen2_pickwait", "runs/gen2_retreat"
FEW, CARD_FEW, EXTRA, ENTRY = 10, 2, (21, 175, 235), (5, 175)       # 编号：各去向前几个；照旧卡片的前几个；另加的柜顶；E 的旧做法抽的
ARMS = {"off": 30, "off_card": 6, "on": 33, "on_card": 30, "entry": 6}
NAMES = {"off": "关着，明说，与 C 第二关", "off_card": "关着，照旧卡片，与 C 第三关", "on": "打开，明说，与 E 的退开", "on_card": "打开，照重新教的卡片，与 E 的退开", "entry": "E 的旧做法，三支，与 E"}


def tasks():
    """每项 = 旧清单里的那一项，改文件名，加 arm（哪一组）和 old（与哪个旧记录比）。"""
    c = {(t["target"], t["episode"], t["card"]): t for b in ("wait", "card") for t in pd.tasks(b) if (t["carrier"], t["wait"]) == ("stove", pd.MAIN_WAIT)}
    e = {(t["way"], t["target"], t["episode"]): t for t in rd.tasks("main")}
    pick = [("off", f"{OLD_C}/wait", c[k, i, False]) for k in SOURCES for i in range(FEW)]
    pick += [("off_card", f"{OLD_C}/card", c[k, i, True]) for k in SOURCES for i in range(CARD_FEW)]
    pick += [("on", f"{OLD_E}/main", e["retreat", k, i]) for k in SOURCES for i in (*range(FEW), *(EXTRA if k == rd.CABINET else ()))]
    pick += [("on_card", f"{OLD_E}/main", dict(e["retreat", k, i], card=True)) for k in SOURCES for i in range(FEW)]
    pick += [("entry", f"{OLD_E}/main", e[w, rd.CABINET, i]) for w in rd.ORDER for i in ENTRY]
    return [dict(t, arm=arm, old=f"{root}/{t['file']}", file=f"{arm}/{t['file'].split('/')[-1]}") for arm, root, t in pick]


if __name__ == "__main__":
    n = {a: sum(t["arm"] == a for t in tasks()) for a in ARMS}
    assert n == ARMS
    print(n, sum(n.values()))
