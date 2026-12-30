"""看一眼肘（T）用的数，和怎么装（设计见 docs/gen2/elbow.md 第 3、4 节和登记）。默认不装：新入口原来的配置、打字的入口都不动，也没有别的地方用它。

    rig = assemble(kit, scene, 目录, is_done, middle=middle("look"))       # evaluation/entry_rig.py；scene 要包着 envs/libero/slack.py，READABLE 说这一支读不读得到
五支只差这里的数，走的是同一份代码
  now    现在：抬高 0，整个关掉
  leave  退开：S 原样，不看
  early  够 8 就走：第一次升够 8 厘米就走，不看余量
  look   看一眼：第一次升够 8 厘米看一眼，余量不小于 0.1 弧度就走，不然照 S
  blind  看一眼，可是余量一直标成读不到：应当和 leave 一样。只有甲有
规矩在 runtime/glance.py，退开的数照 leave_flow。装的时候查，不对就抛 WontStart，说清是哪一样。
"""
from cerebel.evaluation import leave_flow as lf
from cerebel.evaluation.entry_rig import WontStart
from cerebel.runtime.glance import GlanceFirst, GlanceMiddle, Look

NOW, LEAVE, EARLY, LOOK, BLIND = "now", "leave", "early", "look", "blind"
AWAY = {w: lf.WAYS[lf.NOW if w == NOW else lf.LEAVE] for w in (NOW, LEAVE, EARLY, LOOK, BLIND)}
NEVER, GLANCE = Look(at=None, need=None), Look(at=0.080, need=0.1)
LOOKS = {NOW: NEVER, LEAVE: NEVER, EARLY: Look(at=0.080, need=None), LOOK: GLANCE, BLIND: GLANCE}
READABLE = {w: w != BLIND for w in LOOKS}                           # 机器人那边报不报得出来


def check(way, away, look, lift_off):
    """这一支的数对不对，老规矩的一律退开开没开。"""
    lf.check(lf.NOW if way == NOW else lf.LEAVE, away, lift_off)
    want = {NOW: (False, False), LEAVE: (False, False), EARLY: (True, False), LOOK: (True, True), BLIND: (True, True)}[way]
    if (look.at is not None, look.need is not None) != want:
        raise WontStart(f"{way} 这一支的那一眼不对：{look}")


def middle(way, cls=GlanceMiddle, away=None, look=None):
    """→ 交给 entry_rig.assemble 的 middle。cls：只多记东西的子类。away、look：合成检查用来换数。"""
    x, y = away or AWAY[way], look or LOOKS[way]

    def build(*args, repositioner, lift_off, **kw):
        check(way, x, y, lift_off)
        return cls(*args, repositioner=GlanceFirst(x, y, **{k: getattr(repositioner, k) for k in lf.NUMBERS}), lift_off=lift_off, **kw)
    return build


if __name__ == "__main__":
    from cerebel.evaluation.entry_rig import ENTRY
    for w in LOOKS:
        check(w, AWAY[w], LOOKS[w], ENTRY["lift_off"])
        print(w, AWAY[w], LOOKS[w], "读得到" if READABLE[w] else "读不到")
    for w, a, k in ((LOOK, AWAY[LOOK], NEVER), (LEAVE, AWAY[LEAVE], GLANCE), (EARLY, AWAY[EARLY], GLANCE), (NOW, AWAY[LEAVE], NEVER), (LOOK, AWAY[NOW], GLANCE)):
        try:
            check(w, a, k, ENTRY["lift_off"])
        except WontStart as e:
            print("不启动：", e)
        else:
            raise AssertionError(w)
