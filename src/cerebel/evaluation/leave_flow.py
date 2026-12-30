"""放完先退开（S）用的数，和怎么装（设计见 docs/gen2/leave.md 第 3、4 节和登记）。默认不装：新入口原来的配置、打字的入口都不动，也没有别的地方用它。

    rig = assemble(kit, scene, 目录, is_done, middle=middle("leave"))      # evaluation/entry_rig.py；不给 middle 就是现在的样子
四支只差这里的数，走的是同一份代码
  now    现在：抬高 0，整个关掉
  leave  退开：松手，直着抬 10 厘米，再照老四段走
  open   只松手：触发和 leave 一样，松完就照老四段走，不抬，也不量升了多少
  half   抬 6 厘米：触发和 leave 一样（照 10 厘米算），只把真抬的高度换成 6 厘米
规矩在 runtime/leave.py。装的时候查，不对就抛 WontStart，说清是哪一样。
"""
from dataclasses import replace

from cerebel.evaluation.entry_rig import WontStart
from cerebel.runtime.leave import Away, LeaveFirst, LeaveMiddle

NOW, LEAVE, LET_GO, HALF = "now", "leave", "open", "half"
AWAY = Away(up=0.10, to=0.10, least=0.05, near=0.005, wide=0.07, open_steps=15, steps=30)
WAYS = {NOW: replace(AWAY, up=0.0), LEAVE: AWAY, LET_GO: replace(AWAY, to=0.0), HALF: replace(AWAY, to=0.06)}
NUMBERS = ("max_speed", "max_rot", "pos_tol", "ang_tol", "max_phase_steps")      # 老四段的数，装的时候给什么就用什么


def check(way, away, lift_off):
    """这一支的数对不对，老规矩的一律退开开没开。"""
    if lift_off is None or not lift_off.always:
        raise WontStart("“放完一律退开”没有打开")
    if way == NOW:
        ok = away.up == 0
    elif way == LET_GO:
        ok = away.up > 0 and away.to == 0
    else:
        ok = away.up > 0 and 0 < away.least <= away.to <= away.up
    if not ok:
        raise WontStart(f"{way} 这一支的数不对：{away}")


def middle(way, cls=LeaveMiddle, away=None):
    """→ 交给 entry_rig.assemble 的 middle。cls：只多记东西的子类。away：合成检查用来换数。"""
    x = away or WAYS[way]

    def build(*args, repositioner, lift_off, **kw):
        check(way, x, lift_off)
        return cls(*args, repositioner=LeaveFirst(x, **{k: getattr(repositioner, k) for k in NUMBERS}), lift_off=lift_off, **kw)
    return build


if __name__ == "__main__":
    from cerebel.evaluation.entry_rig import ENTRY
    for w, a in WAYS.items():
        check(w, a, ENTRY["lift_off"])
        print(w, a)
    for w, a in ((LEAVE, WAYS[LET_GO]), (HALF, WAYS[NOW]), (NOW, AWAY), (LET_GO, AWAY)):
        try:
            check(w, a, ENTRY["lift_off"])
        except WontStart as e:
            print("不启动：", e)
        else:
            raise AssertionError(w)
