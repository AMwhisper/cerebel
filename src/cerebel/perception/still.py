"""盘子还在不在老地方，和写死的钟（W，设计见 docs/gen2/see.md 第 4 节和登记 f、h）。只用 numpy，默认没有入口用它。

    still = Still(lens)                             # 一局一个
    kind, share = still.look(why, ring, depth)      # 一张一次，照拍的次序；why 是眼睛报的那五种
    clock = Clock(slow)                             # 一局一个
    a = clock.take(looked)                          # 第 0、1、2 …… 张各走完第几步才到手，整数毫秒算
状态六种：前四种照眼睛的（新鲜、没找到、不在了、点太少）；挡住了的再分两种，看得见的点至少 SAME 落在脚印里是相容，不到是对不上。
脚印 = 最近一次新鲜那一张，圈收过 1 像素，换成三维，投到世界的水平面，GRID 一格（向下取整）；占了的格子 3×3 闭一次（先膨胀再腐蚀），再膨胀两次。图外算没落在里面。
只跟它自己刚才的样子比，不认形状；相容不改位置，也不等于没挪。
"""
import numpy as np

from cerebel.perception.place import AWAY, FEW, FRESH, HIDDEN, LOST, shrink

GRID, SAME, GROW, SPARE = 0.002, 0.95, 2, 4                         # 一格几米；至少几成落在里面；闭完再膨胀几次；四边留几格空
OFF, FITS = HIDDEN, 5                                               # 对不上、相容；别的四种照眼睛的编号
KINDS = {FRESH: "新鲜", LOST: "没找到", AWAY: "不在了", FEW: "点太少", OFF: "对不上", FITS: "相容"}
BEAT, PLAIN, SEARCH = 50, 20, 140                                   # 毫秒：几毫秒来一张；平常的、按名字找的一张算多久


def grow(m):
    """3×3 全 1 的核膨胀一次。"""
    p = np.pad(m, 1)
    a = p[:, :-2] | p[:, 1:-1] | p[:, 2:]
    return a[:-2] | a[1:-1] | a[2:]


class Footprint:
    def __init__(self, points):
        """points：[N, 2 或 3]，米，世界系。"""
        k = np.floor(np.asarray(points)[:, :2] / GRID).astype(np.int64)
        self.low = k.min(0) - SPARE
        m = np.zeros(k.max(0) - self.low + SPARE + 1, bool)
        m[tuple((k - self.low).T)] = True
        m = shrink(grow(m))
        for _ in range(GROW):
            m = grow(m)
        self.map = m

    def share(self, points):
        """几成的点落在里面。"""
        k = np.floor(np.asarray(points)[:, :2] / GRID).astype(np.int64) - self.low
        ok = ((k >= 0) & (k < self.map.shape)).all(1)
        return float(self.map[tuple(k[ok].T)].sum() / len(k))


class Still:
    """last：最近一次新鲜那一张的圈和深度；脚印碰到挡住了才画，画一次用到下一次新鲜。"""

    def __init__(self, lens):
        self.lens, self.last, self.print = lens, None, None

    def look(self, why, ring, depth):
        """→ (六种里的哪一种, 落在脚印里的比例；不用比的是空值)。"""
        if why == FRESH:
            self.last, self.print = (np.array(ring), np.array(depth)), None
        if why != HIDDEN:
            return why, float("nan")
        if self.print is None:
            self.print = Footprint(self.lens.points(shrink(self.last[0]), self.last[1]))
        share = self.print.share(self.lens.points(shrink(ring), depth))
        return FITS if share >= SAME else OFF, share


class Clock:
    """第 m 张在 BEAT × m + slow 毫秒送到，一张看完才看下一张；第 0 张看完那一刻是 0。看完的时刻除以 BEAT，向上取整 = 走完第几步才到手。"""

    def __init__(self, slow=0):
        self.slow, self.m, self.t = slow, -1, 0

    def take(self, looked):
        self.m += 1
        if self.m:
            self.t = max(self.t, BEAT * self.m + self.slow) + (SEARCH if looked else PLAIN)
        return -(-self.t // BEAT)


if __name__ == "__main__":
    c, d = Clock(), Clock(100)
    assert [c.take(m in (0, 5)) for m in range(12)] == [0, 2, 3, 4, 5, 8, 9, 9, 9, 10, 11, 12] and [d.take(m == 0) for m in range(4)] == [0, 4, 5, 6]
    at = lambda *k: (np.array(k, float) + 0.5) * GRID
    f = Footprint(at([0, 0], [0, 2], [10, 0]))                      # 闭：中间隔一格的连上；再往外长两格
    assert f.share(at([0, 1])) == 1 and f.share(at([2, 2], [-2, -2], [12, 2])) == 1 and f.share(at([3, 0], [0, 5], [500, 0], [-500, 3])) == 0 and f.share(at([0, 0], [5, 0])) == 0.5
    assert f.share(np.array([[-1e-9, 0.0]])) == 1 and np.floor(-1e-9 / GRID) == -1
    print("钟、脚印：自检通过")
