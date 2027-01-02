"""碗也靠看（Y，设计见 docs/gen2/pair.md 第 4 节和登记 e～i）：一样东西一份的那一半，碗和盘子规矩一个字不差。只用 numpy，默认没有入口用它。

    hand = Hand(boxes)                              # 手掌、左指、右指的外框，毫米，机器人自己知道
    one = One(lens, hand, c)                        # 一局一样一个；c：参考点离看得见那一面的平均，毫米，示教里量好的
    m, points, gone = one.clean(ring, depth, pose)  # 圈收 1 像素，去掉手里的点；pose = (手的位置 米, 朝向 3×3, 两指张开多少 米)
    row = one.look(n, why, m, points, wide, pose)   # 一张一次；why 照 V 的 Notes，只认前三样；wide = 看得见的不少于见过最大的八成
    carried(p, axis, was, now)                      # 拿在手里的：照手从那一张到现在怎么动，跟着搬
    Clock().take(looked)                            # 写死的钟：平常 40 毫秒，要找的那张 160
对形状照 X（perception/shape.py 的 Template），改的：最多 60 轮，转角的阻尼 3000，停得早一点，最多 400 个点；开局没见过的那一面不算对不上；多一个跟着手动的起点。
第二版（Y2，docs/gen2/pair2.md）多一个开关 whole，默认关：开着，对得上几成 = 对得上的 ÷ 取出来的全部，没见过的也在分母里。
报的位置 = o + t + R·c，三维都用。朝向只给竖轴 R·z：歪多少。绕竖轴转了多少看不出来，不给。不认东西是什么，也不问它在不在手里。
"""
import numpy as np

from cerebel.perception.place import AWAY, FEW, LOST, shrink
from cerebel.perception.shape import ENOUGH, FIRST, FIT, HIT, KINDS, LEAST_PAIRS, NEAR, OFF, SOFT, STEP, TIGHT, TURN, WIDE, Template, rotation

ROUNDS, STIFF, MOST, STILL, STEADY = 60, 3000.0, 400, 0.05, 0.0005  # 最多几轮；转角的阻尼；最多取几个点；挪不到几毫米而且转不到几弧度就停
GOOD, SOME = 0.9, 0.3                                               # 不到几成就再试跟着手动的；对得上的至少占全部的几成才算数
BEAT, PLAIN, SEARCH = 50, 40, 160                                   # 毫秒：几毫秒来一张；平常的、要找的一张两样一起算多久
UP = np.array([0.0, 0.0, 1.0])
__all__ = ["FIT", "KINDS", "OFF", "Clock", "Hand", "Mould", "One", "carried", "matrix", "tilt", "times"]


def matrix(q):
    """xyzw → 旋转矩阵。"""
    x, y, z, w = np.asarray(q, float) / np.linalg.norm(q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)], [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def times(p, q):
    """四元数相乘，xyzw：先转 q，再转 p。"""
    (a, b, c, d), (x, y, z, w) = p, q
    return np.array([d * x + a * w + b * z - c * y, d * y - a * z + b * w + c * x, d * z + a * y - b * x + c * w, d * w - a * x - b * y - c * z])


def tilt(axis):
    """竖轴现在朝哪边 → 把它从竖直转过去的最小的转动，xyzw。"""
    q = np.array([-axis[1], axis[0], 0.0, 1.0 + axis[2]])
    return q / np.linalg.norm(q)


def carried(p, axis, was, now):
    """was、now：(手的位置, 朝向 3×3)，那一张的和现在的。→ 搬过来的位置（单位照给的）、竖轴。"""
    (h0, H0), (h, H) = was, now
    D = H @ H0.T
    return h + D @ (p - h0), D @ axis


class Hand:
    def __init__(self, boxes):
        """boxes：[手掌、左指、右指][下、上][x, y, z]，毫米，在手的坐标系里，含边界。手指的照张开多少沿 y 挪。"""
        self.boxes = np.asarray(boxes, float)
        if self.boxes.shape != (3, 2, 3):
            raise ValueError("要三个外框")

    def has(self, points, pose):
        """points：毫米，世界系 → 每个点在不在手里。"""
        h, H, grip = pose
        p = (points - 1000 * np.asarray(h, float)) @ H
        inside = np.zeros(len(p), bool)
        for (low, high), y in zip(self.boxes, (0.0, 1000 * grip[0], 1000 * grip[1])):
            u = p - np.array([0.0, y, 0.0])
            inside |= ((u >= low) & (u <= high)).all(1)
        return inside


class Mould(Template):
    """第 0 张的样子照 X 存；对的时候多认一样：没见过的。"""
    whole = False                                                   # 打分的开关，默认关

    def land(self, q, t, R):
        """q：现在的点减 o → (搬回去以后减 o, 差 e，没有对应的是空值, 落到的那个像素的朝向, 是不是没见过的)。没见过的：落在模板的圈里，离那个像素的点不少于 NEAR，又比它离相机远。"""
        x, mat = (q - t) @ R, np.asarray(self.lens.mat, float)
        c = (x + self.o - self.eye) @ mat
        front, f, h = -c[:, 2], self.lens.focal, self.lens.size / 2
        ahead = front > 0
        z = np.where(ahead, front, 1.0)
        with np.errstate(over="ignore", invalid="ignore"):
            col, row = np.floor(f * c[:, 0] / z + h), np.floor(h - f * c[:, 1] / z)
        ok = ahead & (row >= 0) & (row < self.lens.size) & (col >= 0) & (col < self.lens.size)
        row, col = np.where(ok, row, 0).astype(int), np.where(ok, col, 0).astype(int)
        gap, facing = x - self.x[row, col], self.facing[row, col]
        ok &= np.isfinite(gap[:, 0])                                # 圈外的像素没有点
        far = np.square(np.where(ok[:, None], gap, 0.0)).sum(1)
        behind = np.where(ok[:, None], gap, 0.0) @ -mat[:, 2] > 0
        return x, np.where(ok & (far < NEAR ** 2), (gap * facing).sum(1), np.nan), facing, ok & (far >= NEAR ** 2) & behind

    def score(self, q, t, R):
        """→ (对得上几成：对得上的 ÷ 见过的；对得上的连全部的 SOME 都不到，记 0, 没见过的占几成)。whole 开着：对得上的 ÷ 全部，照实给。"""
        _, e, _, unseen = self.land(q, t, R)
        hit = int((np.abs(e[np.isfinite(e)]) < HIT).sum())
        if self.whole:
            return hit / len(q), float(unseen.mean())
        return hit / int((~unseen).sum()) if hit >= SOME * len(q) else 0.0, float(unseen.mean())

    def fit(self, q, t, R):
        """从 (t, R) 起一轮一轮地算 → (t, R, 对得上几成, 没见过的占几成, 走了几轮)。一轮怎么算照 X。"""
        rounds = 0
        for k in range(ROUNDS):
            x, e, facing, _ = self.land(q, t, R)
            ok = np.isfinite(e)
            if ok.sum() < LEAST_PAIRS:
                break
            x, e, facing = x[ok], e[ok], facing[ok]
            w = np.maximum(0.0, 1 - np.square(e / (WIDE if k < FIRST else TIGHT))) ** 2
            J = np.concatenate([facing, np.cross(x, facing)], 1)
            W = J * w[:, None]
            h = np.linalg.solve(W.T @ J + np.diag([SOFT] * 3 + [STIFF] * 3), -(W.T @ e))
            angle = float(np.linalg.norm(h[3:]))
            if angle > TURN:
                h = h * (TURN / angle)
            move, turn = h[:3], h[3:]
            far = float(np.linalg.norm(move))
            if far > STEP:
                move = move * (STEP / far)
            R = R @ rotation(turn).T
            t = t - R @ move
            rounds += 1
            if np.linalg.norm(move) < STILL and np.linalg.norm(turn) < STEADY:
                break
        return t, R, *self.score(q, t, R), rounds


NAN = float("nan")
NOTHING = {"fit": NAN, "unseen": NAN, "move": [NAN] * 3, "turn": [[NAN] * 3] * 3, "used": 0, "three": [NAN] * 3, "start": -1, "rounds": [0, 0, 0]}      # 没有对过的这几栏


class One:
    """一局里记着的：模板，上一次对上的姿态、位置和那一张的手。模板一局只做一次，按名字找回来也不重做。"""

    def __init__(self, lens, hand, c, whole=False):
        self.lens, self.hand, self.c, self.model, self.whole = lens, hand, np.asarray(c, float), None, whole
        self.t, self.R, self.at, self.pos = np.zeros(3), np.eye(3), None, np.full(3, np.nan)

    def clean(self, ring, depth, pose):
        """→ (收过 1 像素、去掉手以后的圈, 里面各点，米，按行优先, 去掉了几个)。"""
        m = shrink(ring)
        points = self.lens.points(m, depth)
        mine = self.hand.has(1000 * points, pose)
        row, col = np.nonzero(m)
        m[row[mine], col[mine]] = False
        return m, points[~mine], int(mine.sum())

    def keep(self, t, R, pose):
        self.t, self.R, self.at = t, R, (1000 * np.asarray(pose[0], float), pose[1])
        self.pos = (self.model.o + t + R @ self.c) / 1000

    def look(self, n, why, m, points, wide, pose):
        """→ {kind 五种里的哪一种，fit 对得上几成，unseen 没见过的占几成，move、turn 这一张自己试出来的平移（毫米）、旋转，used 取了几个点，three 三个起点各几成，start 用了哪个，rounds 各走几轮}。留着的位置在 self.pos，米。"""
        if why in (LOST, AWAY, FEW):
            return {"kind": why} | NOTHING
        if n == 0:
            self.model = Mould(self.lens, m, points)
            self.model.whole = self.whole
            self.keep(self.t, self.R, pose)
            return {"kind": FIT} | NOTHING | {"move": self.t.tolist(), "turn": self.R.tolist()}
        if self.model is None:                                      # 第 0 张没看清：没有模板，一律不算对上
            return {"kind": OFF} | NOTHING
        o = self.model.o
        q = 1000 * points[::-(-len(points) // MOST)] - o
        three, rounds, best, start = [NAN] * 3, [0, 0, 0], None, 0

        def attempt(i, t, R):
            nonlocal best, start
            got = self.model.fit(q, t, R)
            three[i], rounds[i] = got[2], got[4]
            if best is None or got[2] > best[2]:                    # 一样多就留前面的
                best, start = got, i
        attempt(0, self.t, self.R)
        if best[2] < GOOD:                                          # 当它长在手上：手从那一张到现在怎么动，它就怎么动
            h0, H0 = self.at
            D, h = pose[1] @ H0.T, 1000 * np.asarray(pose[0], float)
            attempt(1, h + D @ (o + self.t - h0) - o, D @ self.R)
        if best[2] < ENOUGH and wide:
            attempt(2, q.mean(0), np.eye(3))
        t, R, fit, unseen, _ = best
        kind = FIT if fit >= ENOUGH else OFF
        if kind == FIT:
            self.keep(t, R, pose)
        return {"kind": kind, "fit": fit, "unseen": unseen, "move": t.tolist(), "turn": R.tolist(), "used": len(q), "three": three, "start": start, "rounds": rounds}


class Clock:
    """第 m 张在 BEAT × m 毫秒送到，一张看完才看下一张；第 0 张看完那一刻是 0。→ 走完第几步才到手，整数毫秒算。"""

    def __init__(self):
        self.m, self.t = -1, 0

    def take(self, looked):
        self.m += 1
        if self.m:
            self.t = max(self.t, BEAT * self.m) + (SEARCH if looked else PLAIN)
        return -(-self.t // BEAT)


if __name__ == "__main__":
    from cerebel.perception.place import Lens
    a, b = np.array([0.1, -0.2, 0.3, 0.9]), np.array([0.5, 0.1, -0.4, 0.7])
    a, b = a / np.linalg.norm(a), b / np.linalg.norm(b)
    assert np.allclose(matrix(times(a, b)), matrix(a) @ matrix(b), atol=1e-14)
    z = rotation(np.array([0.3, -0.2, 0.9]))[:, 2]
    assert np.allclose(matrix(tilt(z)) @ UP, z, atol=1e-14) and tilt(z)[2] == 0 and tilt(UP).tolist() == [0, 0, 0, 1]
    c = Clock()
    assert [c.take(m in (0, 10)) for m in range(24)] == [0, 2, 3, 4, 5, 6, 7, 8, 9, 10, 14, 14, 15, 16, 17, 18, 18, 19, 20, 21, 22, 22, 23, 24]      # 第 10、11 张同一步到
    box = np.array([[[-1, -1, -1], [1, 1, 1]], [[-1, 0, 2], [1, 1, 3]], [[-1, -1, 2], [1, 0, 3]]], float)
    at = lambda *v: np.array([v], float)
    h, pose = Hand(box), (np.array([0.1, 0, 0]), np.eye(3), (0.004, -0.004))
    assert [bool(h.has(at(100 + x, y, z), pose)[0]) for x, y, z in ((1, 1, 1), (1.01, 0, 0), (0, 4, 2), (0, 5, 3), (0, 3.9, 2), (0, -4, 2), (0, -5.1, 2))] == [True, False, True, True, False, True, False]
    lens = Lens(np.array([0.0, 0.0, 1.0]), np.eye(3), 45.0, 256)    # 从 1 米高处直着往下看一个浅碟：z = 2r²，半径 7 厘米
    line = np.mgrid[:256, :256]
    ray = lens.rays(*line)

    def dish(at):
        x, y = -at[0], -at[1]
        a, b, c = 2 * np.square(ray[..., :2]).sum(-1), 4 * (ray[..., 0] * x + ray[..., 1] * y) + 1, 2 * (x * x + y * y) - 1 + at[2]
        d = np.where(a < 1e-12, -c / b, (-b + np.sqrt(b * b - 4 * a * c)) / np.where(a < 1e-12, 1, 2 * a))
        return np.where(np.hypot(ray[..., 0] * d + x, ray[..., 1] * d + y) <= 0.07, d, np.nan)
    hand = lambda y: (np.array([0.0, y, 0.3]), np.eye(3), (0.0, 0.0))
    s, home = One(lens, h, (0.0, 0.0, -3.0)), None
    for n, (where, y) in enumerate((((0.0, 0.0, 0.0), 0.0), ((0.004, -0.003, 0.0), 0.0), ((0.004, 0.157, 0.0), 0.16))):      # 第 2 张：跟着手走了 16 厘米，从上一次的姿态起对不上
        d = dish(where)
        m, p, gone = s.clean(np.isfinite(d), np.nan_to_num(d).astype(np.float32), hand(y))
        got = s.look(n, 0, m, p, False, hand(y))
        home = s.pos if n == 0 else home
        assert got["kind"] == FIT and gone == 0 and np.abs(1000 * (s.pos - home) - 1000 * np.array(where)).max() < 0.3 and got["start"] == (-1, 0, 1)[n], (n, got, 1000 * (s.pos - home))
    print("四元数、歪、钟、手里的点、对、跟着手动：自检通过")
