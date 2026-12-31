"""认整个形状（X，设计见 docs/gen2/shape.md 第 4 节和登记 e）：记住第 0 张看全的整个形状，以后每一张拿看得见的那些点去对，对得上才改位置、才算看清楚了。只用 numpy，默认没有入口用它。

    s = Shape(lens)                                 # 一局一个
    row = s.look(n, why, ring, depth, wide)         # 一张一次，照拍的次序；why 是照 V 的 Notes 判的，这里只认前三样；wide = 看得见的面积不少于见过最大的八成
长度在里面都用毫米，报出去的位置是米。姿态 = 平移 t、旋转 R：模板上的点 x，现在在 R(x − o) + o + t，o 是第 0 张各点的平均。
    e = 朝向 ·（x − 落到的那个像素的点），w = max(0, 1 − (e/s)²)²，J = [朝向, (x − o) × 朝向]
    解 (Σ w J Jᵀ + diag(0.001 ×3, 30000 ×3)) h = −Σ w J e；R ← R·exp(转角)ᵀ，t ← t − R·平移
不认东西是什么，不假设平放、不假设是圆的。只通过了“对得上”和“点够多”两道检查，不等于位置唯一：只露出平底中间一小块，真的横着挪了，照样能原地全对上。
"""
import numpy as np

from cerebel.perception.place import AWAY, FEW, FRESH, LOST, shrink

FIT, OFF = FRESH, 4                                                 # 对上了、没对上；另三种照 V 的编号
KINDS = {FIT: "对上了", LOST: "没找到", AWAY: "不在了", FEW: "点太少", OFF: "没对上"}
ENOUGH, HIT, NEAR = 0.6, 2.0, 10.0                                  # 至少几成对得上；差不到几毫米算对得上；落到的点离得不到几毫米才算有对应
WIDE, TIGHT, FIRST, ROUNDS = 6.0, 3.0, 8, 25                        # 权的窗口（毫米）先宽后窄，头几轮用宽的；最多几轮
MOST, LEAST_PAIRS, LEAST_ROUND = 800, 30, 6                         # 最多取几个点；有对应的至少几个才解；一个点周围至少几个点才有朝向
SOFT, STIFF = 0.001, 30000.0                                        # 平移、转角的阻尼
TURN, STEP, STILL, STEADY = 0.15, 8.0, 0.02, 0.0002                 # 一轮最多转几弧度、挪几毫米；挪不到几毫米而且转不到几弧度就停


def rotation(r):
    """转动向量 → 旋转矩阵，exp。"""
    a = float(np.linalg.norm(r))
    if a < 1e-12:
        return np.eye(3)
    x, y, z = np.asarray(r) / a
    k = np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]])
    return np.eye(3) + np.sin(a) * k + (1 - np.cos(a)) * (k @ k)


def around(a, k=2):
    """每个像素周围 (2k + 1)² 个像素的和，图外当 0。"""
    p = np.pad(a, ((k + 1, k), (k + 1, k))).cumsum(0).cumsum(1)
    n = 2 * k + 1
    return p[n:, n:] - p[:-n, n:] - p[n:, :-n] + p[:-n, :-n]


class Template:
    """第 0 张：每个像素的点（减 o，毫米）和朝向，照图的样子放着，没有的是空值。"""

    def __init__(self, lens, mask, points):
        """mask：收过 1 像素的圈；points：里面每个像素的三维点，米，按行优先。"""
        self.lens, size = lens, mask.shape
        row, col = np.nonzero(mask)
        self.home = np.asarray(points).mean(0)                      # o，米：和 V 报的平均是同一个数
        self.o, self.eye = 1000 * self.home, 1000 * np.asarray(lens.pos, float)
        x = 1000 * np.asarray(points) - self.o
        self.x, self.facing = np.full((*size, 3), np.nan), np.full((*size, 3), np.nan)
        self.x[row, col] = x
        r = slice(row.min(), row.max() + 1), slice(col.min(), col.max() + 1)
        inside, local, at = mask[r], np.where(mask[r][..., None], self.x[r], 0.0), (row - row.min(), col - col.min())
        n = around(inside.astype(float))[at]
        mean = np.stack([around(local[..., i])[at] for i in range(3)], -1) / n[:, None]
        spread = np.stack([np.stack([around(local[..., i] * local[..., j])[at] / n - mean[:, i] * mean[:, j] for j in range(3)], -1) for i in range(3)], -2)
        d = np.linalg.eigh(spread)[1][..., 0]                       # 最小的那个特征值对应的方向
        d[((self.eye - self.o - x) * d).sum(1) < 0] *= -1           # 朝着相机那边
        ok = n >= LEAST_ROUND
        self.facing[row[ok], col[ok]] = d[ok]

    def meet(self, q, t, R):
        """q：现在的点减 o → (搬回模板的样子的点减 o, 差 e，没有对应的是空值, 落到的那个像素的朝向)。"""
        x = (q - t) @ R
        c = (x + self.o - self.eye) @ np.asarray(self.lens.mat, float)      # 右、上、后
        front, f, h = -c[:, 2], self.lens.focal, self.lens.size / 2
        ahead = front > 0
        z = np.where(ahead, front, 1.0)
        with np.errstate(over="ignore", invalid="ignore"):
            col, row = np.floor(f * c[:, 0] / z + h), np.floor(h - f * c[:, 1] / z)
        ok = ahead & (row >= 0) & (row < self.lens.size) & (col >= 0) & (col < self.lens.size)
        row, col = np.where(ok, row, 0).astype(int), np.where(ok, col, 0).astype(int)
        gap, facing = x - self.x[row, col], self.facing[row, col]
        ok &= np.isfinite(facing[:, 0]) & (np.square(gap).sum(1) < NEAR ** 2)      # 圈外的点是空值，比出来是假
        return x, np.where(ok, (gap * facing).sum(1), np.nan), facing

    def share(self, q, t, R):
        """对得上几成：没有对应的算没对上。"""
        e = self.meet(q, t, R)[1]
        return float((np.abs(e[np.isfinite(e)]) < HIT).sum() / len(q))

    def fit(self, q, t, R):
        """从 (t, R) 起一轮一轮地算 → (t, R, 对得上几成, 走了几轮)。"""
        rounds = 0
        for k in range(ROUNDS):
            x, e, facing = self.meet(q, t, R)
            ok = np.isfinite(e)
            if ok.sum() < LEAST_PAIRS:
                break
            x, e, facing = x[ok], e[ok], facing[ok]
            w = np.maximum(0.0, 1 - np.square(e / (WIDE if k < FIRST else TIGHT))) ** 2
            J = np.concatenate([facing, np.cross(x, facing)], 1)
            W = J * w[:, None]
            h = np.linalg.solve(W.T @ J + np.diag([SOFT] * 3 + [STIFF] * 3), -(W.T @ e))
            angle = float(np.linalg.norm(h[3:]))
            if angle > TURN:                                        # 整个乘上同一个数，平移也跟着缩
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
        return t, R, self.share(q, t, R), rounds


NOTHING = {"fit": float("nan"), "move": [float("nan")] * 3, "turn": [[float("nan")] * 3] * 3, "used": 0, "rounds": [0, 0], "again": False, "both": [float("nan")] * 2}      # 没有对过的这几栏


class Shape:
    """一局里记着的：模板，上一次对上的姿态和位置。模板一局只做一次，按名字找回来也不重做。"""

    def __init__(self, lens):
        self.lens, self.model = lens, None
        self.t, self.R, self.pos = np.zeros(3), np.eye(3), np.full(3, np.nan)

    def look(self, n, why, ring, depth, wide):
        """→ {kind 五种里的哪一种，fit 对得上几成，move、turn 这一张自己试出来的平移（毫米）、旋转，used 取了几个点，rounds 两次各走几轮，again 从头对过没有，both 两次各几成}。留着的位置在 self.pos，米。"""
        if why in (LOST, AWAY, FEW):
            return {"kind": why} | NOTHING
        m = shrink(ring)
        points = self.lens.points(m, depth)
        if n == 0:
            self.model = Template(self.lens, m, points)
            self.pos = self.model.home.copy()
            return {"kind": FIT} | NOTHING | {"move": self.t.tolist(), "turn": self.R.tolist()}
        if self.model is None:                                      # 第 0 张没看清：没有模板，一律不算对上
            return {"kind": OFF} | NOTHING
        q = 1000 * points[::-(-len(points) // MOST)] - self.model.o
        t, R, first, rounds = self.model.fit(q, self.t, self.R)
        best, second, more, again = first, float("nan"), 0, bool(first < ENOUGH and wide)
        if again:
            t2, R2, second, more = self.model.fit(q, q.mean(0), np.eye(3))
            if second > first:
                t, R, best = t2, R2, second
        kind = FIT if best >= ENOUGH else OFF
        if kind == FIT:
            self.t, self.R, self.pos = t, R, self.model.home + t / 1000
        return {"kind": kind, "fit": best, "move": t.tolist(), "turn": R.tolist(), "used": len(q), "rounds": [rounds, more], "again": again, "both": [first, second]}


if __name__ == "__main__":
    from cerebel.perception.place import Lens
    r = np.array([0.3, -0.2, 0.5])
    A = rotation(r)
    assert np.allclose(A @ A.T, np.eye(3), atol=1e-14) and np.isclose(np.arccos((np.trace(A) - 1) / 2), np.linalg.norm(r), atol=1e-12) and np.allclose(A @ r, r, atol=1e-14)
    assert around(np.ones((6, 6)))[[0, 2, 5], [0, 2, 3]].tolist() == [9, 25, 15]
    lens = Lens(np.array([0.0, 0.0, 1.0]), np.eye(3), 45.0, 256)    # 从 1 米高处直着往下看一个浅碟：z = 2r²，半径 7 厘米
    line = np.mgrid[:256, :256]
    ray = lens.rays(*line)

    def dish(at):
        """射线和碟子的交点：沿前方的深度，没有的是空值。"""
        x, y = -at[0], -at[1]
        a, b, c = 2 * np.square(ray[..., :2]).sum(-1), 4 * (ray[..., 0] * x + ray[..., 1] * y) + 1, 2 * (x * x + y * y) - 1 + at[2]
        d = np.where(a < 1e-12, -c / b, (-b + np.sqrt(b * b - 4 * a * c)) / np.where(a < 1e-12, 1, 2 * a))
        return np.where(np.hypot(ray[..., 0] * d + x, ray[..., 1] * d + y) <= 0.07, d, np.nan)
    s, half = Shape(lens), line[1] < 128
    for n, (at, seen) in enumerate((((0.0, 0.0, 0.0), True), ((0.004, -0.003, 0.0), half))):
        d = dish(at)
        got = s.look(n, FRESH, np.isfinite(d) & seen, np.nan_to_num(d).astype(np.float32), n == 0)
        if n == 1:
            assert got["kind"] == FIT and np.abs(1000 * (s.pos - s.model.home) - [4, -3, 0]).max() < 0.1 and not got["again"], (got, s.pos - s.model.home)
    assert s.look(3, AWAY, np.zeros((256, 256), bool), d, False)["kind"] == AWAY and np.abs(1000 * (s.pos - s.model.home) - [4, -3, 0]).max() < 0.1
    print("旋转、周围的和、盖住一半挪了 5 毫米还对得上：自检通过")
