"""眼睛里和模型无关的一半（设计见 docs/gen2/plate.md 第 4 节和登记 d）：圈换成位置，量没量到，什么时候按名字再找，手上现在是哪个数；另有父进程和眼睛之间怎么传。只用 numpy。

    eye = Eye(tracker, finder)                      # finder 是 None 就是圈好档：第 0 帧收一次圈，以后不找
    eye.begin(names, target, lens)                  # 一局开头，什么都清空
    row, mask = eye.see(rgb, depth, outline=None)   # 一帧一次，照送来的次序从 0 数
finder(rgb, names, target) → (框或者 None, 分, 全部的框)。tracker.start(box=…) / start(outline=…) 新开一个会话，tracker.follow(rgb) → (圈, 存在分数)；这一帧先 start 再 follow。
图、深度都已经翻正，深度是沿相机前方的米数（不是到相机的直线距离）。报的是看得见那一面各点的平均，不是东西的中心；不认形状、颜色、大小。
"""
import json
import struct
import time
from dataclasses import dataclass

import numpy as np

LEAST, PART, WAIT, KEEP = 200, 0.8, 10, 4                           # 收过以后至少几个点；看得见的不少于见过最大的几成；两只钟各满几帧才再找；手上的数最多旧几步
FRESH, LOST, AWAY, FEW, HIDDEN = range(5)                           # 量到了；没有会话；存在分数不大于 0；点太少；挡住了
WHY = ("新鲜", "没找到", "不在了", "点太少", "挡住了")


@dataclass(frozen=True)
class Lens:
    """相机的标定：位置（世界系，米）、朝向（列 = 右、上、后）、竖直视角（度）、图是几行几列的方图。"""
    pos: np.ndarray
    mat: np.ndarray
    fovy: float
    size: int

    @property
    def focal(self):
        return 0.5 * self.size / np.tan(np.radians(self.fovy) / 2)

    def rays(self, row, col):
        """像素（从 0 数，可以是小数）的中心朝哪边，沿前方的长度是 1；世界系。"""
        r, c, f, h = np.asarray(row, float) + 0.5, np.asarray(col, float) + 0.5, self.focal, self.size / 2
        return np.stack([(c - h) / f, -(r - h) / f, -np.ones_like(r)], -1) @ np.asarray(self.mat, float).T

    def points(self, mask, depth):
        """圈里每个像素换成三维点，按行优先的次序。"""
        row, col = np.nonzero(mask)
        return np.asarray(self.pos, float) + self.rays(row, col) * np.asarray(depth)[row, col].astype(np.float64)[:, None]


def shrink(mask):
    """收 1 个像素：3×3 全 1 的核腐蚀一次，画面外当没有。"""
    p = np.pad(np.asarray(mask, bool), 1)
    a = p[:, :-2] & p[:, 1:-1] & p[:, 2:]
    return a[:-2] & a[1:-1] & a[2:]


def gauge(mask, depth, lens):
    """收过以后的圈 → (各点的平均，没有点是空值；几个点；看得见的面积，平方米：深度平方的和 / 焦距平方，只是投影的近似)。"""
    m = shrink(mask)
    n = int(m.sum())
    if not n:
        return np.full(3, np.nan), 0, 0.0
    return lens.points(m, depth).mean(0), n, float((np.asarray(depth)[m].astype(np.float64) ** 2).sum() / lens.focal ** 2)


class Notes:
    """一局里记着的几样。帧号 −1 = 还没有过。"""

    def __init__(self):
        self.big, self.big_of = 0.0, -1                             # 见过最大的面积，和它是哪一帧来的：整局不清，重找也不清
        self.fresh, self.find = -1, -1                              # 上一次新鲜、上一次找在第几帧
        self.pos = np.full(3, np.nan)                               # 上一次新鲜的位置

    def due(self, n):
        """第 n 帧该不该按名字找：看上一帧结束时的两只钟，都满 WAIT 才找；从来没有过算满。"""
        return all(k < 0 or n - k >= WAIT for k in (self.fresh, self.find))

    def judge(self, n, live, score, count, area):
        """第 n 帧量没量到，为什么 → FRESH 或者别的四种。live：有没有会话。"""
        if live and score > 0 and count >= LEAST and area > self.big:
            self.big, self.big_of = area, n
        return LOST if not live else AWAY if not score > 0 else FEW if count < LEAST else HIDDEN if area < PART * self.big else FRESH


def in_hand(of, n):
    """第 n 步手上的数能不能用：of 是它在哪一帧量的（−1 = 从来没有）。"""
    return of >= 0 and n - of <= KEEP


class Eye:
    def __init__(self, tracker, finder=None, sync=lambda: None, clock=time.perf_counter):
        self.tracker, self.finder, self.sync, self.clock = tracker, finder, sync, clock

    def begin(self, names, target, lens):
        self.names, self.target, self.lens = tuple(names), target, lens
        self.n, self.live, self.notes = 0, False, Notes()

    def see(self, rgb, depth, outline=None):
        """→ (这一帧的一行, 没收过的圈)。耗时从图、深度到手算起，到位置、有效都算完为止，前后各同步一次显卡。"""
        if (outline is not None) != (self.finder is None and self.n == 0):
            raise ValueError("真轮廓只有圈好档的第 0 帧给，而且一定要给")
        self.sync()
        t0, n, note = self.clock(), self.n, self.notes
        looked, box, sure, every = False, None, float("nan"), []
        if self.finder is None:
            if n == 0:
                self.tracker.start(outline=outline)
                self.live = True
        elif note.due(n):
            looked, note.find = True, n
            box, sure, every = self.finder(rgb, self.names, self.target)
            if box is not None:
                self.tracker.start(box=box)
                self.live = True
        mask, score = self.tracker.follow(rgb) if self.live else (np.zeros(np.shape(depth), bool), float("nan"))
        spot, count, area = gauge(mask, depth, self.lens)
        why = note.judge(n, self.live, score, count, area)
        if why == FRESH:
            note.fresh, note.pos = n, spot
        self.sync()
        row = {"n": n, "pos": note.pos.tolist(), "of": note.fresh, "fresh": why == FRESH, "why": why, "score": float(score), "count": count, "area": area, "big": note.big, "big_of": note.big_of, "spot": spot.tolist(),
               "looked": looked, "found": box is not None, "box": [float("nan")] * 4 if box is None else [float(v) for v in box], "box_score": float(sure), "every": every, "sec": self.clock() - t0}
        self.n += 1
        return row, mask


# ======================================================================
# 管道：一条消息 = 头的长度、头（JSON，里面写着后面跟哪几个数组）、数组的原始字节
# ======================================================================
def put(f, head, **arrays):
    arrays = {k: np.ascontiguousarray(v) for k, v in arrays.items()}
    text = json.dumps({"head": head, "arrays": [[k, v.dtype.str, v.shape] for k, v in arrays.items()]}).encode()
    f.write(struct.pack("<I", len(text)) + text)
    for v in arrays.values():
        f.write(v.tobytes())
    f.flush()


def fill(f, n):
    buf = bytearray(n)
    view, at = memoryview(buf), 0
    while at < n:
        k = f.readinto(view[at:])
        if not k:
            raise EOFError("管道断了")
        at += k
    return buf


def get(f):
    """→ (头, {名字: 数组})。"""
    said = json.loads(bytes(fill(f, struct.unpack("<I", fill(f, 4))[0])))
    return said["head"], {k: np.frombuffer(fill(f, int(np.dtype(t).itemsize * np.prod(s, dtype=np.int64))), t).reshape(s) for k, t, s in said["arrays"]}


BEGIN, SEE = ({"do", "names", "target", "fovy", "size"}, {"pos", "mat"}), ({"do"}, {"rgb", "depth"})      # 眼睛只收这几样（头，数组）；圈好档的第 0 帧另收 outline


def serve(eye, fin, fout, said=lambda: {}):
    """眼睛的进程：等一条、报一条，那头关了管道就收工。收到别的东西就报错，不接着看。said：一局看完（rest）时要另报的几样。"""
    while fin.peek(1):
        head, arrays = get(fin)
        got, do = (set(head), set(arrays)), head.get("do")
        if do == "rest" and got == ({"do"}, set()):
            put(fout, said())
        elif do == "begin" and got == BEGIN:
            eye.begin(head["names"], head["target"], Lens(arrays["pos"], arrays["mat"], head["fovy"], head["size"]))
            put(fout, {"ok": True})
        elif do == "see" and got[0] == SEE[0] and got[1] - {"outline"} == SEE[1]:
            row, mask = eye.see(arrays["rgb"], arrays["depth"], arrays.get("outline"))
            put(fout, row, mask=np.packbits(mask))
        else:
            raise ValueError(f"不收这样的消息：{sorted(got[0])} {sorted(got[1])}")


if __name__ == "__main__":
    import io
    lens = Lens(np.array([0.0, 0.0, 2.0]), np.eye(3), 90.0, 8)      # 从 2 米高处直着往下看，焦距 4 像素
    m = np.zeros((8, 8), bool)
    m[2:6, 1:7] = True
    assert shrink(m).sum() == 8 and shrink(np.ones((8, 8), bool)).sum() == 36 and not shrink(np.eye(8)).any()
    spot, count, area = gauge(m, np.full((8, 8), 2.0, np.float32), lens)
    assert count == 8 and np.isclose(area, 8 * 4 / 16, atol=1e-12) and np.allclose(spot, 0.0, atol=1e-12)
    note = Notes()
    assert note.due(0) and note.judge(0, True, 1.0, 200, 1.0) == FRESH and note.judge(1, True, 1.0, 200, 0.8) == FRESH and note.judge(2, True, 1.0, 200, 0.79) == HIDDEN and note.judge(3, True, 0.0, 999, 9.0) == AWAY and note.judge(4, True, 1.0, 199, 9.0) == FEW and note.judge(5, False, 1.0, 999, 9.0) == LOST and (note.big, note.big_of) == (1.0, 0)
    note.fresh, note.find = 4, 0
    assert [n for n in range(5, 16) if note.due(n)] == [14, 15] and in_hand(4, 8) and not in_hand(4, 9) and not in_hand(-1, 0)
    f = io.BytesIO()
    put(f, {"do": "see", "x": float("nan")}, a=np.arange(6, dtype=np.float32).reshape(2, 3), b=np.zeros((0, 2), bool))
    f.seek(0)
    head, got = get(f)
    assert head["do"] == "see" and np.isnan(head["x"]) and got["a"].tolist() == [[0, 1, 2], [3, 4, 5]] and got["b"].shape == (0, 2)
    print("换算、有效、什么时候找、手上的数、管道：自检通过")
