"""碗也靠看（Y）的眼睛那个进程：一张图看两样。模型各载入一份，碗、盘子各有自己的会话、钟、模板（设计见 docs/gen2/pair.md 第 4 节和登记 e、f）。用 torch、transformers。

    python -m cerebel.perception.pair_look --find gdino --share yes|no [--whole]     # 从标准输入收，往标准输出报；share：图的编码两样共用一份，用不用要明说，没有默认值；whole：打分的开关（pair.py，第二版用），默认关
认名字、跟踪、放掉旧图、管道的格式都照 V、X。开头多收三样：两样的名字，两个参考点，手的三个外框；每一张多收三样：拍这一张那一刻手的位置、朝向（xyzw）、两指张开多少。每一张报两行、两个圈。
"""
import argparse
import copy
import os
import sys
import time

import numpy as np

from cerebel.perception import look, shape_look
from cerebel.perception.pair import FIT, Hand, One, matrix
from cerebel.perception.place import PART, Lens, Notes, get, put


class Desk:
    """这一张图的编码放在这儿：谁先算的谁放，后看的拿去用。一张一清。"""

    def __init__(self, share):
        self.share, self.kept = share, None

    def clear(self):
        self.kept = None


class Sam(shape_look.Sam):
    """X 的跟踪，旧图照样放掉；另认得桌上那份编码。两样的会话各记各的帧号，放进去的时候照自己这边的。"""

    def __init__(self, device, desk):
        super().__init__(device, True)
        self.desk = desk

    def twin(self):
        """同一份模型，另一个会话。"""
        out = copy.copy(self)
        out.session = out.hint = None
        return out

    def follow(self, rgb):
        mine = len(self.session.processed_frames or ())             # 这一张在自己的会话里是第几帧
        if self.desk.share and self.desk.kept is not None:
            self.session.cache.cache_vision_features(mine, self.desk.kept)
        out = super().follow(rgb)
        if self.desk.share and self.desk.kept is None:
            self.desk.kept = self.session.cache.get_vision_features(mine)
        return out


class Eye:
    """什么时候按名字找，照 V 的两只钟，“上一次新鲜”换成“上一次对上了”，碗、盘子各走各的；同一张里两样都要找，只问一次。"""

    def __init__(self, trackers, finder, start=lambda: None, fresh=lambda: None, sync=lambda: None, clock=time.perf_counter, whole=False):
        self.trackers, self.finder, self.start, self.fresh, self.sync, self.clock, self.whole = trackers, finder, start, fresh, sync, clock, whole

    def begin(self, names, targets, lens, boxes, centres):
        self.names, self.targets, self.lens, hand = tuple(names), tuple(targets), lens, Hand(boxes)
        self.ones, self.notes = [One(lens, hand, c, self.whole) for c in centres], [Notes() for _ in targets]
        self.n, self.live = 0, [False] * len(self.targets)
        self.start()

    def ask(self, rgb):
        """→ (全部的框, 每一样的 (框或者 None, 分))。"""
        box, sure, every = self.finder(rgb, self.names, self.targets[0])
        return every, [(box, sure), *(look.best(every, t)[:2] for t in self.targets[1:])]

    def see(self, rgb, depth, pose):
        """pose：(手的位置, 朝向 3×3, 两指张开多少)。→ ([两行], [两个没收过的圈], 这一张的耗时, 找的时候全部的框)。耗时从图到手算起，到两样都对完为止，第 0 张连做模板一起；前后各同步一次显卡。"""
        self.sync()
        t0, n = self.clock(), self.n
        self.fresh()
        due = [note.due(n) for note in self.notes]                  # 看这一张以前就定；没找到框的也算找过
        every, found = self.ask(rgb) if any(due) else ([], None)
        rows, rings = [], []
        for i, (tracker, one, note) in enumerate(zip(self.trackers, self.ones, self.notes)):
            box, sure = None, float("nan")
            if due[i]:
                note.find, (box, sure) = n, found[i]
                if box is not None:
                    tracker.start(box=box)
                    self.live[i] = True
            ring, score = tracker.follow(rgb) if self.live[i] else (np.zeros(depth.shape, bool), float("nan"))
            m, points, gone = one.clean(ring, depth, pose)
            count, area = len(points), float((np.asarray(depth)[m].astype(np.float64) ** 2).sum() / self.lens.focal ** 2)
            why = note.judge(n, self.live[i], score, count, area)   # 见过最大的在这里更新；挡住没挡住的不看
            got = one.look(n, why, m, points, area >= PART * note.big, pose)
            kind = got.pop("kind")
            if kind == FIT:
                note.fresh, note.pos = n, one.pos
            spot = points.mean(0) if count else np.full(3, np.nan)
            rows.append({"n": n, "pos": note.pos.tolist(), "of": note.fresh, "fresh": kind == FIT, "why": kind, "score": float(score), "count": count, "gone": gone, "area": area, "big": note.big, "big_of": note.big_of, "spot": spot.tolist(),
                         "looked": due[i], "found": box is not None, "box": [float("nan")] * 4 if box is None else [float(v) for v in box], "box_score": float(sure), **got})
            rings.append(ring)
        self.sync()
        self.n += 1
        return rows, rings, self.clock() - t0, every


BEGIN = {"do", "names", "targets", "fovy", "size"}, {"pos", "mat", "boxes", "centres"}      # 眼睛只收这几样（头，数组）
SEE = {"do"}, {"rgb", "depth", "hand_pos", "hand_quat", "grip"}


def serve(eye, fin, fout, said=lambda: {}):
    """照 V 的 serve：等一条、报一条，那头关了管道就收工。收到别的东西就报错，不接着看。"""
    while fin.peek(1):
        head, a = get(fin)
        got, do = (set(head), set(a)), head.get("do")
        if do == "rest" and got == ({"do"}, set()):
            put(fout, said())
        elif do == "begin" and got == BEGIN:
            eye.begin(head["names"], head["targets"], Lens(a["pos"], a["mat"], head["fovy"], head["size"]), a["boxes"], a["centres"])
            put(fout, {"ok": True})
        elif do == "see" and got == SEE:
            rows, rings, sec, every = eye.see(a["rgb"], a["depth"], (a["hand_pos"], matrix(a["hand_quat"]), a["grip"]))
            put(fout, {"rows": rows, "sec": sec, "every": every}, **{f"mask{i}": np.packbits(m) for i, m in enumerate(rings)})
        else:
            raise ValueError(f"不收这样的消息：{sorted(got[0])} {sorted(got[1])}")


def main(find, share, whole=False):
    out = os.fdopen(os.dup(1), "wb")                                # 照 look.main：报数用原来的标准输出，别的字改道到标准错误
    os.dup2(2, 1)
    os.environ |= {"HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "HF_HUB_DISABLE_TELEMETRY": "1"}
    import torch
    import transformers
    torch.set_grad_enabled(False)
    device = torch.device("cuda")
    desk = Desk(share)
    sam = Sam(device, desk)
    sams = [sam, sam.twin()]

    def start():
        """一局开头：上一局的两个会话先放掉，显存的最高记录清零。"""
        for s in sams:
            s.session = None
        desk.clear()
        torch.cuda.reset_peak_memory_stats(device)
    eye = Eye(sams, look.FINDERS[find](device), start, desk.clear, torch.cuda.synchronize, whole=whole)
    here = {"pid": os.getpid(), "find": find, "pair": True, "free": True, "share": share, "torch": torch.__version__, "transformers": transformers.__version__, "device": torch.cuda.get_device_name(device),
            "dtypes": [str(sam.model.dtype), str(eye.finder.model.dtype)], "processors": [type(sam.processor.image_processor).__name__, type(eye.finder.processor.image_processor).__name__]}
    put(out, here | ({"whole": True} if whole else {}) | {"barred": look.barred()})
    with torch.inference_mode():
        serve(eye, sys.stdin.buffer, out, lambda: {"barred": look.barred(), "memory": torch.cuda.max_memory_allocated(device)})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--find", choices=[*look.FINDERS])
    p.add_argument("--share", choices=["yes", "no"])
    p.add_argument("--whole", action="store_true")
    a = p.parse_args()
    if a.find:
        if a.share is None:
            p.error("--share 用不用要明说")
        main(a.find, a.share == "yes", a.whole)
    else:                                                           # 自检：不载入模型
        asked = []

        class Still:
            """假跟踪：圈一直是空的。"""
            def start(self, box=None):
                asked.append(("start", tuple(box)))

            def follow(self, rgb):
                return np.zeros((8, 8), bool), -1.0

        def find(rgb, names, target):
            asked.append("ask")
            return look.best([["black bowl", 0.9, [0, 0, 1, 1]], ["plate", 0.8, [2, 2, 3, 3]]], target)
        e = Eye([Still(), Still()], find)
        e.begin(("black bowl", "plate"), ("black bowl", "plate"), Lens(np.zeros(3), np.eye(3), 45.0, 8), np.zeros((3, 2, 3)), np.zeros((2, 3)))
        got = [e.see(np.zeros((8, 8, 3), np.uint8), np.ones((8, 8), np.float32), (np.zeros(3), np.eye(3), (0.0, 0.0))) for _ in range(11)]
        assert asked == ["ask", ("start", (0, 0, 1, 1)), ("start", (2, 2, 3, 3))] * 2 and [g[0][0]["looked"] for g in got] == [True] + [False] * 9 + [True] and [r["why"] for r in got[3][0]] == [2, 2] and not look.barred()
        print("两样都要找只问一次、第 10 张再找、不该载入的：自检通过（不载入模型）")
