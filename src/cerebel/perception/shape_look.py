"""认整个形状（X）的眼睛那个进程：V 的 Eye、Sam 各写一个子类，认名字、跟踪、名字和次序、常数、收发的消息一个不改（设计见 docs/gen2/shape.md 第 4 节和登记 d、e、h）。用 torch、transformers。

    python -m cerebel.perception.shape_look --find gdino --free yes|no     # 从标准输入收，往标准输出报（place.serve）；free：看完一张就把以前的整图放掉，用不用要明说，没有默认值
收的和 V 一样，只有图、深度、标定、名字；报的在 V 那一行上另加对形状的几样。why 是新的五种：0 对上了，1 没找到，2 不在了，3 点太少，4 没对上；fresh 是 why == 0，pos、of 是最近一次对上了的。
"""
import argparse
import os
import sys

import numpy as np

from cerebel.perception import look, place
from cerebel.perception.place import PART, gauge
from cerebel.perception.shape import FIT, Shape


class Eye(place.Eye):
    """和 V 的差别只在看出圈以后：拿整个形状去对。什么时候按名字找，照 V 的两只钟，“上一次新鲜”换成“上一次对上了”。"""

    def __init__(self, tracker, finder, start=lambda: None, **kw):
        super().__init__(tracker, finder, **kw)
        self.start = start

    def begin(self, names, target, lens):
        super().begin(names, target, lens)
        self.shape = Shape(lens)
        self.start()

    def see(self, rgb, depth, outline=None):
        """→ (这一张的一行, 没收过的圈)。耗时从图、深度到手算起，到对完为止，第 0 张连做模板一起；前后各同步一次显卡。"""
        if outline is not None:
            raise ValueError("这只眼睛不收真轮廓")
        self.sync()
        t0, n, note = self.clock(), self.n, self.notes
        looked, box, sure, every = note.due(n), None, float("nan"), []
        if looked:                                                  # 看这一张以前就定；没找到框的也算找过
            note.find = n
            box, sure, every = self.finder(rgb, self.names, self.target)
            if box is not None:
                self.tracker.start(box=box)
                self.live = True
        mask, score = self.tracker.follow(rgb) if self.live else (np.zeros(depth.shape, bool), float("nan"))
        spot, count, area = gauge(mask, depth, self.lens)
        why = note.judge(n, self.live, score, count, area)          # 见过最大的在这里更新；挡住没挡住的不看
        got = self.shape.look(n, why, mask, depth, area >= PART * note.big)
        kind = got.pop("kind")
        if kind == FIT:
            note.fresh, note.pos = n, self.shape.pos
        self.sync()
        row = {"n": n, "pos": note.pos.tolist(), "of": note.fresh, "fresh": kind == FIT, "why": kind, "score": float(score), "count": count, "area": area, "big": note.big, "big_of": note.big_of, "spot": spot.tolist(),
               "looked": looked, "found": box is not None, "box": [float("nan")] * 4 if box is None else [float(v) for v in box], "box_score": float(sure), "every": every, **got, "sec": self.clock() - t0}
        self.n += 1
        return row, mask


class Sam(look.Sam):
    """free：每看完一张，把以前的整图换成空的占位（那些图后面再也不用）。别的照样会越攒越多，不叫封顶。"""

    def __init__(self, device, free):
        super().__init__(device)
        self.free = free

    def follow(self, rgb):
        out = super().follow(rgb)
        if self.free:
            let_go(self.session.processed_frames)
        return out


def let_go(frames):
    """{第几张: 整图}：最新那一张留着，以前的换成空的；几张还是几张。"""
    last = max(frames)
    for k, v in frames.items():
        if k < last and v.numel():
            frames[k] = v.new_empty(0)


def main(find, free):
    out = os.fdopen(os.dup(1), "wb")                                # 照 look.main：报数用原来的标准输出，别的字改道到标准错误
    os.dup2(2, 1)
    os.environ |= {"HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "HF_HUB_DISABLE_TELEMETRY": "1"}
    import torch
    import transformers
    torch.set_grad_enabled(False)
    device = torch.device("cuda")
    sam = Sam(device, free)

    def start():
        """一局开头：上一局的会话先放掉，显存的最高记录清零。"""
        sam.session = None
        torch.cuda.reset_peak_memory_stats(device)
    eye = Eye(sam, look.FINDERS[find](device), start, sync=torch.cuda.synchronize)
    here = {"pid": os.getpid(), "find": find, "shape": True, "free": free, "torch": torch.__version__, "transformers": transformers.__version__, "device": torch.cuda.get_device_name(device),
            "dtypes": [str(eye.tracker.model.dtype), str(eye.finder.model.dtype)], "processors": [type(eye.tracker.processor.image_processor).__name__, type(eye.finder.processor.image_processor).__name__]}
    place.put(out, here | {"barred": look.barred()})
    with torch.inference_mode():
        place.serve(eye, sys.stdin.buffer, out, lambda: {"barred": look.barred(), "memory": torch.cuda.max_memory_allocated(device)})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--find", choices=[*look.FINDERS])
    p.add_argument("--free", choices=["yes", "no"])
    a = p.parse_args()
    if a.find:
        if a.free is None:
            p.error("--free 用不用要明说")
        main(a.find, a.free == "yes")
    else:                                                           # 自检：不载入模型
        from types import SimpleNamespace as Sp
        some = lambda k: Sp(k=k, numel=lambda: k, new_empty=lambda n: some(n))
        f = {0: some(5), 1: some(5), 2: some(5)}
        let_go(f)
        assert [v.k for v in f.values()] == [0, 0, 5] and len(f) == 3 and not look.barred()
        print("放掉旧图、不该载入的：自检通过（不载入模型）")
