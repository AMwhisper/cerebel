"""认整个形状（X）的接线：W 的 play、存法、裁判、镜像、手上的数、规则乙都照用，只换眼睛（设计见 docs/gen2/shape.md 第 4 节和登记）。W 的文件不改；没有任何入口用它。

    rig = Rig(); rig.eye("shape", log, free)        # 一个进程一份：真跑的场景；要眼睛的另开镜像和眼睛的进程，"see" 开的是 W 自己的
    arrays, meta, rgb = run(rig, kit, specs, t)     # 真跑清单里的一项；旧看图（see）整条走 W 的 run
    play(kit, t, se.Tape(...), ...)                 # 照存下的重放
W 的 play 认支名：听眼睛的只有 see、late。新看图进 play 的时候换成 see 这个名字（听眼睛、同一个中间层的类），出来再把状态的名字换成新的五种；清单、文件里还是 shape。
"""
import os
import subprocess
import sys

import numpy as np

from cerebel.evaluation import again as ag
from cerebel.evaluation import align as al
from cerebel.evaluation import align_design as ad
from cerebel.evaluation import plate as pl
from cerebel.evaluation import plate_design as pd
from cerebel.evaluation import see as se
from cerebel.evaluation import see_design as sd
from cerebel.evaluation import shape_design as xd
from cerebel.evaluation.pause import PauseLog
from cerebel.evaluation.pause_design import BOWL
from cerebel.evaluation.redirect import FRAME_KEYS
from cerebel.perception.place import get
from cerebel.perception.shape import KINDS
from cerebel.perception.still import Clock

FLOATS, INTS, BOOLS = ("fit", "move", "turn", "both"), ("used", "rounds"), ("again",)      # 比 V、W 多报的几样


def inside(t):
    """进 W 的 play 时用的样子。"""
    return t | {"arm": sd.SEE} if t["arm"] == xd.SHAPE else t


def play(kit, t, env, spec, ctl, text, raw_rule=False):
    r = se.play(kit, inside(t), env, spec, ctl, text, raw_rule)
    if t["arm"] == xd.SHAPE and "state" in r["event"]:
        r["event"]["state"] = KINDS[r["feed"].reports[r["feed"].k]["kind"]]
    return r


def pack(r, env, text):
    arrays, meta, rgb = se.pack(r, env, text)
    return arrays, meta | ({"kinds": {str(k): v for k, v in KINDS.items()}} if env.eyes else {}), rgb


class Link(pl.Link):
    """新的眼睛的进程；怎么送、怎么收照 V 的。free：看完一张放不放掉以前的整图。"""

    def __init__(self, log, free):
        env = dict(os.environ, HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1", PYTHONNOUSERSITE="1")
        self.proc = subprocess.Popen([sys.executable, "-u", "-m", "cerebel.perception.shape_look", "--find", "gdino", "--free", "yes" if free else "no"], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=log, env=env)
        self.hello, _ = get(self.proc.stdout)
        self.finder = "gdino"


class Eyes(se.Eyes):
    """一局的眼睛：镜像拍，新的眼睛看、对，这边只算钟。没有脚印。"""

    def begin(self, main, t):
        self.mirror.open(main, t["seed"])
        self.link.begin(*self.mirror.pose, pd.SIZE)
        self.clock = Clock(t["slow"])
        self.rows, self.rings, self.kept, self.whole = [], [], [], t["batch"] == xd.MAIN and t["arm"] == xd.SHAPE and t["episode"] in xd.WHOLE

    def look(self, n, flat):
        rgb, depth, truth, plate = self.mirror.shoot(flat)
        row, ring = self.link.see(rgb, depth)
        if row["n"] != n:
            raise RuntimeError(f"送的是第 {n} 张，报的是第 {row['n']} 张")
        a = self.clock.take(row["looked"])
        self.rows.append(row | {"kind": row["why"], "a": a, "inside_n": int(ring.sum()), "plate": plate, "rgb_sha": pl.digest(rgb), "depth_sha": pl.digest(depth), "share": np.nan, "still": np.nan})
        self.rings.append(np.packbits(ring))
        self.kept.append((depth[ring], np.packbits(truth), rgb if self.whole else None))
        return {"pos": np.array(row["pos"]), "of": row["of"], "kind": row["why"], "a": a}

    def arrays(self):
        out, said, rgb = super().arrays()
        del out["eye_share"], out["eye_still"]                      # W 的脚印那两栏：新看图没有
        for keys, kind in ((FLOATS, float), (INTS, np.int32), (BOOLS, bool)):
            out |= {f"eye_{k}": np.array([r[k] for r in self.rows], kind) for k in keys}
        return out, said, rgb


class Rig(se.Rig):
    def eye(self, kind, log, free=None):
        if kind == xd.SEE:
            super().eye(log)
        else:
            self.eyes = Eyes(se.Mirror(), Link(log, free))


def stage(scene, t, goal):
    """照清单里的一项把场景包好：里面 J 的 Placed，外面 P 的 Slide 或者 W 的 Hide，和 walk.place、again.place 摆的一样，只是方向从 X 的表里取。"""
    k, a, s, row = t["instr"], t["layout"], t["slide"], scene.state_spec.objects.index(BOWL)
    seat = al.Placed(scene, ad.loose(k), ad.moved(k, a), [] if a == ad.HERE else xd.angles(t["episode"]), goal)
    return se.Hide(seat, row) if t["batch"] == xd.GONE else ag.Slide(seat, row, s, s and ad.moved(k, s), t["after"], t["vector"] and ag.vector(t["vector"]))


class Real(se.Real):
    """W 的真跑，只有开头不一样：谁开着眼睛，方向从哪张表取。"""

    def __init__(self, rig, t, goal):
        self.rig, self.t, self.goal, self.eyes = rig, t, goal, rig.eyes if t["arm"] in xd.NEW_EYE else None
        self.sc = stage(rig.scene, t, goal)
        self.log, self.n, self.task = PauseLog(self.sc), 0, 0


def run(rig, kit, specs, t):
    """真跑清单里的一项 → (数组, meta, 整张彩色)。旧看图整条走 W 的。滑的那几局另记登记的向量。"""
    if t["arm"] == xd.SEE:
        if type(rig.eyes) is not se.Eyes:
            raise RuntimeError("旧看图要用 W 自己的眼睛")
        out = se.run(rig, kit, specs, t)
    else:
        s = specs[t["instr"]]
        if s["task_id"] != t["scene"] or len(rig.scene.init_states) != 50:
            raise RuntimeError("指令、场景、起点对不上")
        env = Real(rig, t, s["goal"])
        out = pack(play(kit, t, env, rig.scene.state_spec, rig.scene.control_spec, s["text"]), env, s["text"])
    out[1]["offset"] = t["vector"] and ag.vector(t["vector"])
    return out


def replay(kit, rec, t, spec, ctl, garble=True, raw_rule=False):
    """照存下的状态、报告重放中间层，真盘子换成乱码 → play 走出来的；走得比存下的还长 → None。写法照 W 的 replay，走的是这边的 play。"""
    pos, quat, row = *se.junk(t, len(rec["flat"])), spec.objects.index(se.PLATE)
    states = [{k: np.array(rec[f"state_{k}"][n]) for k in FRAME_KEYS} for n in range(len(rec["flat"]))]
    if garble:
        for s, p, q in zip(states, pos, quat):
            s["obj_pos"][row], s["obj_quat"][row] = p, q
    try:
        return play(kit, t, se.Tape(states, se.reports_of(rec)), spec, ctl, rec["meta"]["text"], raw_rule)
    except se.Longer:
        return None


def three_times(frames, log):
    """少占显存那一条，在单独的进程里跑：同一串画面，V 的 Eye、原来的钟，原来的写法看两遍，放掉旧图的看一遍。frames：[{rgb, depth, pose}] 一局一个，接着看。→ {哪一遍: [{rings, scores, found, memory, before} 一局一个]}。"""
    os.environ |= {"HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "HF_HUB_DISABLE_TELEMETRY": "1"}      # 要在载入 transformers 以前
    import torch

    from cerebel.perception import look, shape_look
    from cerebel.perception.place import Eye, Lens
    torch.set_grad_enabled(False)
    device, out = torch.device("cuda"), {}
    finder = look.Dino(device)
    for name in ("原来的一", "原来的二", "放掉的"):
        sam = shape_look.Sam(device, name == "放掉的") if name == "放掉的" else look.Sam(device)
        eye, out[name] = Eye(sam, finder, sync=torch.cuda.synchronize), []
        with torch.inference_mode():
            for f in frames:
                sam.session = None                                  # 上一局的先放掉，这一局的最高记录才是自己的
                torch.cuda.reset_peak_memory_stats(device)
                before = torch.cuda.memory_allocated(device)
                eye.begin(pd.NAMES, pd.TARGET, Lens(*f["pose"], pd.SIZE))
                rows, rings = zip(*(eye.see(a, b) for a, b in zip(f["rgb"], f["depth"])))
                out[name].append({"rings": np.array([np.packbits(m) for m in rings]), "scores": np.array([r["score"] for r in rows]), "found": [r["n"] for r in rows if r["found"]], "box": np.array([r["box"] for r in rows]), "memory": torch.cuda.max_memory_allocated(device), "before": before})
                print(name, len(rows), "张", file=log, flush=True)
        del sam, eye
        torch.cuda.empty_cache()
    return out


if __name__ == "__main__":
    from cerebel.evaluation import shape_synth
    raise SystemExit(0 if shape_synth.main() else 1)
