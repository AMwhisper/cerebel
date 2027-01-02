"""碗也靠看（Y）的接线：手真的走，碗、盘子在哪只听眼睛的，别的东西填老地方（设计见 docs/gen2/pair.md 第 4、5 节和登记 c～i）。P 的 Follow、W 的规则乙、裁判、换状态那一层照用，都不改；没有任何入口用它。

    rig = Rig(); rig.eye(log, share)                # 一个进程一份：真跑的场景；要眼睛的另开镜像和眼睛的进程
    arrays, meta, rgb = run(rig, kit, specs, t)     # 真跑清单里的一项
    replay(kit, rec, t, spec, ctl)                  # 不开仿真：照存下的状态、报告重放中间层，真的换成乱码
一步里的先后：策略出命令 → 真跑走一步 → 裁判读 → 镜像抄过去、拍、眼睛看两样 → 照写死的钟处理到手的 → 换好的状态交给中间层，规则乙在里面判，看的是没补过的那一份 → 外面看要不要停。
Feed     手上的数。碗、盘子 = 到手最新那一份里最近一次对上的；拿在手里的，碗照手从那一张到现在怎么动跟着搬。别的东西填老地方，手自己的照真的。看真值的几支原样转交
Perfect  完美的眼睛：位置、歪从环境那一步的状态读，别的和看图那支走同一份代码
第二版（Y2，docs/gen2/pair2.md）的两个开关默认都关：清单里那一项写着 near，报的那一步自己也要在区域里（Near）；Rig.eye 的 whole，眼睛那边换打分
“拿起来”有两个：真的那个是场景自己认的（P 的 Slide），管滑、藏、裁判；中间层认的是 mid.changed，管补、停、换目标。Feed、眼睛、中间层都拿不到真的那个
"""
import json
import os
import subprocess
import sys
from collections import Counter

import numpy as np
from scipy.spatial.transform import Rotation

from cerebel.control import ControlAdapter
from cerebel.evaluation import again as ag
from cerebel.evaluation import align as al
from cerebel.evaluation import align_design as ad
from cerebel.evaluation import pair_design as yd
from cerebel.evaluation import plate as pl
from cerebel.evaluation import plate_design as pd
from cerebel.evaluation import see as se
from cerebel.evaluation import see_design as sd
from cerebel.evaluation import walk as wk
from cerebel.evaluation.pause import PauseLog
from cerebel.evaluation.pause_design import BOWL, PLATE
from cerebel.evaluation.redirect import FRAME_KEYS, limited
from cerebel.evaluation.stopgo import Sampled
from cerebel.perception.pair import FIT, KINDS, UP, Clock, carried, matrix, tilt, times
from cerebel.perception.place import get
from cerebel.protocols import EefDelta, PolicyAction
from cerebel.runtime import StallDetector

BOTH, WHAT = (BOWL, PLATE), (yd.BOWL, yd.PLATE)                     # 两样在场景里叫什么、这里的短名；次序固定，碗在前
PLACED, SILENT = se.PLACED, se.SILENT
UNSEEN, VANISHED = ("没看到碗", "没看到盘子"), ("碗不见了", "盘子不见了")
ROOM = ("obj_pos", "obj_quat", "site_pos", "fixture_qpos")          # 不是手自己的那几项


class Places:
    """开跑以前从示教第 0 帧量好的：碗、盘子的朝向，别的东西的老地方。"""

    def __init__(self, said=None):
        said = said or yd.places()
        self.Q0 = [np.array(q, float) for q in said["Q0"]]
        self.old = {k: np.array(said[k], float) for k in ROOM}


# ======================================================================
# 手上的数
# ======================================================================
class Feed:
    """报告一份一份 add 进来；arrive(n, 状态) 记下这一步手在哪，把走完第 n 步到手的照次序收齐。不收真的碗、盘子，也不收场景认的拿起来。"""

    def __init__(self, by_eye, rows, places):
        self.by_eye, self.at, self.places = by_eye, rows, places    # at：碗、盘子在 obj_pos 里第几行
        self.reports, self.hands, self.k, self.new, self.rows, self.kept = [], [], -1, 0, [], []
        self.lifted, self.opened, self.plain = (lambda: None), False, None      # 中间层认的拿起来在第几步；那以后真的发过张爪没有；没补过的那一份，给规则乙

    def add(self, report):
        """report：{things: [碗, 盘子] 各 {pos 位置 米, axis 竖轴, of 最近一次对上的是哪一张, kind}, a 走完第几步到手}。pos、axis 是 of 那一张的。"""
        self.reports.append(report)

    def arrive(self, n, state):
        self.n, self.new = n, 0
        self.hands.append((np.array(state["eef_pos"], float), matrix(state["eef_quat"])))
        while self.k + 1 < len(self.reports) and self.reports[self.k + 1]["a"] <= n:
            self.k += 1
            self.new += 1
        now = self.reports[self.k]["things"] if self.k >= 0 else [{"of": -1, "kind": -1}] * 2
        self.rows.append([self.k, self.new, [x["of"] for x in now], [x["kind"] for x in now], False])

    def held(self):
        """碗在不在手里：中间层认了拿起来的下一步起，到那以后头一次真的发张爪的前一步为止。"""
        c = self.lifted()
        return c is not None and c <= self.n - 1 and not self.opened

    def dress(self, state):
        if not self.by_eye:
            self.plain = state
            return state
        out = {k: np.array(v) for k, v in state.items()} | {k: v.copy() for k, v in self.places.old.items()}
        plain = self.places.old["obj_pos"].copy()
        for i, (row, x) in enumerate(zip(self.at, self.reports[self.k]["things"])):
            p, axis = x["pos"], x["axis"]
            plain[row] = p
            if i == 0 and self.held():                              # 补出来的是推算，只拿去走，不拿去报
                self.rows[-1][4] = True
                p, axis = carried(p, axis, self.hands[x["of"]], self.hands[self.n])
            out["obj_pos"][row], out["obj_quat"][row] = p, times(tilt(axis), self.places.Q0[i])
        self.plain = {"obj_pos": plain}
        self.kept.append([out[k].copy() for k in ROOM] + [plain[list(self.at)]])
        return out

    @property
    def fresh(self):
        """这一步有没有新报告到，碗和盘子在最新那一张里是不是都对上了。看真值的永远有、永远能信。"""
        return (True, True) if not self.by_eye else (self.new > 0, all(x["kind"] == FIT for x in self.reports[self.k]["things"]))

    def lost(self):
        """已经到手的，从末尾往回数到第 1 张，碗、盘子各连着几份不是对上了。"""
        out = []
        for i in range(2):
            n = 0
            while self.k - n >= 1 and self.reports[self.k - n]["things"][i]["kind"] != FIT:
                n += 1
            out.append(n)
        return out


class Perfect:
    """完美的眼睛：每走完一步报一份，碗、盘子的位置取环境这一步的，歪 = 这一步的朝向相对第 0 步的。钟照看图的走，从来不用找。别的东西一样都不碰。"""

    def __init__(self, rows):
        self.at, self.clock = rows, Clock()

    def look(self, n, state):
        P, R = state["obj_pos"], [matrix(state["obj_quat"][r]) for r in self.at]
        if n == 0:
            self.first = R
        return {"a": self.clock.take(False), "things": [{"pos": np.array(P[r], float), "axis": now @ was.T @ UP, "of": n, "kind": FIT} for r, now, was in zip(self.at, R, self.first)]}


class Near(se.Rule):
    """规则乙多一样：报的那一步，给它的碗和盘子自己也要在区域里。不在就这一步不报，数照旧。"""

    def push(self, state, grip, new, good):
        return super().push(state, grip, new, good and self.near(state))


# ======================================================================
# 走一局：真跑、重放共用
# ======================================================================
def play(kit, t, env, spec, ctl, text, places, raw_rule=False):
    """env：start() → 状态，step(命令, 停的第几步, 策略给的, 是不是刚采样) → 状态，look(n, 状态) → 第 n 张的报告或者 None。写法照 W 的 play。raw_rule：故意弄错用的，规则乙去读换以前的状态。"""
    state, by_eye, rows = env.start(), t["arm"] in yd.BY_EYE, [spec.objects.index(o) for o in BOTH]
    feed, rule, tap, perfect = Feed(by_eye, rows, places), se.Rule(*rows), wk.Tap(kit.policy), Perfect(rows) if t["arm"] == yd.IDEAL else None
    if t.get("near"):
        rule = Near(*rows)
    out = {"event": None, "feed": feed, "rule": rule, "mid": None, "tap": tap, "sent": [], "changed": None, "others": [], "opened": None}

    def look(n, state):
        r = perfect.look(n, state) if perfect else env.look(n, state)
        if r is not None:
            feed.add(r)
        feed.arrive(n, state)
    look(0, state)
    if by_eye:
        for i, x in enumerate(feed.reports[0]["things"]):           # 两样都没看清，报碗
            if x["kind"] != FIT:
                out["event"] = {"kind": UNSEEN[i], "step": 0}
                return out
    raw = {"state": state}
    judged = lambda: raw["state"] if raw_rule else feed.plain
    inner = Sampled(tap, kit.cfg, kit.encode, lambda s: rule.push(judged(), mid.grip, *feed.fresh), name_emb=kit.name_emb, stall=StallDetector(), device=kit.device, done_hold=1, max_instr_steps=sd.LIMIT)
    out["mid"] = mid = tap.mid = se.SeeFollow(inner, feed=feed, on=True, **al.rows_of(t["instr"], spec), max_pos=ctl.pos_scale * ctl.limit, max_rot=ctl.rot_scale * ctl.limit, spec=spec, atoms=kit.goals)
    adapter = ControlAdapter(kit.action_spec, ctl)
    mid.reset(state, t["seed"])
    feed.lifted = lambda: mid.changed
    rule.begin(judged())
    mid.set_instruction(text)
    while out["event"] is None:
        n, cmd = mid.step + 1, mid.act()
        action = np.array(cmd.vec) if isinstance(cmd, PolicyAction) else None
        sent = adapter(cmd, state)
        mid.sent(sent)
        out["sent"].append(np.array(sent, dtype=np.float64))
        if mid.changed is not None and float(sent[-1]) < 0 and not feed.opened:
            feed.opened, out["opened"] = True, n
        state = raw["state"] = env.step(sent, 0, action, inner.fresh)
        look(n, state)
        kinds, ev = [], mid.observe(state)
        while ev is not None:
            kinds.append(ev.kind)
            ev = mid.more()
        out["others"] += [[n, k] for k in kinds if k not in ("done", "timeout")]
        gone = [i for i, many in enumerate(feed.lost()) if many >= sd.LOST] if by_eye and not feed.opened else []
        if gone:                                                    # 同一步又该报放好了的，算没了；两样都没了，报碗
            out["event"] = {"kind": VANISHED[gone[0]], "step": n}
        elif "done" in kinds:
            out["event"] = {"kind": PLACED, "step": n}
            if by_eye:
                now = feed.reports[feed.k]["things"]
                out["event"] |= {"age": [n - x["of"] for x in now], "state": [KINDS[x["kind"]] for x in now]}
        elif "timeout" in kinds:
            out["event"] = {"kind": SILENT, "step": n}
    out["changed"] = mid.changed
    if out["event"]["kind"] != SILENT:                              # 停住：照 W，锁住报的那一刻实测的位姿，爪子发 0；中间层冻住，不叫它
        p0, q0 = state["eef_pos"].copy(), state["eef_quat"].copy()
        for h in range(1, sd.STAY + 1):
            turn = (Rotation.from_quat(q0) * Rotation.from_quat(state["eef_quat"]).inv()).as_rotvec()
            sent = adapter(EefDelta(dpos=limited(p0 - state["eef_pos"], mid.max_pos), drot=limited(turn, mid.max_rot), gripper=0.0), state)
            out["sent"].append(np.array(sent, dtype=np.float64))
            state = env.step(sent, h, None, False)
    return out


class Tape(se.Tape):
    """照存下的重放：状态、报告一份一份给。"""

    def look(self, n, state):
        return super().look(n)


# ======================================================================
# 真跑：藏、镜像、眼睛
# ======================================================================
def under(ph, what):
    """把一样东西放到桌子底下的地上，朝向不变，速度清零，刷新。"""
    a, v = ph._free_joint(BOTH[WHAT.index(what)])
    ph.mj_data.qpos[a:a + 3], ph.mj_data.qvel[v:v + 6] = yd.UNDER[what], 0.0
    ph.forward()


class Hide(ag.Slide):
    """半路没了：一次放到桌子底下。盘子在 P 该滑第一段的那一步（真的拿起来的下一步），碗在第 DROP 步，都在执行命令以前。拿起来在第几步，照 Slide 自己认。"""

    def __init__(self, scene, thing, what):
        super().__init__(scene, thing)
        self.slide_hide = what

    def slide_due(self, s):
        return s == (yd.DROP if self.slide_hide == yd.BOWL else (self.slide_lift or -9) + 1)

    def slide_push(self, s):
        ph = self.scene.physics
        before = ph.flat_state()
        under(ph, self.slide_hide)
        self.slide_rows.append((s, before, ph.flat_state()))
        self.slide_hits.append(sorted(ph.contacts_of(BOTH[WHAT.index(self.slide_hide)])))

    def slide_why(self):
        return "藏起来了" if self.slide_rows else "一直没拿起来"


def stage(scene, t, goal):
    """照清单里的一项把场景包好：里面 J 的 Placed，外面 P 的 Slide 或者 Hide。"""
    k, a, s, row = t["instr"], t["layout"], t["slide"], scene.state_spec.objects.index(BOWL)
    seat = al.Placed(scene, ad.loose(k), ad.moved(k, a), [] if a == ad.HERE else yd.angles(t["cell"], t["episode"]), goal)
    return Hide(seat, row, t["hide"]) if t["batch"] in yd.GONE else ag.Slide(seat, row, s, s and ad.moved(k, s), t["after"], t["vector"] and ag.vector(t["vector"]))


class Mirror(se.Mirror):
    """W 的镜像，另认碗：两样各自看得见的真轮廓、真的原点。"""

    def open(self, main, seed):
        super().open(main, seed)
        self.roots = [self.scene.physics.object_root_body(o) for o in BOTH]

    def shoot(self, flat):
        """→ 彩色、深度、[碗, 盘子] 看得见的真轮廓、真的原点 [2, 3]。"""
        se.turn(self.scene)
        ph = self.scene.physics
        ph.set_flat_state(flat)
        if any(not np.array_equal(a, b) for a, b in zip(self.pose, self.cam.pose())):
            raise RuntimeError("固定的相机动了")
        rgb, depth, ids = self.cam.shoot()
        return rgb, depth, [self.cam.of(ids, r) for r in self.roots], np.array([ph.data.body_xpos[ph.model.body_name2id(r)] for r in self.roots])


class Link(pl.Link):
    """新的眼睛的进程；怎么送、怎么收照 V 的。share：图的编码两样共用一份没有。whole：打分的开关，默认关。"""

    def __init__(self, log, share, whole=False):
        env = dict(os.environ, HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1", PYTHONNOUSERSITE="1")
        self.proc = subprocess.Popen([sys.executable, "-u", "-m", "cerebel.perception.pair_look", "--find", "gdino", "--share", "yes" if share else "no", *(["--whole"] if whole else [])], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=log, env=env)
        self.hello, _ = get(self.proc.stdout)
        self.finder = "gdino"

    def begin(self, pos, mat, fovy, size, centres):
        self.told = Counter()
        self.ask({"do": "begin", "names": list(pd.NAMES), "targets": list(yd.NAMES), "fovy": fovy, "size": size}, pos=pos, mat=mat, boxes=np.array(yd.boxes(), float), centres=np.array(centres, float))

    def see(self, rgb, depth, state):
        """state：环境这一步报的，只拿手自己的三样。→ ([两行], [两个圈], 耗时, 找的时候全部的框)。"""
        said, got = self.ask({"do": "see"}, rgb=rgb, depth=depth, hand_pos=np.array(state["eef_pos"], float), hand_quat=np.array(state["eef_quat"], float), grip=np.array(state["gripper_qpos"], float))
        return said["rows"], [np.unpackbits(got[f"mask{i}"], count=depth.size).reshape(depth.shape).astype(bool) for i in range(2)], said["sec"], said["every"]


FLOATS = ("pos", "score", "area", "big", "spot", "box", "box_score", "fit", "unseen", "move", "turn", "three")
INTS, BOOLS = ("n", "of", "why", "count", "gone", "big_of", "used", "start", "rounds", "a", "inside_n"), ("fresh", "looked", "found")


class Eyes:
    """一局的眼睛：镜像拍，新的进程看两样，钟在这边算。centres：两个参考点，毫米。"""

    def __init__(self, mirror, link, centres):
        self.mirror, self.link, self.centres = mirror, link, centres

    def begin(self, main, t):
        self.mirror.open(main, t["seed"])
        self.link.begin(*self.mirror.pose, pd.SIZE, self.centres)
        self.clock, self.whole = Clock(), t["batch"] == yd.MAIN and t["arm"] == yd.PAIR and t["episode"] in yd.WHOLE
        self.rows, self.rings, self.kept, self.shots = [[], []], [[], []], [[], []], []

    def look(self, n, flat, state):
        rgb, depth, truth, real = self.mirror.shoot(flat)
        rows, rings, sec, every = self.link.see(rgb, depth, state)
        if any(r["n"] != n for r in rows):
            raise RuntimeError(f"送的是第 {n} 张，报的是第 {[r['n'] for r in rows]} 张")
        a = self.clock.take(any(r["looked"] for r in rows))         # 两样里有一样要找，这一张就算找的
        self.shots.append({"a": a, "sec": sec, "every": every, "real": real, "hand": np.r_[state["eef_pos"], state["eef_quat"], state["gripper_qpos"]], "rgb_sha": pl.digest(rgb), "depth_sha": pl.digest(depth), "rgb": rgb if self.whole else None})
        for i, (row, ring) in enumerate(zip(rows, rings)):
            self.rows[i].append(row | {"a": a, "inside_n": int(ring.sum())})
            self.rings[i].append(np.packbits(ring))
            self.kept[i].append((depth[ring], np.packbits(truth[i])))
        return report_of([(np.array(r["pos"]), [q["turn"] for q in self.rows[i]], r["of"], r["why"]) for i, r in enumerate(rows)], a)

    def arrays(self):
        S, put = self.shots, self.mirror.scene.fixture_placement()
        out = {"eye_a": np.array([s["a"] for s in S], np.int32), "eye_sec": np.array([s["sec"] for s in S]), "eye_hand": np.array([s["hand"] for s in S]), "eye_rgb_sha": np.array([s["rgb_sha"] for s in S]), "eye_depth_sha": np.array([s["depth_sha"] for s in S]),
               "cam_pos": self.mirror.pose[0], "cam_mat": self.mirror.pose[1], "cam_fovy": np.array(self.mirror.pose[2]), "mirror_names": np.array(list(put)), "mirror_pos": np.array([p for p, _ in put.values()]), "mirror_quat": np.array([q for _, q in put.values()])}
        for i, w in enumerate(WHAT):
            for keys, kind in ((FLOATS, float), (INTS, np.int32), (BOOLS, bool)):
                out |= {f"{w}_{k}": np.array([r[k] for r in self.rows[i]], kind) for k in keys}
            inside, truth = zip(*self.kept[i])
            out |= {f"{w}_ring": np.array(self.rings[i]), f"{w}_inside": np.concatenate(inside), f"{w}_truth": np.array(truth), f"{w}_real": np.array([s["real"][i] for s in S])}
        said = {"sent": dict(self.link.told), "eye": self.link.hello, "last": self.link.rest(), "every": {n: s["every"] for n, s in enumerate(S) if s["every"] or any(r[n]["looked"] for r in self.rows)}}
        return out, said, np.array([s["rgb"] for s in S]) if self.whole else None


def report_of(things, a):
    """眼睛报的两行 → 交给 Feed 的。things：[(留着的位置, 每一张自己的旋转, 最近一次对上的是哪一张, 状态)]；竖轴取最近一次对上的那一张的。"""
    return {"a": int(a), "things": [{"pos": pos, "axis": np.array(turns[of], float)[:, 2] if of >= 0 else np.full(3, np.nan), "of": int(of), "kind": int(kind)} for pos, turns, of, kind in things]}


class Rig(se.Rig):
    def eye(self, log, share, centres=None, whole=False):
        self.eyes = Eyes(Mirror(), Link(log, share, whole) if whole else Link(log, share), yd.places()["c"] if centres is None else centres)


class Real(se.Real):
    """W 的真跑；摆法、藏、眼睛换成这一份的。"""

    def __init__(self, rig, t, goal):
        self.rig, self.t, self.goal, self.eyes = rig, t, goal, rig.eyes if t["arm"] in yd.EYED else None
        self.sc = stage(rig.scene, t, goal)
        self.log, self.n, self.task = PauseLog(self.sc), 0, 0

    def start(self):
        scene = self.rig.scene
        se.turn(scene)
        state = self.sc.reset(scene.init_states[self.t["start"]], seed=self.t["seed"])
        if self.t["batch"] in yd.NONE:                              # 一开始就没有：放好以后把观测重新生成一次；这几局一步都不走
            under(scene.physics, self.t["hide"])
            state = scene.set_state(scene.physics.flat_state())
        self.log.start(state)
        self.judge = se.Judge(scene, self.goal)
        self.before = bool(scene.check(self.goal))
        if self.eyes:
            self.eyes.begin(scene, self.t)
        return state

    def look(self, n, state):
        return self.eyes.look(n, self.rig.scene.physics.flat_state(), state) if self.eyes else None

    def record(self, moved):
        arrays, told = super().record(moved)
        return arrays, told | {"lift": self.sc.slide_lift, "let": self.sc.slide_let, "shut": self.sc.slide_shut}      # 场景自己认的：真的拿起来、那以后头一次张爪、头一次合爪


def pack(r, env, text):
    """走出来的各样 → (要存的数组, 要写进 meta 的, 整张彩色或者 None)。"""
    feed, rule, mid = r["feed"], r["rule"], r["mid"]
    k, new, of, kind, held = zip(*feed.rows)
    arrays, meta = env.record(mid is not None)
    arrays |= {"hand_k": np.array(k, np.int32), "hand_new": np.array(new, np.int32), "hand_of": np.array(of, np.int32), "hand_kind": np.array(kind, np.int32), "hand_held": np.array(held, bool)}
    if feed.kept:
        arrays |= {f"mid_{a}": np.array(v) for a, v in zip((*ROOM, "plain"), zip(*feed.kept))}
    meta |= {"text": text, "event": r["event"], "changed": r["changed"], "opened": r["opened"], "others": r["others"], "kinds": {str(a): b for a, b in KINDS.items()}, "touch": ["左指", "右指", "手掌"]}
    if mid is not None:
        I, C, count, say = zip(*rule.rows)
        arrays |= r["tap"].arrays() | mid.arrays() | {"walk_chunk": np.stack(r["tap"].chunks), "given": np.array(mid.given), "sent": np.array(r["sent"]), "rule_in": np.array(I, bool), "rule_ok": np.array(C, bool), "rule_count": np.array(count, np.int32), "rule_say": np.array(say, bool)}
        meta |= {"samples": mid.core.samples, "calls": r["tap"].calls, "feeds": r["tap"].rows, "walk": mid.told(), "heard": mid.heard()}
    rgb = None
    if env.eyes:
        eye, said, rgb = env.eyes.arrays()
        arrays |= eye
        meta |= said
    return arrays, json.loads(json.dumps(meta, ensure_ascii=False, default=lambda v: v.item())), rgb


def run(rig, kit, specs, t):
    """真跑清单里的一项 → (数组, meta, 整张彩色)。滑的那几局另记登记的向量。"""
    s = specs[t["instr"]]
    if s["task_id"] != t["scene"] or len(rig.scene.init_states) != 50:
        raise RuntimeError("指令、场景、起点对不上")
    env = Real(rig, t, s["goal"])
    out = pack(play(kit, t, env, rig.scene.state_spec, rig.scene.control_spec, s["text"], Places() if t["arm"] in yd.BY_EYE else None), env, s["text"])
    out[1]["offset"] = t["vector"] and ag.vector(t["vector"])
    return out


# ======================================================================
# 照存下的重放
# ======================================================================
def reports_of(rec):
    """存下的每一张 → 重放用的报告。"""
    return [report_of([(rec[f"{w}_pos"][n], rec[f"{w}_turn"], rec[f"{w}_of"][n], rec[f"{w}_why"][n]) for w in WHAT], rec["eye_a"][n]) for n in range(len(rec["eye_a"]))]


def junk(t, n, spec):
    """真值没漏用的乱码，每一步一份：四样东西的位置、朝向，标记点，开度。"""
    rng = np.random.default_rng([yd.JUNK, yd.CELLS.index(t["cell"]), yd.ARMS.index(t["arm"]), t["episode"]])
    q = rng.standard_normal((n, len(spec.objects), 4))
    return {"obj_pos": rng.uniform(-1, 1, (n, len(spec.objects), 3)), "obj_quat": q / np.linalg.norm(q, axis=-1, keepdims=True), "site_pos": rng.uniform(-1, 1, (n, len(spec.sites), 3)), "fixture_qpos": rng.uniform(-1, 1, (n, 4))}


def replay(kit, rec, t, spec, ctl, places=None, garble=True, raw_rule=False):
    """照存下的状态重放中间层，环境给的换成乱码 → play 走出来的；走得比存下的还长 → None。看图：四样、标记点、开度全换，报告用存下的。完美的眼睛：碗、盘子两行留真的，报告照它重新生成，别的全换。"""
    n, own = len(rec["flat"]), [spec.objects.index(o) for o in BOTH] if t["arm"] == yd.IDEAL else []
    states = [{k: np.array(rec[f"state_{k}"][i]) for k in FRAME_KEYS} for i in range(n)]
    if garble:
        bad = junk(t, n, spec)
        for i, s in enumerate(states):
            keep = {k: s[k][own] for k in ("obj_pos", "obj_quat")}
            s |= {k: bad[k][i].copy() for k in ROOM}
            for k, v in keep.items():
                s[k][own] = v
    try:
        return play(kit, t, Tape(states, reports_of(rec) if t["arm"] == yd.PAIR else []), spec, ctl, rec["meta"]["text"], places or Places(), raw_rule)
    except se.Longer:
        return None


# ======================================================================
# 开跑以前：编码共用、示教第 0 帧
# ======================================================================
def three_times(frames, log):
    """编码共用那一条，在单独的进程里跑，只核跟踪的会话：同一串画面，各算各的看两遍，共用的看一遍。frames：[{rgb, depth}]，接着看。第 0 张两样按名字找；头一局照 REOPEN 只重开一样，框取头一遍里那一样前一张的圈的外框，三遍用同一个。→ {哪一遍: [{rings [张, 2, 字节], scores, found, boxes, memory, ms} 一局一个]}。"""
    os.environ |= {"HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "HF_HUB_DISABLE_TELEMETRY": "1"}      # 要在载入 transformers 以前
    import time

    import torch

    from cerebel.perception import look, pair_look
    torch.set_grad_enabled(False)
    device, out, kept = torch.device("cuda"), {}, {}
    finder = look.Dino(device)
    for name in ("各算的一", "各算的二", "共用的"):
        desk = pair_look.Desk(name == "共用的")
        sam = pair_look.Sam(device, desk)
        sams, out[name] = [sam, sam.twin()], []
        with torch.inference_mode():
            for g, f in enumerate(frames):
                for s in sams:
                    s.session = None
                torch.cuda.reset_peak_memory_stats(device)
                every = finder(f["rgb"][0], pd.NAMES, yd.NAMES[0])[2]
                first = [look.best(every, w)[0] for w in yd.NAMES]
                rings, scores, boxes, ms = [], [], [first], []
                for n, rgb in enumerate(f["rgb"]):
                    desk.clear()
                    torch.cuda.synchronize()
                    t0, pair = time.perf_counter(), []
                    for i, s in enumerate(sams):
                        box = first[i] if n == 0 else None
                        if g == 0 and n in yd.REOPEN and yd.REOPEN[n] == WHAT[i]:
                            kept.setdefault(n, pl.edges(rings[-1][i]))
                            box = kept[n]
                            boxes.append([n, WHAT[i], box])
                        if box is not None and np.isfinite(np.asarray(box, float)).all():
                            s.start(box=box)
                        pair.append(s.follow(rgb) if s.session is not None else (np.zeros(rgb.shape[:2], bool), float("nan")))
                    torch.cuda.synchronize()
                    ms.append(1000 * (time.perf_counter() - t0))
                    rings.append([m for m, _ in pair])
                    scores.append([v for _, v in pair])
                out[name].append({"rings": np.array([[np.packbits(m) for m in r] for r in rings]), "scores": np.array(scores), "found": [b is not None for b in first], "boxes": boxes, "memory": torch.cuda.max_memory_allocated(device), "ms": np.array(ms)})
                print(name, len(rings), "张", file=log, flush=True)
        del sam, sams
        torch.cuda.empty_cache()
    return out


class Demos:
    """示教第 0 帧：整份状态取原始文件的，设施照那一条自己的 model_file 摆，同一台相机、同一只眼睛。c 给 0，所以报的位置就是看得见那一面的平均 o。"""

    def __init__(self, rig):
        self.rig = rig

    def shoot(self, flat, xml):
        """→ (要存的数组, 要写进 meta 的)。"""
        scene, eyes = self.rig.scene, self.rig.eyes
        se.turn(scene)
        scene.reset(seed=0, settle=0)
        scene.use_demo_fixtures(xml)
        state = scene.set_state(flat)
        eyes.begin(scene, {"seed": 0, "batch": "ref", "arm": yd.PAIR, "episode": -1})
        eyes.look(0, np.array(flat, float), state)
        arrays, said, _ = eyes.arrays()
        return arrays | {"flat": np.array(flat, float)} | {f"state_{k}": state[k] for k in FRAME_KEYS}, said


if __name__ == "__main__":
    from cerebel.evaluation import pair_synth
    raise SystemExit(0 if pair_synth.main() else 1)
