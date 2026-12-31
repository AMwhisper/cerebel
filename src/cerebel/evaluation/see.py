"""照眼睛走（W）的接线：手真的走，盘子在哪只听眼睛的，“放好了”自己判断（设计见 docs/gen2/see.md 第 4 节和登记）。P 的 Follow、N 的 Walk、V 的眼睛都不改，在外面各套一层；没有任何入口用它。

    rig = Rig(); rig.eye(log)                       # 一个进程一份：真跑的场景；要眼睛的另开镜像和眼睛的进程
    arrays, meta, rgb = run(rig, kit, specs, t)     # 真跑清单里的一项
    play(kit, t, Tape(...), ...)                    # 不开仿真：照存下的状态、报告重放中间层（核对第 5 条）
一步里的先后：策略出命令 → 真跑走一步 → 裁判读 → 镜像抄过去、拍、眼睛看 → 照写死的钟处理到手的 → 换好的状态交给中间层，规则乙在里面判 → 外面看要不要停。
Feed   手上的数：到手的最新一份里保留着的位置，高度只看变化，朝向填老地方的；没有新的就一直用旧的。看真值的几支原样转交
Swap   套在 Follow、Walk 上：reset、observe 收的都是 Feed 换过的，历史里存的也是；别的口子没有
Rule   规则乙，区域换成盘子的；接在中间层的 is_done 上，看的就是中间层自己收到的那一份状态
Judge  裁判：谓词、碗和左指、右指、手掌碰没碰着，在外面照真的场景另读，中间层、Feed、Rule 都拿不到
Mirror 只用来画的第二份场景：设施照真跑的摆，每一步抄整份状态。两份仿真轮着用同一个线程的 GL 环境，换的时候都要切过去
"""
import json
import time
from collections import Counter, deque

import numpy as np
from scipy.spatial.transform import Rotation

from cerebel.control import ControlAdapter
from cerebel.evaluation import again as ag
from cerebel.evaluation import align as al
from cerebel.evaluation import plate as pl
from cerebel.evaluation import plate_design as pd
from cerebel.evaluation import see_design as sd
from cerebel.evaluation import walk as wk
from cerebel.evaluation.pause import PauseLog
from cerebel.evaluation.pause_design import BOWL, PLATE
from cerebel.evaluation.redirect import FRAME_KEYS, digest, limited
from cerebel.evaluation.stopgo import Sampled
from cerebel.perception.place import AWAY, FRESH, Lens
from cerebel.perception.still import FITS, KINDS, Clock, Still
from cerebel.protocols import EefDelta, PolicyAction
from cerebel.runtime import StallDetector

PLACED, VANISHED, UNSEEN, SILENT = "放好了", "盘子不见了", "没看到盘子", "没报"
TOUCH = (("gripper0_leftfinger", "gripper0_finger_joint1_tip"), ("gripper0_rightfinger", "gripper0_finger_joint2_tip"), ("gripper0_right_gripper", "gripper0_eef"))      # 左指、右指、手掌，各是哪几个刚体


# ======================================================================
# 手上的数、换状态、规则乙
# ======================================================================
class Feed:
    """by_eye：盘子听不听眼睛的。报告一份一份 add 进来，arrive(n) 把走完第 n 步到手的照次序处理完。自己不收真的状态以外的记号，也不收真盘子。"""

    def __init__(self, by_eye, row):
        self.by_eye, self.row, self.reports = by_eye, row, []      # row：盘子在 obj_pos 里第几行
        self.k, self.new, self.rows = -1, 0, []

    def add(self, report):
        """report：{pos 保留着的位置, of 是哪一张量的, kind 六种里的哪一种, a 走完第几步到手}。"""
        self.reports.append(report)

    def arrive(self, n):
        self.new = 0
        while self.k + 1 < len(self.reports) and self.reports[self.k + 1]["a"] <= n:
            self.k += 1
            self.new += 1
        r = self.reports[self.k] if self.k >= 0 else {"of": -1, "kind": -1}
        self.rows.append((self.k, self.new, r["of"], r["kind"], *(self.plate() if self.k >= 0 and r["of"] >= 0 else (np.nan,) * 3)))

    def plate(self):
        """盘子算在哪：水平照最近一次新鲜的，高度 = 老地方的 + 这一次报的 − 头一次报的。"""
        p, first = self.reports[self.k]["pos"], self.reports[0]["pos"]
        return np.array([p[0], p[1], sd.Z + (p[2] - first[2])])

    def dress(self, state):
        if not self.by_eye:
            return state
        out = {k: np.array(v) for k, v in state.items()}
        out["obj_pos"][self.row], out["obj_quat"][self.row] = self.plate(), sd.Q
        return out

    @property
    def fresh(self):
        """这一步有没有新报告到，最新那份能不能信（新鲜或者相容）。看真值的永远有、永远能信。"""
        return (True, True) if not self.by_eye else (self.new > 0, self.reports[self.k]["kind"] in (FRESH, FITS))

    def lost(self, changed):
        """拿起来那一步以后才拍的、已经到手的，末尾连着几份“不在了”。"""
        n = 0
        for m in range(self.k, -1 if changed is None else changed, -1):
            if self.reports[m]["kind"] != AWAY:
                break
            n += 1
        return n if changed is not None else 0


class Rule:
    """规则乙：最近五步至少三步在区域里，而且这一步实发的是张爪；连着 HOLD 步，当步有新报告到、那份能信，才报。报告不行只是这一步不报，计数照样往下数。"""

    def __init__(self, bowl, plate):
        self.bowl, self.plate = bowl, plate

    def near(self, state):
        b, p = state["obj_pos"][self.bowl], state["obj_pos"][self.plate]
        return bool(np.sqrt((b[0] - p[0]) ** 2 + (b[1] - p[1]) ** 2) < sd.NEAR and b[2] >= p[2])

    def begin(self, state):
        self.last, self.count = deque([self.near(state)], maxlen=5), 0
        self.rows = [(self.last[-1], False, 0, False)]

    def push(self, state, grip, new, good):
        self.last.append(self.near(state))
        ok = len(self.last) == 5 and sum(self.last) >= 3 and grip < 0
        self.count = self.count + 1 if ok else 0
        say = self.count >= sd.HOLD and new and good
        self.rows.append((self.last[-1], ok, self.count, say))
        return say


class Swap:
    """照 Q 的 Late 的样子：中间层的 reset、observe 收的都是换过的。given：最里面真正收到的七项各一个摘要，次序照 FRAME_KEYS。"""

    def __init__(self, inner, *, feed, **kw):
        self.feed = feed
        super().__init__(inner, **kw)

    def note(self):
        return [digest(self.core.state[k]) for k in FRAME_KEYS]

    def reset(self, state, seed):
        super().reset(self.feed.dress(state), seed)
        self.given = [self.note()]

    def observe(self, state):
        ev = super().observe(self.feed.dress(state))
        self.given.append(self.note())
        return ev


class SeeFollow(Swap, ag.Follow):
    pass


class SeeWalk(Swap, wk.Walk):
    pass


# ======================================================================
# 走一局：真跑、重放共用
# ======================================================================
def play(kit, t, env, spec, ctl, text, raw_rule=False):
    """env：start() → 状态，step(命令, 停的第几步, 策略给的) → 状态，look(n) → 第 n 张的报告或者 None。→ 走出来的各样。
    raw_rule：故意弄错用的，规则乙去读换以前的状态。"""
    state, by_eye = env.start(), t["arm"] in sd.BY_EYE
    feed, rule, tap = Feed(by_eye, spec.objects.index(PLATE)), Rule(spec.objects.index(BOWL), spec.objects.index(PLATE)), wk.Tap(kit.policy)
    out = {"event": None, "feed": feed, "rule": rule, "mid": None, "tap": tap, "sent": [], "changed": None, "others": []}

    def look(n):
        r = env.look(n)
        if r is not None:
            feed.add(r)
        feed.arrive(n)
    look(0)
    if by_eye and feed.reports[0]["kind"] != FRESH:
        out["event"] = {"kind": UNSEEN, "step": 0}
        return out
    raw = {"state": state}
    inner = Sampled(tap, kit.cfg, kit.encode, lambda s: rule.push(raw["state"] if raw_rule else inner.state, mid.grip, *feed.fresh), name_emb=kit.name_emb, stall=StallDetector(), device=kit.device, done_hold=1, max_instr_steps=sd.LIMIT)
    out["mid"] = mid = tap.mid = (SeeWalk if t["arm"] == sd.TWICE else SeeFollow)(inner, feed=feed, on=True, **al.rows_of(t["instr"], spec), max_pos=ctl.pos_scale * ctl.limit, max_rot=ctl.rot_scale * ctl.limit, spec=spec, atoms=kit.goals)
    adapter = ControlAdapter(kit.action_spec, ctl)
    mid.reset(state, t["seed"])
    rule.begin(state if raw_rule else inner.state)
    mid.set_instruction(text)
    opened = False                                                  # 拿起来以后实发过张爪没有
    while out["event"] is None:
        n, cmd = mid.step + 1, mid.act()
        action = np.array(cmd.vec) if isinstance(cmd, PolicyAction) else None
        sent = adapter(cmd, state)
        mid.sent(sent)
        out["sent"].append(np.array(sent, dtype=np.float64))
        opened = opened or mid.changed is not None and float(sent[-1]) < 0
        state = raw["state"] = env.step(sent, 0, action, inner.fresh)
        look(n)
        kinds, ev = [], mid.observe(state)
        while ev is not None:
            kinds.append(ev.kind)
            ev = mid.more()
        out["others"] += [[n, k] for k in kinds if k not in ("done", "timeout")]
        if by_eye and not opened and feed.lost(mid.changed) >= sd.LOST:
            out["event"] = {"kind": VANISHED, "step": n}
        elif "done" in kinds:
            out["event"] = {"kind": PLACED, "step": n} | ({"age": n - feed.reports[feed.k]["of"], "state": KINDS[feed.reports[feed.k]["kind"]]} if by_eye else {})
        elif "timeout" in kinds:
            out["event"] = {"kind": SILENT, "step": n}
    out["changed"] = mid.changed
    if out["event"]["kind"] != SILENT:                              # 停住：外面一层锁住报的那一刻实测的位姿，爪子发 0；中间层冻住，不叫它
        p0, q0 = state["eef_pos"].copy(), state["eef_quat"].copy()
        for h in range(1, sd.STAY + 1):
            turn = (Rotation.from_quat(q0) * Rotation.from_quat(state["eef_quat"]).inv()).as_rotvec()
            sent = adapter(EefDelta(dpos=limited(p0 - state["eef_pos"], mid.max_pos), drot=limited(turn, mid.max_rot), gripper=0.0), state)
            out["sent"].append(np.array(sent, dtype=np.float64))
            state = env.step(sent, h, None, False)
    return out


class Longer(Exception):
    """重放走得比存下的还长：该停的时候没有停。"""


class Tape:
    """照存下的重放：状态一份一份给，命令只收不用。states：[{七项}]；reports：[{pos, of, kind, a}]，没有眼睛的是空的。"""

    def __init__(self, states, reports):
        self.states, self.reports, self.n = states, reports, 0

    def start(self):
        return self.states[0]

    def step(self, cmd, held, action, fresh):
        self.n += 1
        if self.n == len(self.states):
            raise Longer
        return self.states[self.n]

    def look(self, n):
        return self.reports[n] if n < len(self.reports) else None


# ======================================================================
# 真跑：场景、裁判、镜像和眼睛
# ======================================================================
def turn(scene):
    """把这一份仿真的 GL 环境切成现在用的。"""
    scene.physics.sim._render_context_offscreen.gl_ctx.make_current()


def under(ph):
    """把盘子放到桌子底下的地上，朝向不变，速度清零，刷新。"""
    a, v = ph._free_joint(PLATE)
    ph.mj_data.qpos[a:a + 3], ph.mj_data.qvel[v:v + 6] = sd.UNDER, 0.0
    ph.forward()


class Hide(ag.Slide):
    """半路没了：P 该滑第一段的那一步，执行命令以前，一次放到桌子底下。拿起来在第几步，照 Slide 自己认。"""

    def slide_due(self, s):
        return self.slide_lift is not None and s == self.slide_lift + 1

    def slide_push(self, s):
        ph = self.scene.physics
        before = ph.flat_state()
        under(ph)
        self.slide_rows.append((s, before, ph.flat_state()))
        self.slide_hits.append(sorted(ph.contacts_of(PLATE)))

    def slide_why(self):
        return "藏起来了" if self.slide_rows else "一直没拿起来"


class Judge:
    def __init__(self, scene, goal):
        ph = scene.physics
        m = ph.model
        self.scene, self.goal, self.rows = scene, goal, []
        self.bowl = m.body_name2id(ph.object_root_body(BOWL))
        self.hand = [{m.body_name2id(b) for b in g} for g in TOUCH]
        self.body, self.root = np.array(m.geom_bodyid), np.array(m.body_rootid)

    def read(self):
        """走完一步直接读，不刷新：接触表和谓词是同一刻的。"""
        d, on = self.scene.physics.data, [False] * 3
        for c in d.contact[:d.ncon]:
            a, b = int(self.body[c.geom1]), int(self.body[c.geom2])
            for x, y in ((a, b), (b, a)):
                if self.root[x] == self.bowl:
                    on = [w or y in g for w, g in zip(on, self.hand)]
        self.rows.append((bool(self.scene.check(self.goal)), *on))
        return self.rows[-1][0]


class Mirror:
    def __init__(self):
        from cerebel.envs.libero import LiberoGoalScene
        self.scene, self.cam = LiberoGoalScene(pd.TASK), None

    def open(self, main, seed):
        from cerebel.envs.libero.camera import Camera
        turn(self.scene)
        if self.cam is not None:
            self.cam.close()
        self.scene.reset(seed=seed, settle=0)
        self.scene.set_fixture_placement(main.fixture_placement())
        self.cam, self.root = Camera(self.scene, pd.CAMERA, pd.SIZE), self.scene.physics.object_root_body(PLATE)
        self.pose = self.cam.pose()

    def shoot(self, flat):
        """抄整份状态、刷新、拍 → 彩色、深度、看得见的真轮廓、真盘子的位置。"""
        turn(self.scene)
        ph = self.scene.physics
        ph.set_flat_state(flat)
        if any(not np.array_equal(a, b) for a, b in zip(self.pose, self.cam.pose())):
            raise RuntimeError("固定的相机动了")
        rgb, depth, ids = self.cam.shoot()
        return rgb, depth, self.cam.of(ids, self.root), np.array(ph.data.body_xpos[ph.model.body_name2id(self.root)])


class Eyes:
    """一局的眼睛：镜像拍，V 的 Link 看，脚印、钟在这边算。"""

    def __init__(self, mirror, link):
        self.mirror, self.link = mirror, link

    def begin(self, main, t):
        self.mirror.open(main, t["seed"])
        self.link.begin(*self.mirror.pose, pd.SIZE)
        self.still, self.clock = Still(Lens(*self.mirror.pose, pd.SIZE)), Clock(t["slow"])
        self.rows, self.rings, self.kept, self.whole = [], [], [], t["batch"] == sd.MAIN and t["arm"] == sd.SEE and t["episode"] in sd.WHOLE

    def look(self, n, flat):
        rgb, depth, truth, plate = self.mirror.shoot(flat)
        row, ring = self.link.see(rgb, depth)
        if row["n"] != n:
            raise RuntimeError(f"送的是第 {n} 张，报的是第 {row['n']} 张")
        t0 = time.perf_counter()
        kind, share = self.still.look(row["why"], ring, depth)
        ms = time.perf_counter() - t0
        a = self.clock.take(row["looked"])
        self.rows.append(row | {"kind": kind, "share": share, "still": ms, "a": a, "inside_n": int(ring.sum()), "plate": plate, "rgb_sha": pl.digest(rgb), "depth_sha": pl.digest(depth)})
        self.rings.append(np.packbits(ring))
        self.kept.append((depth[ring], np.packbits(truth), rgb if self.whole else None))
        return {"pos": np.array(row["pos"]), "of": row["of"], "kind": kind, "a": a}

    def arrays(self):
        R, put = self.rows, self.mirror.scene.fixture_placement()
        inside, truth, rgb = zip(*self.kept)
        out = {f"eye_{k}": np.array([r[k] for r in R], float) for k in (*pl.FLOATS, "share", "still", "plate")} | {f"eye_{k}": np.array([r[k] for r in R], np.int32) for k in (*pl.INTS, "kind", "a", "inside_n")} | {f"eye_{k}": np.array([r[k] for r in R], bool) for k in pl.BOOLS} | {f"eye_{k}": np.array([r[k] for r in R]) for k in ("rgb_sha", "depth_sha")}
        out |= {"eye_ring": np.array(self.rings), "eye_inside": np.concatenate(inside), "eye_truth": np.array(truth), "cam_pos": self.mirror.pose[0], "cam_mat": self.mirror.pose[1], "cam_fovy": np.array(self.mirror.pose[2]),
                "mirror_names": np.array(list(put)), "mirror_pos": np.array([p for p, _ in put.values()]), "mirror_quat": np.array([q for _, q in put.values()])}
        return out, {"sent": dict(self.link.told), "eye": self.link.hello, "last": self.link.rest(), "every": {r["n"]: r["every"] for r in R if r["looked"]}}, np.array(rgb) if self.whole else None


class Rig:
    def __init__(self):
        from cerebel.envs.libero import LiberoGoalScene
        self.scene, self.eyes = LiberoGoalScene(pd.TASK, substeps=True), None

    def eye(self, log):
        self.eyes = Eyes(Mirror(), pl.Link("gdino", log))

    def close(self):
        if self.eyes is not None:
            self.eyes.link.close()
            turn(self.eyes.mirror.scene)
            self.eyes.mirror.cam and self.eyes.mirror.cam.close()
            self.eyes.mirror.scene.close()
            turn(self.scene)
        self.scene.close()


class Real:
    """真跑的那一份：摆好、走、裁判读、记，有眼睛的每一步拍一张。"""

    def __init__(self, rig, t, goal):
        self.rig, self.t, self.goal, self.eyes = rig, t, goal, rig.eyes if t["arm"] in sd.EYED else None
        scene = rig.scene
        self.sc = (Hide(wk.place(scene, t, goal), scene.state_spec.objects.index(BOWL)) if t["batch"] == sd.GONE else ag.place(scene, t, goal, t["vector"] and ag.vector(t["vector"])))
        self.log, self.n, self.task = PauseLog(self.sc), 0, 0

    def start(self):
        scene = self.rig.scene
        turn(scene)
        state = self.sc.reset(scene.init_states[self.t["start"]], seed=self.t["seed"])
        if self.t["batch"] == sd.NONE:                              # 一开始就没有：放好以后把观测重新生成一次；这几局一步都不走
            under(scene.physics)
            state = scene.set_state(scene.physics.flat_state())
        self.log.start(state)
        self.judge = Judge(scene, self.goal)
        self.before = bool(scene.check(self.goal))
        if self.eyes:
            self.eyes.begin(scene, self.t)
        return state

    def step(self, cmd, held, action, fresh):
        turn(self.rig.scene)
        now = {"held": held, "sampled": fresh}
        self.log.before_step(now, action, cmd)
        state = self.sc.step(cmd)
        won = self.judge.read()
        self.n, self.task = self.n + 1, self.task + (held == 0)
        self.log.after_step(state, now, self.task, int(won))
        return state

    def look(self, n):
        return self.eyes.look(n, self.rig.scene.physics.flat_state()) if self.eyes else None

    def record(self, moved):
        """真跑这一份记下的 → (数组, 要写进 meta 的)。moved：走过没有；一步没走的没有动作数组。"""
        told = {"goal_true_at_start": self.before, "slid": self.sc.slide_told(), "placed": self.sc.scene.told, "steps": self.n, "scene_name": self.rig.scene.name}
        if not moved:
            f = self.log.fixtures
            return {a: np.array(v) for a, v in self.log.rows.items()} | {"fixture_names": np.array(list(f)), "fixture_pos": np.array([p for p, _ in f.values()]), "fixture_quat": np.array([q for _, q in f.values()])}, told
        got = self.log.arrays({})
        return {a: v for a, v in got.items() if a != "meta"} | self.sc.slide_arrays() | {"judge": np.array(self.judge.rows, bool)}, json.loads(str(got["meta"])) | told


def pack(r, env, text):
    """走出来的各样 → (要存的数组, 要写进 meta 的, 整张彩色或者 None)。"""
    feed, rule, mid = r["feed"], r["rule"], r["mid"]
    k, new, of, kind, *hand = zip(*feed.rows)
    arrays, meta = env.record(mid is not None)
    arrays |= {"hand_k": np.array(k, np.int32), "hand_new": np.array(new, np.int32), "hand_of": np.array(of, np.int32), "hand_kind": np.array(kind, np.int32), "hand_plate": np.array(hand, float).T}
    meta |= {"text": text, "event": r["event"], "changed": r["changed"], "others": r["others"], "kinds": {str(k): v for k, v in KINDS.items()}, "touch": ["左指", "右指", "手掌"]}
    if mid is not None:
        I, C, count, say = zip(*rule.rows)
        arrays |= r["tap"].arrays() | mid.arrays() | {"walk_chunk": np.stack(r["tap"].chunks), "given": np.array(mid.given), "sent": np.array(r["sent"]), "rule_in": np.array(I, bool), "rule_ok": np.array(C, bool), "rule_count": np.array(count, np.int32), "rule_say": np.array(say, bool)}
        meta |= {"samples": mid.core.samples, "calls": r["tap"].calls, "feeds": r["tap"].rows, "walk": mid.told(), "heard": mid.heard() if hasattr(mid, "heard") else None}
    rgb = None
    if env.eyes:
        eye, said, rgb = env.eyes.arrays()
        arrays |= eye
        meta |= said
    return arrays, json.loads(json.dumps(meta, ensure_ascii=False, default=lambda v: v.item())), rgb


def run(rig, kit, specs, t):
    """真跑清单里的一项。"""
    s = specs[t["instr"]]
    if s["task_id"] != t["scene"] or len(rig.scene.init_states) != 50:
        raise RuntimeError("指令、场景、起点对不上")
    env = Real(rig, t, s["goal"])
    return pack(play(kit, t, env, rig.scene.state_spec, rig.scene.control_spec, s["text"]), env, s["text"])


def reports_of(rec):
    """存下的每一张 → 重放用的报告。"""
    return [{"pos": p, "of": int(o), "kind": int(k), "a": int(a)} for p, o, k, a in zip(rec["eye_pos"], rec["eye_of"], rec["eye_kind"], rec["eye_a"])]


def junk(t, n):
    """核对第 5 条：盘子那一行的乱码，每一步一份 → (位置, 朝向)。"""
    rng = np.random.default_rng([sd.JUNK, sd.CELLS.index(t["cell"]), t["episode"]])
    q = rng.standard_normal((n, 4))
    return rng.uniform(-1, 1, (n, 3)), q / np.linalg.norm(q, axis=1, keepdims=True)


def replay(kit, rec, t, spec, ctl, garble=True, raw_rule=False):
    """照存下的状态、报告重放中间层，真盘子换成乱码 → play 走出来的；走得比存下的还长 → None。"""
    pos, quat, row = *junk(t, len(rec["flat"])), spec.objects.index(PLATE)
    states = [{k: np.array(rec[f"state_{k}"][n]) for k in FRAME_KEYS} for n in range(len(rec["flat"]))]
    if garble:
        for s, p, q in zip(states, pos, quat):
            s["obj_pos"][row], s["obj_quat"][row] = p, q
    try:
        return play(kit, t, Tape(states, reports_of(rec)), spec, ctl, rec["meta"]["text"], raw_rule)
    except Longer:
        return None


def tally(rows):
    """六种状态各几张。"""
    return dict(Counter(KINDS[int(k)] for k in rows))


if __name__ == "__main__":
    from cerebel.evaluation import see_synth
    see_synth.main()
