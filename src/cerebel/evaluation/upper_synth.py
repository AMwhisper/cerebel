"""上层直接指挥（U）的合成检查和假记录（设计见 docs/gen2/upper_direct.md 第 6 节第 5、6、8 条和登记），不开仿真，不联网，不用显卡。

    python -m cerebel.evaluation.upper_synth
真的 director.py、relay.py、装配、执行器、运行循环、逐步记录；场景、策略、上层模型是假的。旧记录由 T、R 的接线现造。
Town    T 的假世界（elbow_synth.Limb）加中层抽屉、推得动的盘子、画得出图、碗会在手里滑
Hands   S 的假策略多会两句：打开中层抽屉、把盘子推到炉子前
"""
import contextlib
import types
from collections import Counter
from functools import cache

import numpy as np

from cerebel.config import Config
from cerebel.evaluation import elbow_stats as et
from cerebel.evaluation import elbow_synth as es
from cerebel.evaluation import inflow_synth as syn
from cerebel.evaluation import leave_synth as ss
from cerebel.evaluation import upper_plan as plan
from cerebel.evaluation import upper_run as ur
from cerebel.evaluation import upper_stats as us
from cerebel.evaluation.inflow_synth import BOWL, OBJECTS, PLATE, TEXTS

MIDDLE, PUSH = TEXTS[0], TEXTS[6]
MID_SHELF, FRONT = "wooden_cabinet_1_middle_region", "main_table_stove_front_region"
HANDLE, PUSHED = np.array([0.07, -0.17, 1.03]), 0.05                # 中层抽屉的把手；盘子推多远算到了
GOALS = [{0: [["open", MID_SHELF]], 6: [["on", PLATE, FRONT]]}.get(k, g) for k, g in enumerate(ss.GOALS)]
GOAL_OF = dict(zip(TEXTS, GOALS))
REGIONS = {t: dict(r, pos_mean=[*r["pos_mean"][:2], max(r["pos_mean"][2], 1.155)]) if t == TEXTS[8] else r for t, r in es.REGIONS.items()}


# ======================================================================
# 假世界
# ======================================================================
class Town(es.Limb):
    """slide_bowl：(从第几步, 到第几步) 拿着的碗在手里往下滑一截，过后又回来。relapse：炉子打开以后过几步自己又关上。"""
    slide_bowl, relapse = None, None

    def reset(self, init=None, seed=None, fixtures=None):
        self.mid, self.drawn, self.lit = 0.0, 0, 0                  # 中层抽屉拉开多少；画过几张；炉子开了几步
        super().reset(init, seed, fixtures)
        self.plate0 = self.at[PLATE].copy()
        return self.state()

    def state(self):
        s = super().state()
        s["fixture_qpos"][1] = getattr(self, "mid", 0.0)
        if self.slide_bowl and self.held == BOWL and self.slide_bowl[0] <= self.t - self.t0 < self.slide_bowl[1]:
            s["obj_pos"][OBJECTS.index(BOWL)][2] -= 0.25
        return s

    def flat(self):
        f = super().flat()
        f[11 + 7 * len(OBJECTS)] = getattr(self, "mid", 0.0)
        return f

    def step(self, cmd):
        was = self.p.copy()
        super().step(cmd)
        if np.linalg.norm(self.p - HANDLE) < 0.04:
            self.mid = max(self.mid - 0.03, -0.15)
        d = self.at[PLATE] - self.p
        if self.held is None and np.linalg.norm(d[:2]) < 0.04 and abs(d[2]) < 0.03 and self.wide < 0.02:      # 合着的爪子推得动盘子
            self.at[PLATE] = self.at[PLATE] + [*(self.p - was)[:2], 0.0]
        self.lit += self.knob >= 0.6
        if self.relapse and self.lit > self.relapse:
            self.knob = 0.0
        return self.state()

    def check(self, goal):
        kind, *who = goal[0]
        if kind == "open" and who[0] == MID_SHELF:
            return bool(self.mid <= -0.12)
        if kind == "on" and who[1] == FRONT:
            return bool(self.t and np.linalg.norm((self.at[PLATE] - self.plate0)[:2]) > PUSHED)
        return super().check(goal)

    try_check = check

    def render(self, camera, size):
        """每样东西、手各一块；同一刻画两次一样。"""
        self.drawn += 1
        im = np.zeros((size, size, 3), np.uint8)
        for i, p in enumerate([*(self.at[o] for o in OBJECTS), self.p]):
            x, y = (np.clip(p[:2] + 0.5, 0, 0.95) * size).astype(int)
            im[x:x + 12, y:y + 12] = (40 * i + 40, 255 - 40 * i, int(np.clip(p[2] * 160, 0, 255)))
        return im


class Arm(syn.Body):
    """scene.physics：按名字读关节，另有连杆尺寸，够核是不是这台臂。"""
    data = property(lambda self: types.SimpleNamespace(get_joint_qpos=self.read))

    def __init__(self, w):
        super().__init__(w)
        size = {"robot0_link3": (0, -0.316, 0), "robot0_link4": (0.0825, 0, 0), "robot0_link5": (-0.0825, w.reach4, 0)}
        names = list(size)
        self.model.joint_name2id = lambda name: {es.JOINT: 0}[name]
        self.model.body_name2id = names.index
        self.model.body_pos = np.array([size[k] for k in names], float)

    def read(self, name):
        if self.w.blind and self.w.t - self.w.t0 >= self.w.blind[0] and self.w.t - self.w.t0 < self.w.blind[1]:
            raise RuntimeError("读不出来")
        return {es.JOINT: self.w.q4}[name]


Town.reach4, Town.blind = 0.384, None                               # 换一台臂；第几步到第几步读肘会出错
_reset = Town.reset


def _with_arm(self, init=None, seed=None, fixtures=None):
    _reset(self, init, seed, fixtures)
    self.body = Arm(self)
    return self.state()


Town.reset = _with_arm


class Hands(ss.Goer):
    def predict_action(self, obs, generator=None):
        import torch
        text = TEXTS[round(float(obs["instruction"][0].flatten()[0]))]
        if text not in (MIDDLE, PUSH):
            return super().predict_action(obs, generator)
        self.calls += 1
        p, extra, out = obs["proprio"][0, 1, :3].double().numpy().copy(), self.noise * torch.randn((8, 7), generator=generator).double().numpy(), []
        plate = obs["objects"][0, -1, OBJECTS.index(PLATE), :3].double().numpy()
        for i in range(8):
            to = HANDLE if text == MIDDLE else plate
            d = to - p
            near = np.linalg.norm(d[:2]) < 0.02 or p[2] < to[2] + (0.05 if text == MIDDLE else 0.03)
            go = np.r_[d[:2], max(to[2] + 0.09, 1.0) - p[2]] if not near else d if text == MIDDLE or abs(d[2]) > 0.012 else np.array([0.02, 0.02, 0.0])
            a = np.clip(np.r_[0.6 * go / 0.0135, np.zeros(3)] + extra[i, :6] * [1, 1, 1, 0.3, 0.3, 0.3], -0.95, 0.95)
            p = p + 0.0135 * a[:3]
            out.append(np.r_[a, 1.0])
        return {"action": torch.tensor(np.array(out), dtype=torch.float32)[None]}


_kit = syn.kit_of


def kit_of(policy, regions=None):
    from dataclasses import replace
    return replace(_kit(policy), goals=GOAL_OF, regions=regions or REGIONS)


def town(t):
    """这个编号的世界：几支都一样。大半没有毛病，别的照编号轮流：5 号放的路上滑掉，16 号刚拿起来、停着等的时候滑掉。"""
    e = t["episode"] % 20
    w = Town(t["instr"], gain=(1.0, 0.94, 1.06)[e % 3], stay=(0.6, 0.55, 0.65)[e % 3], slick=e == 8, slips={5: 25, 16: 9}.get(e), stuck=e == 9, hand_moves=2e-5 if e % 4 == 1 else 0.0, slow=0.003 if e % 2 else None, cap={14: 0.035}.get(e))
    w.relapse = {3: 14, 6: 62}.get(e)
    w.jam, w.bend0 = e == 10, (0.30, 1.2, 0.20, 0.42, 1.6, 0.60, -0.25)[(e + t["instr"]) % 7]
    return w


def hands(t):
    e = t["episode"] % 20
    return Hands(never=e == 12, off=0.06 if e in (0, 7, 13) else 0.0)


# ======================================================================
# 假记录：接线、记录的写法都是真的
# ======================================================================
def play(t, world=None, policy=None, regions=None, how=ur, **kw):
    """清单里的一局 → 记录。how：接线的模块，弄错的时候换成改过的。"""
    a, b = syn.arms()
    with a, b:
        r, full, log = how.play(world or town(t), kit_of(policy or hands(t), regions), syn.book(), t, t["start"], GOALS, **kw)
        return syn.saved(log, r, full, t, **({"slack_failed": 0} if t.get("arm") == plan.OLD else {}))


@cache
def num():
    return et.rules()


@cache
def told():
    return us.numbers_of(), us.books(), us.prompt()


@cache
def listed():
    return {x["path"]: x for x in us.registered()} | {x["path"]: x for v in us.speeds().values() for x in v}


def line_of(t):
    """清单里的一项；不在里面的照样子补。"""
    return listed().get(t["path"]) or {**t, "old": None}


def audit(rec, line, regions=None, plot=None):
    """一局照正式的核法核，喂的五样也核 → ({抓住的是哪几条}, 问题, 核了多少, Saga)。"""
    nums, B, system = told()
    got = us.one(rec, line, regions or REGIONS, num(), nums, B, syn.fresh(), system, plot, new_words=True)
    bad, n = got["bad"], got["n"]
    if got["b"] is not None:
        d, many = us.RULES.feeds(rec, got["b"], syn.VEC, None, Config(), us.RULES.places())
        bad, n = bad + d, n + Counter({"采样": many})
    return {r for r, _ in bad}, bad, n, got["x"]


# ======================================================================
# 随便说：人在一步的前、中、后、每件事送到以前都能插话，上层乱答
# ======================================================================
WHERE = ("act", "late", "event", "tick")                            # 算动作以前；动作已经算好以后；一件事送到以前；这一步结清的时候
TALK = ("等等，放盘子里吧", "你弄得挺稳的", "好了接着来", "算了，别弄了", "再把火关上", "刚才那瓶酒倒了没有？", "帮我拿一下碗", "把酒收到柜顶，再把碗搁灶上")


class Free(ur.Director):
    """plan：{(第几步, 哪一刻, 这一步的第几件事): [话]}，第 0 步 tick 的在开局以前说。limit：走到第几步收工。"""
    over = still = None

    def __init__(self, words, desk, frames, plan_, limit):
        super().__init__(words, ur.uf.SAID, desk, frames)
        self.plan, self.limit, self.nth, self.at, self.too_late = plan_, limit, 0, 0, []
        for x in self.plan.get((0, "tick", 0), ()):
            self.hear(x)

    def say_at(self, s, where, j=0):
        for x in self.plan.get((s, where, j), ()):
            i = self.hear(x)
            if where == "late":
                self.too_late.append(i)

    def start(self, task):
        act = self.mid.act

        def acted():
            s = self.mid.step + 1
            self.say_at(s, "act")
            out = act()
            self.say_at(s, "late")
            return out
        self.mid.act = acted
        return super().start(task)

    def on_event(self, ev):
        s = self.mid.step
        self.nth = self.nth + 1 if self.at == s else 0
        self.at = s
        self.say_at(s, "event", self.nth)
        return super().on_event(ev)

    def on_tick(self, step):
        self.say_at(step, "tick")
        if step >= self.limit:
            return ur.Command("finish", reason="够了")
        return super().on_tick(step)


class Plan:
    """给 Saga 的同一张时刻表。"""
    pressed = f = over = still = None

    def __init__(self, plan_, limit):
        self.plan, self.limit = plan_, limit

    def open(self, x):
        x.opened = False
        for w in self.plan.get((0, "tick", 0), ()):
            x.person(w)
        x.open_up()

    def words(self, x, s, where, j):
        for w in self.plan.get((s, where, j), ()):
            x.person(w)

    def event(self, x, e, s):
        pass

    def tick(self, x, s):
        if s >= self.limit:
            return "够了"
        x.turn(s)
        return None

    def taken(self, x, a, s):
        pass


def babble(rng, wild=True):
    """假上层乱答：合法的多半，也有不合法的、不是格式的、连不上的；迟到 0～180 步。"""
    def brain(q):
        u, any_ = rng.random(), lambda xs: str(xs[rng.integers(len(xs))])
        if wild and u < 0.03:
            return None, "connection"
        if wild and u < 0.07:
            return "not json"
        if wild and u < 0.12:
            return ur.Parrot.answer("把天花板擦干净", "working")
        if wild and u < 0.15:
            return ur.Parrot.answer("", "waiting")                  # 等人却没写问什么
        if u < 0.24:
            state = any_(("waiting", "done", "cannot"))
            return ur.Parrot.answer("", state, any_(("place", "other")) if state == "waiting" else "nothing", "？")
        return ur.Parrot.answer(any_(q.can), "working")
    L = lambda q: int(rng.choice([0, 1, 5, 20, 45, 60, 180], p=[.1, .1, .1, .2, .3, .15, .05]))
    return ur.uf.Fake(brain, L)


def chat(plan_, desk, limit=900, world=None, policy=None, seed=5, scene=1, look=True, how=ur, director=Free, first=True):
    """随便说一局 → (记录, 这个人)。"""
    box = {}
    if first and (0, "tick", 0) not in plan_:
        plan_ = {**plan_, (0, "tick", 0): ["把酒收到柜顶，再把碗搁灶上"]}

    def speak(t, rig, eye, sc, outlet, asks):
        up = box["up"] = director(rig.words, desk, ur.uf.Frames(sc, 48), plan_, limit)
        up.look = lambda: how.uf.look_of(rig)
        box["rig"] = rig
        return up
    t = {"path": "随便说", "kind": "free", "arm": plan.FAKE, "look": look, "instr": scene, "seed": seed, "start": 0, "L": None}
    a, b = syn.arms()
    with a, b:
        r, full, log = how.play_new(world or Town(scene, plain=True), kit_of(policy or Hands()), syn.book(), t, 0, GOALS, speak=speak, most=1590)
        return syn.saved(log, r, full, t), box["up"], plan_


def random_plan(rng, limit, talk=TALK):
    control, out, t = ("停", "先别动。", "继续", "取消", "WAIT!"), {(0, "tick", 0): [str(rng.choice(talk))]}, 0
    while t < limit:
        t += int(rng.choice([0, 1, 2, 3, 7, 20, 45, 90, 160], p=[.08, .12, .1, .08, .1, .15, .15, .12, .1]))
        where = str(rng.choice(WHERE))
        out.setdefault((max(t, 1), where, int(rng.integers(2)) if where == "event" else 0), []).append(str(rng.choice(talk)) if rng.random() < .5 else str(rng.choice(control, p=[.27, .07, .44, .15, .07])))
    return out


def free_line(look=True):
    return {"look": look, "talk": None, "L": None, "words": [None, None], "say": []}


def chatter(i, limit=900):
    """随便说一局，照正式的核法核 → (问题, 走到了哪些)。"""
    syn.quiet()
    rng = np.random.default_rng([91, i])
    plan_ = random_plan(rng, limit)
    look = i % 4 != 3
    world = Town(1, plain=True)
    world.bend0, world.jam = (0.30, 1.2, 0.20, -0.25)[i % 4], False
    if i % 5 == 2:
        world.slide_bowl = (150, 158 + 10 * (i % 3))
    rec, up, plan_ = chat(plan_, babble(rng), limit, world, Hands(never=i % 11 == 3), seed=i, look=look)
    got, bad, n, x = audit(rec, free_line(look), plot=Plan(plan_, limit))
    m = rec["meta"]
    late = us.held(rec, x.whos, up.too_late) if x is not None else []
    bad = bad + late                                                # 动作已经算好以后才说的，拦不住这一步
    n.update({f"听到 {e['kind']}": 1 for e in m["events"]})
    n.update({f"回的 {t['kind']}": 1 for t in m["told"]})
    n.update({f"情形 {a['fate']} {a['why'] if a['fate'] == 'dropped' else ''}".strip(): 1 for a in m["asks"]})
    return [f"第 {i} 局：{r} {w}" for r, w in bad], n


# ======================================================================
# 假批次用的上层：多半听得懂，有时候看错、答错、连不上
# ======================================================================
class Wise:
    """只从问话的文字和历史推，不记自己答过什么：答复被丢掉、再问一次也不乱。slip：几成的时候犯错。"""

    def __init__(self, t, slip=0.05, dead=0.0):
        self.t, self.slip, self.dead = t, slip, dead

    def __call__(self, q):
        rng, t = np.random.default_rng([93, self.t["seed"], q.no]), self.t
        lines = [x for text, _ in q.history for x in text.split("\n")] + q.text.split("\n")
        said = [x.removeprefix("The person said: ") for x in lines if x.startswith("The person said: ")]
        told = [x.removeprefix("The lower layer reported: ") for x in lines if x.startswith("The lower layer reported: ")]
        news = [x for w, x in q.news if w == "下"]
        say, can, a = list(t["say"]), list(q.can), ur.Parrot.answer
        cut = t["cut"] and any(x in said for x in t["cut"] if x) and t["talk"]
        fresh = t["cut"] and any(w == "人" and x in t["cut"] for w, x in q.news)
        if self.dead and rng.random() < self.dead:
            return None, "connection"
        if rng.random() < self.slip:
            return a("", "done", to="都好了") if rng.random() < 0.5 else a(can[0], "working")
        pick = lambda *want: next((a(x, "working") for x in want if x in can), a("", "cannot", to="做不了"))
        place = "盘子" if cut in (1, 2) or t["goal"] == "G8" else next((x.split("放到")[1] for x in say if x.startswith("拿起碗，")), "炉子")
        if fresh and cut == 7:
            return a("", "cannot", to="我不会关火")
        if fresh and cut == 5:
            return pick("取消")
        if fresh:
            return pick(*([f"换成放到{place}"] if cut in (1, 2) else []), "继续", "取消")
        if cut == 6:
            say = say[:1]
        if news and news[-1].startswith("放到哪儿"):                # 后面还有别的事的，早就自己接着放了
            if t["goal"] == "G8" and t["words"][1] not in said:
                return a("", "waiting", "place", "放到哪儿？")
            return pick(f"放到{place}")
        if t["goal"] == "G8" and t["words"][1] in said and f"放到{place}" in can:
            return pick(f"放到{place}")
        if any(x.startswith(("没拿", "手没有")) for x in news):
            return a("", "cannot", to="没做成")
        done = sum(x.startswith("做完了") or x.startswith("手退开了") for x in told)
        if t["goal"] == "G8":
            return a("", "done", to="放好了") if done else pick("拿起碗")
        late = sum(x.startswith("超时") for x in told)
        if any(x.startswith("超时") for x in news) and late > 1 or done < len(say) and say[done] not in can and "继续" not in can:
            return a("", "cannot", to="做不成")
        return pick(say[done], "继续") if done < len(say) else a("", "done", to="碗在炉子上，火开着")


def slow(t):
    """想几步：照编号变，大半在 30～60 步。"""
    return lambda q: int(np.random.default_rng([94, t["seed"], q.no]).integers(25, 62)) if t["L"] is None else t["L"]


class Mock:
    """顶替真叫模型的那一层：不联网，几秒、几步照编号定。"""

    def __init__(self, t, slip=0.05, dead=0.0):
        self.fake, self.box, self.spent = ur.uf.Fake(Wise(t, slip, dead), slow(t)), None, 0.0

    def send(self, q, step):
        self.fake.send(q, step)
        due, r = self.fake.box
        L = due - step
        self.box = due, type(r)(r.raw, r.error, {"L": L, "seconds": (L - 0.5) / 20, "waited": 0.0, "till": [], "usage": {}, "model": "假的"})

    fetch = ur.uf._Later.fetch


def play_talk(t, slip=0.05, dead=0.0, how=ur, **kw):
    """上层指挥的一局，上层是 Wise。"""
    from unittest import mock
    with mock.patch.object(how, "desk_of", lambda t_, outlet, asks: ur.uf.Canned(asks) if asks is not None else Mock(t, slip, dead)):
        return play(t, how=how, **kw)


class OldWise(ur.uf.OldSeat):
    """老的那支的假上层。"""

    def __init__(self, t, slip=0.1):
        super().__init__(types.SimpleNamespace(model="假的"), t["path"])
        self.client, self.slip, self.rng = ur.ScriptedClient(ur.whole(t["say"])), slip, np.random.default_rng([95, t["seed"]])

    def decide(self, system, history, message, schema):
        import json
        from cerebel.upper.director import seal
        raw, _ = self.client.decide(system, history, message, schema)
        if self.asks and self.rng.random() < self.slip:
            raw = json.dumps({"decision": "finish", "instruction": "", "reason": "看着都好了"})
        s = float(self.rng.uniform(1.2, 3.0))
        self.asks.append({"no": len(self.asks), "text": message["text"], "history": len(history), "images": [seal(ur.uf.encode_jpeg(v, 90)) for v in message["images"]], "raw": raw, "error": None, "seconds": s, "waited": 0.0, "till": [], "usage": {}, "model": "假的"})
        return raw, {}


def play_old(t, how=ur, **kw):
    a, b = syn.arms()
    with a, b:
        r, full, log = how.play_old(town(t), kit_of(hands(t)), t, t["start"], GOALS, seat=OldWise(t))
        return syn.saved(log, r, full, t)


def play_line(t, **kw):
    """清单里的随便一局，上层用假的。"""
    if t["kind"] in ("jia", "yi") or t["arm"] in (plan.OFF, plan.SCRIPT, plan.FAKE):
        return play(t, **kw)
    return play_old(t) if t["arm"] == plan.OLD else play_talk(t, **kw)


def old_of(t):
    """甲、乙的旧记录：同一个世界、同一个策略，T、R 自己的接线。"""
    from unittest import mock
    mine = lambda policy, regions=None: kit_of(policy)
    with mock.patch.object(syn, "kit_of", mine), mock.patch.object(ss, "kit_of", mine):
        return es.play(t, town(t), hands(t)) if t["kind"] == "jia" else syn.play(t, None, town(t), hands(t))


# ======================================================================
# 说了重来、退出：一轮接一轮，像真人用的那样
# ======================================================================
LEAVE = ("重来", "退出")


class Rounds(Free):
    """plan：{(第几轮, 第几步, 哪一刻, 第几件): [话]}。同一个人一直用到退出。"""

    def say_at(self, s, where, j=0):
        for x in self.plan.get((self._round, s, where, j), ()):
            i = self.hear(x)
            self.too_late += [i] * (where == "late")


def rounds(plan_, desk, limit, world, seed=5, most=6, on_round=None):
    """→ (这个人, [每一轮的记录])。第 0 轮 = 第一轮开始以前。"""
    box, recs = {}, []

    def speak(t, rig, eye, sc, outlet, asks):
        if "up" not in box:
            box["up"] = Rounds(rig.words, desk, ur.uf.Frames(sc, 48), plan_, limit)
            for x in plan_.get((0, 0, "tick", 0), ()):
                box["up"].hear(x)
        up = box["up"]
        up.look, up.frames = lambda: ur.uf.look_of(rig), ur.uf.Frames(sc, 48)
        up.told_from = len(up.told)
        return up
    a, b = syn.arms()
    with a, b:
        while len(recs) < most:
            t = {"path": "随便说", "kind": "free", "arm": plan.FAKE, "look": True, "instr": 1, "seed": seed + 1000 * len(recs), "start": 0, "L": None}
            r, full, log = ur.play_new(world, kit_of(Hands()), syn.book(), t, 0, GOALS, speak=speak, most=1590)
            recs.append(syn.saved(log, r, full, t) if r["steps"] else {"meta": {**t, **r}, "follow_who": np.zeros(0, np.int8)})      # 一步没走就重来、退出的，没有逐步的列
            if on_round:
                on_round(box["up"], len(recs))
            if r["finish"] != "重来":
                break
    return box["up"], recs


def left_over(H):
    """排着留给下一轮的话，照次序算 → (还算数的, 取消掉的, 是不是停着等人说继续)。"""
    alive, dead, still = [], [], False
    for h in H:
        x = h["text"].strip(us.MARKS)
        if x in LEAVE:                                              # 又说了一次重来、退出：后面的归再下一轮，或者不接
            return [], [], False
        kind = us.meant(x)
        if kind == "cancel":
            alive, dead, still = [], dead + alive, False
        elif kind == "stop":
            still = True
        else:
            alive, still = alive + [h["text"]] * (kind == "talk"), False
    return alive, dead, still


def left_well(up, recs):
    """重来、退出的规矩，从人的原话和每一步真做了什么看，不看记下的“排着什么” → [(哪一条, 说明)]。"""
    bad = []
    for k, rec in enumerate(recs, 1):
        m = rec["meta"]
        H = [h for h in up.heard if h["round"] == k and h["step"] is not None]
        go = next((h for h in H if h["who"] == "人" and h["text"].strip(us.MARKS) in LEAVE), None)
        if go is None:
            told_so = [h for h in up.heard if h["who"] == "人" and h["text"].strip(us.MARKS) in LEAVE and (h["round"] < k)]      # 上一轮说了重来以后又说的，留给这一轮；两轮之间说的也是
            if m["finish"] in LEAVE and not told_so:
                bad.append(("重来、退出", "没有说就走了"))
            continue
        want = go["text"].strip(us.MARKS)
        if m["finish"] != want or m["steps"] > go["step"] + 5:
            bad.append(("重来、退出", "说了重来、退出，还没走"))
        after = [h for h in H if h["i"] > go["i"]]
        if any(h["who"] == "上层" for h in after):
            bad.append(("重来、退出", "说了要走，上层又开口"))
        before = {t["step"] - d for t in up.told if t["round"] == k and t["word"] is not None and t["word"] < go["i"] for d in (0, 1)}      # 走以前就排着的，照先后先做
        if any(c["step"] > go["step"] and c["kind"] in ("instruct", "switch", "unpause") and c["step"] not in before for c in m["commands"]):
            bad.append(("重来、退出", "说了要走，又下了指令"))
        words = [h for h in after if h["who"] == "人" and us.STOPS.count(h["text"].strip(us.MARKS).lower()) == 0 and h["text"].strip(us.MARKS) not in ("取消", *LEAVE)]
        closed = {t["word"] for t in up.told if t["kind"] == "closed"}
        if want == "退出" and any(h["i"] not in closed for h in words):
            bad.append(("重来、退出", "退出以后说的，没有当场回一声"))
        if want == "重来" and k < len(recs):                        # 留给下一轮，连两轮之间说的：后面没跟停、取消的，下一轮的问话里一定要有；跟了取消的，一定没有；跟了停的，要等人说了继续或者新话才有
            alive, dead, still = left_over([h for h in up.heard if h["i"] > go["i"] and h["round"] == k and h["who"] == "人"])
            A = [a for a in up.asks if a["round"] == k + 1]
            N = [h for h in up.heard if h["round"] == k + 1 and h["step"] is not None and h["who"] == "人" and h["text"].strip(us.MARKS) not in LEAVE]
            lines = {x for a in A for x in a["text"].split("\n")}
            again = next((h for h in N if us.meant(h["text"]) in ("go", "talk")), None)
            if alive and not still and A and f"The person said: {alive[-1]}" not in lines:
                bad.append(("重来、退出", "重来以后说的，下一轮没有"))
            if any(f"The person said: {x}" in lines for x in dead if x not in alive and x not in [h["text"] for h in N]):
                bad.append(("重来、退出", "重来以后说的，取消了，下一轮又有"))
            if still and any(again is None or a["step"] < again["step"] for a in A):
                bad.append(("重来、退出", "重来以后说的，喊了停，没等人说继续就问"))
    for k, rec in enumerate(recs, 1):                               # 喊得住，一轮一轮看
        H = [h for h in up.heard if h["round"] == k and h["step"] is not None]
        if any(h["who"] == "人" and h["text"].strip(us.MARKS) in LEAVE for h in H):
            H = H[:next(i for i, h in enumerate(H) if h["who"] == "人" and h["text"].strip(us.MARKS) in LEAVE)]
        one = dict(rec, meta=dict(rec["meta"], heard=H, asks=[a for a in up.asks if a["round"] == k]))
        late = [i for i, h in enumerate(H) if h["i"] in up.too_late]
        bad += us.held(one, [(h["who"], h["step"]) for h in H], late)
    return sorted(set(bad))


def leaver(i, limit=420):
    """随便说，里头有重来、退出 → (问题, 走到了哪些)。"""
    syn.quiet()
    rng = np.random.default_rng([92, i])
    plan_ = {}
    for k in range(1, 5):
        P = random_plan(rng, limit)
        for (s, where, j), v in P.items():
            plan_[k if s else 0, s, where, j] = v
        for _ in range(int(rng.integers(1, 3))):                    # 说一次重来、退出，前后再跟几句
            s, where = int(rng.integers(5, 300)), str(rng.choice(WHERE))
            seq = [str(rng.choice(LEAVE, p=(.7, .3)))]
            for _ in range(int(rng.integers(0, 3))):
                x = str(rng.choice(["停", "取消", "继续", *TALK[:4], *LEAVE]))
                seq = [x, *seq] if rng.random() < 0.5 else [*seq, x]
            plan_.setdefault((k, s, where, 0), []).extend(seq)
    world = Town(1, plain=True)
    world.bend0, world.jam = 1.2, False
    up, recs = rounds(plan_, babble(rng), limit, world, seed=i, most=4)
    bad = left_well(up, recs)
    n = Counter({"轮": len(recs), "说了重来": sum(r["meta"]["finish"] == "重来" for r in recs), "说了退出": sum(r["meta"]["finish"] == "退出" for r in recs), "没收 round": sum(a["why"] == "round" for a in up.asks), "没收 press": sum(a["why"] == "press" for a in up.asks)})
    return [f"第 {i} 段：{r} {w}" for r, w in bad], n


# ======================================================================
# 对准了撞：先走一遍，记下每次回报、发问、答复、说出口在哪一步；在它前一步、当步、后一步的四个时刻各插一句或者一串
# ======================================================================
SAYINGS = (["停"], ["取消"], ["等等，放盘子里吧"], ["继续"], ["停", "继续", "算了，别弄了"], ["等等，放盘子里吧", "继续"], ["停", "取消", "帮我拿一下碗"])
GOING = (["重来"], ["退出"], ["重来", "帮我拿一下碗"], ["重来", "停"], ["退出", "停"], ["重来", "取消"], ["退出", "帮我拿一下碗", "停"], ["停", "重来"])


def base_of(kind):
    """四种底子：一路做完；拿稳了等人答（G8 那样）；半路停下又继续、换；取消以后手里还有碗。→ (时刻表, 假上层)。"""
    say = {"一路": ["把酒瓶放到柜顶", "拿起碗，放到炉子", "打开炉子"], "等着": ["拿起碗", None, "放到盘子"], "停过": ["拿起碗，放到炉子", "继续", "换成放到盘子", "打开炉子"], "取消过": ["拿起碗，放到炉子", "取消", "放到盘子"]}[kind]
    plan_ = {"一路": {}, "等着": {(130, "tick", 0): ["放盘子里吧"]}, "停过": {(20, "tick", 0): ["等一下看看"], (95, "tick", 0): ["换个地方"]}, "取消过": {(75, "tick", 0): ["先不放了"]}}[kind]

    def brain(q):
        """按收下过几次答：答复被丢掉的，再问时还答那一句；不能说的就停在那儿等人。"""
        k = len(q.history)
        x = say[k] if k < len(say) else ""
        return ur.Parrot.answer("", "waiting", "place", "放到哪儿？") if x is None else ur.Parrot.answer(x, "working") if x in q.can else ur.Parrot.answer("继续", "working") if "继续" in q.can and x else ur.Parrot.answer("", "done")
    return plan_, lambda: ur.uf.Fake(brain, 12)


@cache
def moments(kind, limit=420):
    """这种底子里要对准的那几步。"""
    plan_, desk = base_of(kind)
    rec, up, _ = chat(plan_, desk(), limit, calm_town())
    m = rec["meta"]
    s = {(t["step"], t["kind"]) for t in m["told"] if t["kind"] in ("done", "clear", "ask", "handback", "ok", "resumed", "switched", "cancelled", "secure", "early", "paused")}
    s |= {(a["step"], "发问") for a in m["asks"]} | {(a["at"], "答复") for a in m["asks"] if a["at"]} | {(e["step"], e["kind"]) for e in m["events"] if e["kind"] in ("ready", "unpaused", "reposition")}
    return sorted(s)


def calm_town():
    w = Town(1, plain=True)
    w.bend0, w.jam = 1.2, False
    return w


def bump(job):
    """一次撞：(哪种底子, 第几步, 哪一刻, 说什么) → (问题, 撞的是什么)。"""
    kind, s, where, words, limit = job
    syn.quiet()
    plan_, desk = base_of(kind)
    going = any(x in LEAVE for x in words)
    if going:
        P = {(1 if s_ else 0, s_, w, j): v for (s_, w, j), v in plan_.items()} | {(0, 0, "tick", 0): ["把酒收到柜顶，再把碗搁灶上"]}
        P[1, s, where, 0] = [*P.get((1, s, where, 0), []), *words]
        up, recs = rounds(P, desk(), limit, calm_town(), most=2)
        bad = left_well(up, recs)
    else:
        P = {**plan_, (s, where, 0): [*plan_.get((s, where, 0), []), *words]}
        rec, up, P = chat(P, desk(), limit, calm_town())
        _, bad, _, x = audit(rec, free_line(), plot=Plan(P, limit))
        bad = bad + (us.held(rec, x.whos, up.too_late) if x is not None else [])
    return [f"{kind} 第 {s} 步 {where} 说{words}：{r} {w}" for r, w in bad]


def bumps(limit=420, every=1):
    """要撞的清单。every：隔几个取一个，单元测试用。"""
    out = [(k, s + d, where, words, limit) for k in ("一路", "等着", "停过", "取消过") for s, _ in moments(k, limit) for d in (-1, 0, 1) if s + d > 0 for where in WHERE for words in (*SAYINGS, *GOING)]
    return list(dict.fromkeys((k, s, w, tuple(x), n) for k, s, w, x, n in out))[::every]


# ======================================================================
# 真线程、真出口，慢的假服务器：答到一半喊停、取消、说别的话、按 Ctrl+C、重来
# ======================================================================
def served(wait=0.0, answer=None, status=200, log=None, tokens=(1200, 80, 300), model="gpt-6.3-astra-假", body=None):
    """假的传输层：不联网。answer(请求) → 原话；status：几号，或者一串依次用；wait：几秒才回。"""
    import json as js

    import httpx
    codes = list(status) if isinstance(status, (list, tuple)) else None

    def handler(request):
        import time
        sent = js.loads(request.content)
        if log is not None:
            log.append(sent)
        time.sleep(wait() if callable(wait) else wait)
        code = codes.pop(0) if codes else 200 if codes is not None else status
        if code == "timeout":
            raise httpx.ReadTimeout("慢", request=request)
        if code == "connection":
            raise httpx.ConnectError("断", request=request)
        if code != 200:
            return httpx.Response(code, json=body or {"error": {"message": "sk-***秘密 rate limit", "type": "x", "code": "x"}}, request=request)
        raw = answer(sent) if answer else ur.Parrot.answer("", "done")
        return httpx.Response(200, request=request, json={"id": "r", "object": "response", "created_at": 0, "model": model, "status": "completed", "error": None, "incomplete_details": None, "instructions": None, "metadata": {}, "parallel_tool_calls": True, "temperature": 1.0, "top_p": 1.0, "tool_choice": "auto", "tools": [], "reasoning": {"effort": "medium", "summary": None},
                                                         "output": [{"id": "m", "type": "message", "role": "assistant", "status": "completed", "content": [{"type": "output_text", "text": raw, "annotations": []}]}], "usage": {"input_tokens": tokens[0], "output_tokens": tokens[1], "total_tokens": sum(tokens[:2]), "input_tokens_details": {"cached_tokens": tokens[2]}, "output_tokens_details": {"reasoning_tokens": 11}}})
    return httpx.Client(transport=httpx.MockTransport(handler))


def outlet(folder, kind="new", sleep=lambda s: None, clock=None, **kw):
    import time
    return ur.uf.Outlet(ur.uf.Till(folder), kind, http=served(**kw), sleep=sleep, clock=clock or time.monotonic)


class Crowd:
    """真线程里的人：主循环走到第几步就说哪句，另一条线程说；说在问题正在外面的时候。"""

    def __init__(self, up, lines):
        import threading
        self.up, self.lines, self.over = up, list(lines), threading.Event()
        self.t = threading.Thread(target=self.go, daemon=True)

    def go(self):
        import time
        for ask, text in self.lines:                                # 第几次问出去以后说
            while len(self.up.asks) < ask and not self.over.is_set():
                time.sleep(0.001)
            time.sleep(0.02)                                        # 还没答回来
            self.up.leave() if text == "Ctrl+C" else self.up.hear(text)


def threaded(lines, limit=500, most=2):
    """→ 问题。上层每次想 0.08 秒；主循环每步睡 2 毫秒。"""
    import tempfile
    import time
    syn.quiet()
    with tempfile.TemporaryDirectory() as d:
        say = lambda sent: ur.Parrot.answer(next((x for x in ("继续", "拿起碗，放到炉子", "放到炉子") if x in sent["text"]["format"]["schema"]["properties"]["say"]["enum"]), ""), "working")
        desk = ur.uf.Phone(outlet(d, wait=0.08, answer=say), "真线程")
        world, crowd = calm_town(), []
        step = world.step

        def slow_step(cmd):
            time.sleep(0.002)
            return step(cmd)
        world.step = slow_step
        start = Rounds.start

        def begin(self, task):
            if not crowd:
                crowd.append(Crowd(self, lines))
                crowd[0].t.start()
            elif self._round:
                desk.drop()
            return start(self, task)
        from unittest import mock
        with mock.patch.object(Rounds, "start", begin):
            up, recs = rounds({(0, 0, "tick", 0): ["把碗搁灶上"]}, desk, limit, world, most=most)
        crowd[0].over.set()
        crowd[0].t.join(5)
    up.too_late = [h["i"] for h in up.heard]                        # 真线程：说的时候这一步可能已经算好了，都容一步
    bad = left_well(up, recs)
    said = {x for _, x in lines}
    if "Ctrl+C" in said and recs[-1]["meta"]["finish"] != "退出":
        bad.append(("真线程", "按了 Ctrl+C 没有走"))
    dropped = any(a["fate"] == "dropped" for a in up.asks)
    if said == {"继续"}:                                            # 正在问的时候催一句继续：只记下，不作废
        if dropped:
            bad.append(("真线程", "只说了继续，答复却作废了"))
    elif not dropped and not said & {"Ctrl+C", "退出"}:
        bad.append(("真线程", "插了话，可是没有一次答复作废"))
    if any(a["fate"] is None for a in up.asks[:-1]):
        bad.append(("真线程", "同时有两个问题在外面"))
    return [f"真线程 {lines}：{r} {w}" for r, w in bad]


THREADED = ([(1, "停"), (1, "算了，放盘子里吧")], [(2, "停")], [(1, "取消")], [(2, "等等，放盘子里吧")], [(1, "Ctrl+C")], [(2, "Ctrl+C")], [(1, "重来"), (1, "帮我拿一下碗")], [(1, "继续")], [(1, "停"), (1, "Ctrl+C")], [(1, "退出"), (1, "停")])


# ======================================================================
# 出口：请求体、重试、出错只记类别、账
# ======================================================================
def requests_same():
    """老的那支经新出口发出去的，和 upper/clients.py 的 OpenAIClient 逐字节一样；新的那支的样子照登记的写。→ 问题。"""
    import tempfile
    from unittest import mock

    from cerebel.upper.clients import OpenAIClient
    bad, a, b = [], [], []
    rng = np.random.default_rng(5)
    history = [{"role": "user", "text": "Goal: 甲\n[1 image(s) attached]"}, {"role": "assistant", "text": "{}"}]
    message = {"text": "Goal: 甲\nTrigger: done", "images": [rng.integers(0, 255, (384, 384, 3), np.uint8) for _ in range(4)]}
    schema = {"type": "object", "properties": {"decision": {"type": "string"}}, "required": ["decision"], "additionalProperties": False}
    with tempfile.TemporaryDirectory() as d:
        seat = ur.uf.OldSeat(outlet(d, "old", log=a), "老的")
        raw, usage = seat.decide("系统", history, message, schema)
        import openai
        real = openai.OpenAI
        with mock.patch.object(openai, "OpenAI", lambda **kw: real(**kw, http_client=served(log=b), api_key="fake")):
            raw2, usage2 = OpenAIClient().decide("系统", history, message, schema)
        bad += ["老的那支的请求体和 OpenAIClient 的不一样"] * (a != b or len(a) != 1) + ["拿回来的不一样"] * (raw != raw2 or any(usage2[k] != v for k, v in usage.items()))
        c = []
        q = ur.uf.Outlet(ur.uf.Till(d), "new", http=served(log=c), sleep=lambda s: None).ask("系统", [("user", "问"), ("assistant", "答")], "这一次", ["data:image/jpeg;base64,AA=="], schema, "x")
        want = {"model": "gpt-6.3-astra", "instructions": "系统", "input": [{"role": "user", "content": "问"}, {"role": "assistant", "content": "答"}, {"role": "user", "content": [{"type": "input_text", "text": "这一次"}, {"type": "input_image", "image_url": "data:image/jpeg;base64,AA=="}]}], "text": {"format": {"type": "json_schema", "name": "upper_decision", "schema": schema, "strict": True}}}
        bad += ["新的那支的请求体不对"] * (c != [want]) + ["没有记下模型名、命中缓存的数"] * ((q.model, q.usage["cached"]) != ("gpt-6.3-astra-假", 300))
    return bad


def outlet_cases():
    """每种出错：发几次、算什么、账上怎么记、停不停、多久。→ 问题。"""
    import tempfile
    bad = []

    def one(name, want, calls=6000, usd=85_000_000, times=1, seconds=None, **kw):
        """want：(最后一次哪种错, 一共发了几次, 停住的原因, 名额)。"""
        t = [0.0]
        clock = lambda: t.__setitem__(0, t[0] + (seconds or 0.0)) or t[0]
        with tempfile.TemporaryDirectory() as d:
            till = ur.uf.Till(d, calls, usd)
            o = ur.uf.Outlet(till, "new", http=served(**kw), sleep=lambda s: None, **({"clock": clock} if seconds else {}))
            for _ in range(times):
                a = o.ask("s", [], "t", [], {"type": "object"}, name)
            told, text = till.told(), (till.folder / "till.jsonl").read_text()
            got = a.error, told["calls"], told["stops"], told["slots"]
            if got != want:
                bad.append(f"{name}：{got}，应为 {want}")
            if "秘密" in text or "sk-" in text or "rate limit" in text:
                bad.append(f"{name}：账上记了原话")
        return told
    one("一次就成", (None, 1, [], 14))
    one("断了三次又好了", (None, 4, [], 14), status=["connection"] * 3 + [200])
    one("断了四次", ("connection", 4, [], 14), status=["connection"] * 4)
    one("限流一次又好了", (None, 2, [], 12), status=[429, 200])
    one("限流四次", ("rate", 4, [], 12), status=[429] * 4)      # 一次问话里只减一回
    one("对方出错", (None, 3, [], 14), status=[500, 503, 200])
    one("超时不重试", ("timeout", 1, [], 14), status=["timeout", 200])
    one("鉴权失败", ("auth", 1, ["auth"], 14), status=401)
    one("额度用完", ("quota", 1, ["quota"], 14), status=429, body={"error": {"message": "You exceeded your current quota sk-", "type": "insufficient_quota", "code": "insufficient_quota"}})
    one("别的四百几", ("http_400", 1, [], 14), status=400)
    one("额度用完以后不再发", ("stopped", 1, ["quota"], 14), times=3, status=429, body={"error": {"message": "x", "type": "insufficient_quota", "code": None}})
    one("到了次数", ("stopped", 2, ["calls"], 14), calls=2, times=3)
    one("超过六十秒才回来", ("timeout", 1, [], 14), seconds=61.0)
    t = one("到了钱", ("stopped", 3, ["usd"], 14), usd=50_000, times=5)      # 每次 1200×8 + 80×40 = 12,800；第四次加上去 51,200
    bad += [f"到了钱：估的是 {t['usd']}"] * (t["usd"] != 38_400)
    return bad


def _spender(job):
    folder, i, n = job
    import os
    import signal
    o = outlet(folder)
    for k in range(n):
        o.ask("s", [], "t", [], {"type": "object"}, f"{i} {k}")
        if i == 0 and k == n // 2:
            o.till.book("占了号就断电", "new")
            with open(o.till.path, "ab") as f:
                f.write(b'{"what": "book", "no": 99')
            os.kill(os.getpid(), signal.SIGKILL)


def ledger():
    """几个进程共用一本账，中途杀掉一个、留半行，再接着：不重号、不漏记、不清零，另写的那份数出来一样 → 问题。"""
    import tempfile
    from multiprocessing import get_context
    bad = []
    with tempfile.TemporaryDirectory() as d:
        ctx = get_context("fork")
        P = [ctx.Process(target=_spender, args=((d, i, 12),)) for i in range(4)]
        [p.start() for p in P]
        [p.join(120) for p in P]
        a = ur.uf.Till(d)
        first = a.told()
        o = outlet(d)
        for _ in range(3):
            o.ask("s", [], "t", [], {"type": "object"}, "接着")
        last = a.told()
        try:
            again = recount().ledger(a.path)
        except ValueError as e:                                     # 重号、不连着、有一笔算错
            return [str(e)]
        want = 3 * 12 + 7 + 1
        bad += [f"杀掉以后账上 {first['calls']} 次，应为 {want}"] * (first["calls"] != want or first["open"] != 1 or first["torn"] != 1) + ["接着跑以后清零了，或者漏了"] * (last["calls"] != want + 3 or last["paid"] != first["paid"] + 3)
        bad += [f"另写的数出来 {k} 不同" for k in again if again[k] != last[k]] + ["估价没有把没下文的算进去"] * (last["usd"] != 12_800 * (want + 3))
    return bad


@cache
def recount():
    """另写的那份脚本，照文件读进来。"""
    import importlib.util
    from pathlib import Path
    spec = importlib.util.spec_from_file_location("gen2_upper_recount", Path(__file__).resolve().parents[3] / "scripts/gen2_upper_recount.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


# ======================================================================
# 装配：看一眼的四样，读到一半出错，别的错照旧往外抛
# ======================================================================
def fitted():
    """→ 问题。"""
    from cerebel.envs.libero.slack import ArmSlack
    uf, bad = ur.uf, []

    def fit(wrap, world=None, look=True):
        w = world or calm_town()
        a, b = syn.arms()
        with a, b:
            sc = wrap(w)
            state = sc.reset(0, seed=3)
            rig, fit_ = uf.assemble(kit_of(Hands()), sc, syn.book(), lambda s: sc.check(GOAL_OF[s]), state, look=look)
        return fit_["got"], fit_["why"], rig
    other, blind = calm_town(), calm_town()
    other.reach4, blind.blind = 0.42, (0, 1)
    cases = (("好的", lambda w: uf.SoftSlack(w), None, ("look", None)), ("没包", lambda w: w, None, ("now", "not_wrapped")), ("换了一台臂", uf.SoftSlack, other, ("now", "wrong_arm")), ("开局读不出来", uf.SoftSlack, blind, ("now", "read_error")), ("标着读不到", lambda w: uf.SoftSlack(w, readable=False), None, ("now", "unreadable")), ("老的那层，核不了是不是这台臂", ArmSlack, None, ("now", "wrong_arm")))
    for name, wrap, world, want in cases:
        got = fit(wrap, world)[:2]
        bad += [f"{name}：{got}，应为 {want}"] * (got != want)
    bad += ["不要看一眼，却看了"] * (fit(uf.SoftSlack, look=False)[:2] != ("now", None))
    # 报的数和 T 的那层一样；只多兜住读的那一下
    w = calm_town()
    w.reset(0, seed=3)
    bad += ["报的数和 T 的不一样"] * (uf.SoftSlack(w).state()["arm_slack"] != ArmSlack(w).state()["arm_slack"])

    class Broken(Town):
        def step(self, cmd):
            raise ValueError("走一步就坏")
    b_ = Broken(1, plain=True)
    s = uf.SoftSlack(b_)
    s.reset(0, seed=3)
    try:
        s.step(np.zeros(7))
        bad.append("走一步出的错被吞了")
    except ValueError:
        pass
    # 走到一半读不出来：这一次照原样接着抬，这一轮不断；别的照走
    t = {**plan.main("G1", plan.SCRIPT, 1), "path": "半路读不到"}
    for blind_ in ((60, 140), (88, 89), (0, 2000)):
        w = calm_town()
        w.bend0, w.blind = 0.3, blind_
        rec = play(t, w, Hands())
        m = rec["meta"]
        eye = [v["glance"] for v in m["moves"] if v["glance"]]
        ended = m["over"]["why"] == "script"
        if blind_[0]:
            bad += [f"{blind_} 读不到，这一轮断了"] * (not ended) + [f"{blind_} 读不到，却选了走"] * any(g["go"] and blind_[0] <= g["step"] < blind_[1] for g in eye)
            bad += [f"{blind_} 出错几次没记对"] * (m["slack_failed"] != int(np.isnan(rec["state_arm_slack"]).sum()))
        else:
            bad += ["一开始就读不出来的，没有退回现在的走法"] * (m["fit"] != {"want": "look", "got": "now", "why": "read_error"} or not ended or any(eye))
    return bad


# ======================================================================
# 能说哪几句：每一格都和照设计那张表另写的比
# ======================================================================
def grid():
    """→ (问题, 几格)。"""
    from itertools import product

    from cerebel.upper import director as dr
    says, put, bad, n = list(ur.uf.SAID), ["放到炉子", "放到柜顶", "放到盘子"], [], 0
    for mode, phase, hand, picked, firm, now, at_stop, locked, checking in product(("run", "paused", "still"), ("act", "reposition", "wait", "rest", "lift", "none"), ("empty", "maybe", "caught", "loose", "unknown"), *[(False, True)] * 6):
        x = dr.Look(mode, 25 if mode == "paused" else 0, phase, hand, picked, firm, now, at_stop, locked, checking, False)
        y = object.__new__(us.Saga)
        y.says, y.lock, y.hand_, y.held, y.sure, y.probing = says, locked or None, hand, picked, at_stop, checking
        y.paused, y.cancelled = mode == "paused", mode == "still"
        y.phase, y.steady, y.firm, y.secure = lambda p=phase: p, lambda v=firm: v, lambda v=firm: v, lambda s, v=now: v
        a, b = dr.can_say(x, ur.uf.SAID, put), y.allowed(0)
        n += 1
        bad += [f"{mode} {phase} {hand} 拿稳过 {picked} 窗 {firm} 这步 {now} 停时 {at_stop} 锁 {locked} 查 {checking}：{a} ≠ {b}"] * (a != b)
    free, swap = says, ["换成" + x for x in says if "，" not in x]
    look = lambda mode, phase, hand, **k: dr.can_say(dr.Look(mode, 25, phase, hand, *(k.get(f, False) for f in ("picked", "firm", "now", "at_stop", "locked", "checking", "pending"))), ur.uf.SAID, put)
    table = (                                                       # 设计 3.3 那张表，一行一例，手写
        (look("run", "none", "empty"), free), (look("run", "none", "unknown"), free), (look("still", "none", "empty"), free), (look("run", "wait", "caught", picked=True, firm=True), [*put, "取消"]), (look("run", "wait", "caught"), ["取消"]), (look("paused", "wait", "caught"), ["继续", "取消"]), (look("run", "wait", "caught", picked=True), ["取消"]),
        (look("still", "none", "caught", picked=True, firm=True), put), (look("run", "none", "caught", picked=True, now=True), [*put, "取消"]), (look("paused", "act", "empty"), ["继续", "取消", *swap]), (look("paused", "none", "unknown"), [*swap, "取消"]), (look("paused", "none", "maybe"), ["取消"]), (look("paused", "act", "caught", picked=True, firm=True, at_stop=True), ["继续", "取消", *("换成" + x for x in put)]),
        (look("paused", "act", "maybe"), ["继续", "取消"]), (look("paused", "rest", "loose"), ["继续", "取消"]), (look("run", "rest", "loose"), []), (look("run", "lift", "loose"), []), (look("run", "none", "maybe"), ["取消"]), (look("run", "none", "loose"), ["取消"]), (look("paused", "act", "empty", locked=True), []), (look("still", "none", "caught", picked=True, firm=True, checking=True), []))
    return bad + [f"设计那张表的第 {i} 例：{a} ≠ {b}" for i, (a, b) in enumerate(table) if a != b], n


# ======================================================================
# 故意弄错：把源码改一处再跑，要由该抓的那一条抓住；跑到报错的不算
# ======================================================================
def broken(module, *pairs):
    """把一个模块的源码改几处，改过的函数换到原来的类、原来的模块上 → 一个 with 用的东西。"""
    import importlib.util
    from pathlib import Path
    from unittest import mock
    text = Path(module.__file__).read_text()
    for a, b in pairs:
        if text.count(a) != 1:
            raise ValueError(f"要改的地方有 {text.count(a)} 处：{a}")
        text = text.replace(a, b)
    spec = importlib.util.spec_from_loader(module.__name__ + "_弄错的", None)
    new = importlib.util.module_from_spec(spec)
    new.__file__ = module.__file__
    exec(compile(text, module.__file__, "exec"), new.__dict__)
    out = []

    def move(owner, name, f, home):
        for cell, var in zip(f.__closure__ or (), f.__code__.co_freevars):
            if var == "__class__":
                cell.cell_contents = home                           # super() 要认得原来的类
        out.append(mock.patch.object(owner, name, f))
    for k, v in list(vars(new).items()):
        was = vars(module).get(k)
        if isinstance(v, type) and v.__module__ == new.__name__ and isinstance(was, type):
            for name, f in vars(v).items():
                if isinstance(f, types.FunctionType):
                    move(was, name, f, was)
                elif isinstance(f, property):
                    out.append(mock.patch.object(was, name, f))
            setattr(new, k, was)                                    # 里头用到这个类的，用原来那个
        elif isinstance(v, types.FunctionType) and v.__module__ == new.__name__ and isinstance(was, types.FunctionType):
            out.append(mock.patch.object(module, k, v))
            setattr(new, k, lambda *a, _k=k, **kw: getattr(module, _k)(*a, **kw))      # 互相叫的时候，用此刻装在原来模块上的那个

    @contextlib.contextmanager
    def on():
        with contextlib.ExitStack() as s:
            for p in out:
                s.enter_context(p)
            yield
    return on()


def talked_at(plan_, brain, limit=420, world=None, policy=None, L=12, look=True):
    """一张时刻表、一个假上层，走一局、照正式的核法核 → {抓住的是哪几条}。"""
    rec, up, P = chat(plan_, ur.uf.Fake(brain, L), limit, world or calm_town(), policy, look=look)
    return audit(rec, free_line(look), plot=Plan(P, limit))[0] | loud(rec, up.too_late)


def loud(rec, late=()):
    """喊得住：直接从记下的谁在第几步说的看，另推的状态机推不下去也照查。"""
    return {r for r, _ in us.held(rec, [(h["who"], h["step"]) for h in rec["meta"]["heard"]], late)}


def by_list(*say):
    """依次说这几句，不能说的时候等人。"""
    def brain(q):
        k = len(q.history)
        return ur.Parrot.answer(say[k], "working") if k < len(say) and say[k] in q.can else ur.Parrot.answer("", "waiting", "other", "？") if k >= len(say) else ur.Parrot.answer(say[k], "working")
    return brain


def usual(kind="一路"):
    def f():
        plan_, desk = base_of(kind)
        rec, up, P = chat(plan_, desk(), 420, calm_town())
        return audit(rec, free_line(), plot=Plan(P, 420))[0] | loud(rec, up.too_late)
    return f


def one_answer():
    """只问一次，答了就等人。"""
    return talked_at({}, by_list(), 60)


def left_waiting():
    """说了去处，还没拿稳，人改口；上层只回一句等人。"""
    return talked_at({(30, "tick", 0): ["放哪儿我再想想"]}, by_list("拿起碗，放到炉子"), 90)


def refused_late():
    """人说继续、没有活可接，回音到以前，上层先记着的去处自动接上了。"""
    asked = next(s for s, k in moments("一路") if k == "ask")
    plan_, desk = base_of("一路")
    rec, up, P = chat({**plan_, (asked - 1, "tick", 0): ["继续"]}, desk(), 420, calm_town())
    return audit(rec, free_line(), plot=Plan(P, 420))[0] | loud(rec, up.too_late)


class Blink(Free):
    """人开口的那一刻正好看漏了：以为手上没有活（真线程里，主循环可能正改到一半）。"""
    blind = False

    def start(self, task):
        real, idle = self.look, ur.uf.Look(ur.RUN, 0, "none", "empty", *(False,) * 7)
        self.look = lambda: idle if self.blind else real()
        return super().start(task)

    def hear(self, text):
        self.blind = True
        try:
            return super().hear(text)
        finally:
            self.blind = False


def missed_once():
    """开口那一下没按上，下一步结清时要补上：最多慢一步。"""
    out = set()
    for s in (30, 60, 80, 130, 250):                                # 正在拿、停着等、正在放、停满、抬手以后
        rec, up, _ = chat({(s, "tick", 0): ["换个地方"]}, ur.uf.Fake(by_list("拿起碗，放到炉子", "继续", "打开炉子"), 12), 420, calm_town(), director=Blink)
        out |= loud(rec, [h["i"] for h in rec["meta"]["heard"]])
    return out


def slippery():
    """半路停下，碗正在手里滑：不满 10 步就让换，就换错了。"""
    w = calm_town()
    w.slide_bowl = (74, 82)
    return talked_at({(70, "tick", 0): ["换个地方"]}, by_list("拿起碗，放到炉子", "换成放到盘子"), world=w)


def too_late():
    """问的时候还拿得稳，答回来的时候碗滑了：号没变，可是那一句已经不能说了。"""
    w = calm_town()
    w.slide_bowl = (84, 200)
    return talked_at({(70, "tick", 0): ["换个地方"]}, by_list("拿起碗，放到炉子", "换成放到盘子"), world=w)


def mind_changed():
    return talked_at({(30, "tick", 0): ["等等，放盘子里吧"], (36, "tick", 0): ["还是放炉子"], (60, "tick", 0): ["等等，放盘子里吧"]}, by_list("拿起碗，放到炉子", "继续", "继续", "放到盘子"))


def stopped_as_done():
    """报做完的同一步喊取消、喊停。"""
    done = next(s for s, k in moments("一路") if k == "done")
    return {r for w in ("取消", "停") for r in talked_at({(done, "event", 0): [w]}, by_list("把酒瓶放到柜顶", "拿起碗，放到炉子", "打开炉子"))} if done else set()


def restarted():
    up, recs = rounds({(0, 0, "tick", 0): ["把碗搁灶上"], (1, 30, "tick", 0): ["重来", "停"], (1, 60, "tick", 0): ["退出"]}, ur.uf.Fake(by_list("拿起碗，放到炉子"), 5), 200, calm_town(), most=2)
    return {r for r, _ in left_well(up, recs)}


def timed_out():
    from cerebel.evaluation.inflow_synth import BOWL as THING
    w = calm_town()
    w.blink = THING                                                 # 放好了也攒不满 10 步：放到炉子一直超时
    return talked_at({}, lambda q: ur.Parrot.answer(next((x for x in ("放到炉子", "拿起碗，放到炉子", "取消") if x in q.can), ""), "working"), 1300, w, Hands(never=True))


def batch_run(arm=plan.NEW, goal="G1", e=2, talk=None):
    def f():
        t = plan.talk(talk, e) if talk else plan.main(goal, arm, e)
        rec = play_talk(t, slip=0.0) if arm == plan.NEW else play(t)
        return audit(rec, line_of(t))[0] | (loud(rec) if "asks" in rec["meta"] else set())
    return f


def fit_run():
    return {"看一眼怎么装"} if fitted() else set()


def _mutants():
    from cerebel.upper import director as dr
    uf = ur.uf
    return {                                                        # 弄错了什么: (哪个模块, [(原来, 改成)], 怎么跑, 该由哪一条抓住)
        "该问不问：交还不问": (dr, [('MUST = frozenset(("done", "clear", "ask", "handback"))', 'MUST = frozenset(("done", "clear", "ask"))')], timed_out, "该不该问"), "该问不问：手退开了不问": (dr, [('MUST = frozenset(("done", "clear", "ask", "handback"))', 'MUST = frozenset(("done", "ask", "handback"))')], usual(), "该不该问"),
        "问重了": (dr, [("self.want, self.owed, self.wrong, self.last = False, False, None, a", "self.want, self.owed, self.wrong, self.last = True, False, None, a")], usual("等着"), "该不该问"), "放好了还没退开就问": (dr, [(' or kind == "done" and self._placed', "")], usual(), "情形号"),
        "能说的多一句": (dr, [("        return [GO, CANCEL] + ([SWAP + s for s in put] if held_well and x.at_stop and x.firm else [])", "        return [GO, CANCEL] + [SWAP + s for s in put]")], slippery, "能说哪几句"), "能说的少一句": (dr, [("            return [GO, CANCEL, *swap]", "            return [GO, CANCEL, *swap[1:]]")], mind_changed, "能说哪几句"),
        "旧号的收了": (dr, [('        if q.number != self.number:\n            return "number"\n', "")], mind_changed, "收不收"), "号对可是已经不能说的收了": (dr, [('        if a["say"] and a["say"] not in can_say(self.look(), self.said, self.put):', "        if False:")], too_late, "收不收"),
        "丢掉的答复把消息也带走了": (dr, [('            row.update(fate="dropped", why=why)\n', '            row.update(fate="dropped", why=why)\n            del self.news[:len(q.news)]\n')], mind_changed, "给了哪些消息"),
        "L 早一步": (uf, [("self.box = step + L, Reply", "self.box = step + L - 1, Reply")], one_answer, "哪一步交出去"), "L 晚一步": (uf, [("self.box = step + L, Reply", "self.box = step + L + 1, Reply")], one_answer, "哪一步交出去"), "几秒折几步折错了": (uf, [("return max(1, math.ceil(HZ * seconds))", "return max(1, math.floor(HZ * seconds))")], lambda: {"哪一步交出去"} if ur.uf.steps_of(1.01) != 21 or ur.uf.steps_of(1.0) != 20 or ur.uf.steps_of(0.0) != 1 else set(), "哪一步交出去"),
        "人开口没先停": (dr, [("            self._hold(i)\n            if self._locked:", "            if self._locked:"), ("            if self.owed and self._open:\n                self._hold()\n", "")], mind_changed, "喊得住"), "继续还在等停满的时候改口，没有再按一次停": (dr, [("or x.mode == PAUSED and x.pending\n", "\n"), ("return busy(self.look()) or self.flight is not None", "return busy(self.look())")], lambda: talked_at({(30, "tick", 0): ["停", "继续"], (35, "tick", 0): ["算了，别弄了"]}, by_list("拿起碗，放到炉子", "取消")), "喊得住"),
        "先记着的去处没作废": (dr, [("            self._void()\n            self._hold(i)", "            self._hold(i)")], left_waiting, "回的话"), "说了取消旧回报又把上层叫起来": (dr, [("            if self.quiet or self.off:\n                self.missed = True\n            else:\n                self.want = True", "            self.want = True"), ("        if not self.want or self.off or", "        if not self.want or")], stopped_as_done, "该不该问"), "说了停以后上层又开口": (dr, [("            if self.quiet or self.off:\n                self.missed = True\n            else:\n                self.want = True", "            self.want = True"), ("        if not self.want or self.off or", "        if not self.want or")], stopped_as_done, "喊得住"),
        "重来被后面的话冲掉": (dr, [("        keep = [v for v in self._line if v[1] in LEAVING]", "        keep = []")], restarted, "重来、退出"), "停不满 10 步就问": (dr, [("x.held < WINDOW", "x.held < 1")], slippery, "该不该问"), "停不满 10 步就让换": ((dr, uf), ([("x.held < WINDOW", "x.held < 1")], [("firm=len(seen) >= WINDOW and all(list(seen)[-WINDOW:])", "firm=all(list(seen)[-WINDOW:])")]), slippery, "能说哪几句"),
        "人说的继续被拒，算到上层头上": (dr, [('self.doer, self._answering = self.sent.get(info.get("asked"), False),', "self.doer, self._answering = True,")], refused_late, "情形号"), "开口那一下看漏了，下一步没有补按停": (dr, [("            if self.owed and self._open:\n                self._hold()\n", "")], missed_once, "喊得住"), "停经过了上层": (dr, [('STOPS = frozenset(("停", "停下",', 'STOPS = frozenset(("停下",')], lambda: talked_at({(30, "tick", 0): ["停"]}, by_list("拿起碗，放到炉子", "继续")), "该不该问"), "最后一帧不是此刻的": (uf, [("for s, v in [*old, (step, self._draw())]]", "for s, v in [*old, (step - 1, self._draw())]]")], usual(), "给的画面"), "旧图不够旧": (uf, [("if s <= step - EVERY][-1:]", "if s <= step][-1:]")], usual(), "给的画面"),
        "不合格式的没有带着原因再问": (dr, [("                self.wrong = wrong\n", "                self.want = False\n")], lambda: talked_at({}, lambda q: "不是 JSON" if q.no == 0 else ur.Parrot.answer("拿起碗", "working")), "该不该问"), "连不上还接着问": (dr, [('            row.update(fate="failed", why=r.error)\n            self.want = False\n', '            row.update(fate="failed", why=r.error)\n')], lambda: talked_at({}, lambda q: (None, "connection") if q.no == 0 else ur.Parrot.answer("拿起碗", "working")), "该不该问"),
        "同一句超时两次还问": (dr, [("WINDOW, ASKS, SAYS, TWICE, PAIRS = 10, 20, 10, 2, 20", "WINDOW, ASKS, SAYS, TWICE, PAIRS = 10, 20, 10, 3, 20")], timed_out, "该不该问"), "问满二十次还问": (dr, [("WINDOW, ASKS, SAYS, TWICE, PAIRS = 10, 20, 10, 2, 20", "WINDOW, ASKS, SAYS, TWICE, PAIRS = 10, 21, 10, 2, 20")], many_asks, "该不该问"), "下满十句还下": (dr, [("WINDOW, ASKS, SAYS, TWICE, PAIRS = 10, 20, 10, 2, 20", "WINDOW, ASKS, SAYS, TWICE, PAIRS = 10, 20, 11, 2, 20")], many_says, "收不收"),
        "取消会锁住没有写明": (dr, [("    return x.hand in UNSURE and not x.locked", "    return False")], loose_ask, "能说哪几句"), "历史没有截到二十对": (dr, [("deque(maxlen=PAIRS)", "deque(maxlen=PAIRS + 5)")], many_pairs, "给了哪些消息"), "提示词改了一句": (dr, [("Give only commands that the person's goal needs.", "Give any command.")], batch_run(), "给上层的提示词"),
        "收尾没有按停": (ur, [("            if x.mode == RUN or x.pending:\n                self.mid.pause()\n", "")], batch_run(plan.SCRIPT), "报的事"), "收尾少留一步": (ur, [("step >= self.still + plan.TAIL else CONTINUE", "step >= self.still + plan.TAIL - 1 else CONTINUE")], batch_run(plan.SCRIPT), "收尾"), "放好了没等手退开就说下一句": (ur, [('ev.kind == "done" and not self._placed or ev.kind == "clear"', 'ev.kind in ("done", "clear")')], batch_run(plan.SCRIPT, "G7"), "回的话"),
        "手说不准也当成空着": (ur, [("up.look().hand == EMPTY", "up.look().hand != 'caught'")], lambda: {"人什么时候说"} if any("说了" in x or "没走到" in x for x in unsure_hand()) else set(), "人什么时候说"), "插话晚了一步": (ur, [("took == x.step and", "took == x.step + 1 and")], batch_run(talk=1), "人什么时候说"), "说做完了那一步先收尾再说话": (ur, [('            self.say(up, step, "cut", self.t["cut"][0])\n            return True\n', "            return False\n")], batch_run(talk=7), "人什么时候说"), "追问答早了": (ur, [("step + plan.ANSWER", "step + plan.ANSWER - 1")], batch_run(goal="G8"), "人什么时候说"),
        "读不到肘也照样看": (uf, [("    got = elbow_flow.NOW if why else want", "    got = want")], fit_run, "看一眼怎么装"), "读肘出错把这一轮弄断": (uf, [("        except Exception as e:                                      # 读肘出什么错都不许把这一轮弄断", "        except ZeroDivisionError as e:")], lambda: {"看一眼怎么装"} if _raises(fitted) else set(), "看一眼怎么装"),
        "占号以前没有先把这一次加上去": (uf, [("self.total() + self.worst > self.usd", "self.total() > self.usd")], lambda: {"出口和账"} if outlet_cases() else set(), "出口和账"), "额度用完还重试": (uf, [("AGAIN = (CONNECTION, RATE, SERVER)", "AGAIN = (CONNECTION, RATE, SERVER, QUOTA)")], lambda: {"出口和账"} if outlet_cases() else set(), "出口和账"), "出错记了原话": (uf, [("self.till.lost(no, why, code)\n            if why in", "self.till.lost(no, str(e), code)\n            if why in")], lambda: {"出口和账"} if outlet_cases() else set(), "出口和账"), "残行以后清零了": (uf, [("                self.torn += 1\n", "                self.torn += 1\n                self.booked.clear()\n")], lambda: {"出口和账"} if ledger() else set(), "出口和账"),
        "请求体多了一样": (uf, [('return {"model": model, "instructions": system,', 'return {"temperature": 0, "model": model, "instructions": system,')], lambda: {"请求体"} if requests_same() else set(), "请求体")}


def _raises(f):
    try:
        f()
    except RuntimeError as e:
        return "读不出来" in str(e)
    return False


def loose_ask():
    """放下以后还没退开就开口：手松过，取消会锁住。"""
    done = next(s for s, k in moments("一路") if k == "ready")
    return talked_at({(done, "tick", 0): ["慢着点儿"]}, by_list("把酒瓶放到柜顶", "拿起碗，放到炉子", "继续"))


def many_asks():
    return talked_at({}, lambda q: ur.Parrot.answer("取消", "working") if q.no % 2 else ur.Parrot.answer("拿起碗，放到炉子", "working"), 700, L=1, policy=Hands(never=True)) | talked_at({}, lambda q: "不是 JSON" if q.no % 2 else ur.Parrot.answer("打开炉子", "working") if "打开炉子" in q.can else ur.Parrot.answer(q.can[0], "working"), 1200, L=0)


def many_says():
    return talked_at({}, lambda q: ur.Parrot.answer("打开炉子", "working") if "打开炉子" in q.can else ur.Parrot.answer(q.can[0], "working"), 900, L=0)


def many_pairs():
    """人一直插话，收下的过了二十对。"""
    return talked_at({(s, "tick", 0): ["你弄得挺稳的"] for s in range(20, 700, 25)}, lambda q: ur.Parrot.answer("继续" if "继续" in q.can else q.can[0], "working"), 720, L=1)


def mutant(name):
    """→ (弄错了什么, 不弄错的时候干不干净, 抓住的是哪几条, 该由哪一条)。"""
    syn.quiet()
    module, pairs, run, by = _mutants()[name]
    clean = run()
    moments("一路")                                                 # 时刻先算好，弄错以后不重算
    both = zip(module, pairs) if isinstance(module, tuple) else [(module, pairs)]
    with contextlib.ExitStack() as stack:
        for m, p in both:
            stack.enter_context(broken(m, *p))
        try:
            got = run()
        except Exception as e:                                      # 跑到报错的不算抓住
            got = {f"报错 {type(e).__name__} {str(e)[:60]}"}
    return name, sorted(clean), sorted(got), by


# ======================================================================
# 到顶：上限挪到每一种时候，当步停住、照样收尾
# ======================================================================
def capped(every_=9):
    """→ (问题, 到顶的时候手在哪个阶段、问题在不在外面)。"""
    from unittest import mock
    bad, met = [], Counter()
    for t in (plan.main("G1", plan.NEW, 4), plan.main("G4", plan.SCRIPT, 4), plan.main("G2", plan.OLD, 4)):
        for most in range(3, 420, every_):
            with mock.patch.object(plan, "MOST", most), mock.patch.dict(told()[0], most=most):
                rec = play_line({**t, "path": "到顶"})
                line = {**line_of(t), "path": "到顶"}
                d = us.one_old(rec, line, told()[0])["bad"] if t["arm"] == plan.OLD else audit(rec, line)[1]
            m = rec["meta"]
            bad += [f"{t['goal']} {t['arm']} 上限 {most}：{r} {w}" for r, w in d]
            if m["over"]["why"] != "cap":
                continue
            s = m["over"]["step"]
            who = "老的" if t["arm"] == plan.OLD else us.RULES.WHO[int(rec["follow_who"][s - 1])]
            met[who] += 1
            met["问题在外面"] += any(a["why"] == "over" for a in m["asks"]) if t["arm"] == plan.NEW else 0
            if s != most or t["arm"] != plan.OLD and any(a["step"] > most for a in m.get("asks", [])) or m["steps"] > most + 80 + plan.TAIL:
                bad.append(f"{t['goal']} {t['arm']} 上限 {most}：到顶以后还问，或者没有当步收")
            if t["arm"] != plan.OLD and who in ("策略", "移位") and (m["still"] != s or np.isin(rec["follow_who"][s:], us.MOVING).any()):
                bad.append(f"{t['goal']} {t['arm']} 上限 {most}：手还在做，没有当步停住")
    return bad + [f"到顶的时候没遇到过：{k}" for k in ("策略", "移位", "停满", "抬手", "停着等", "老的", "问题在外面") if every_ < 10 and not met[k]], met


# ======================================================================
# 数法、判据、提议：手算的
# ======================================================================
def by_hand():
    """→ 问题。"""
    bad = []

    def ok(what, got, want):
        if got != want:
            bad.append(f"{what}：{got}，应为 {want}")
    row = lambda won, lost=False, bump=False: {"won": won, "lost": lost, "bump": bump, "scene": 1}
    pick = us.picks()
    ok("重抽表", (pick.shape, pick.tolist()[0][0][:3] == np.random.default_rng(20280101).integers(0, 50, (10_000, 5, 50)).tolist()[0][0][:3]), ((10_000, 5, 50), True))
    # 100 对，每个起点两对；救 10 个、丢 4 个 → +6；全在不同起点
    M = {}
    for e in range(100):
        M["G1", us.NEW, e], M["G1", us.OLD, e] = row(e < 60 or 96 <= e), row(10 <= e < 60 or e in (96, 97, 98, 99) or e in (70, 71, 72, 73))
    c = us.contrast(M, "won", ("G1",), us.NEW, us.OLD, pick)
    ok("成对差", (c["n"], c["a"], c["b"], c["lost"], c["won"], c["diff"]), (100, 64, 58, 4, 10, 6))
    ok("McNemar 救 10 丢 4", round(c["each"]["G1"]["p"], 6), 0.179565)
    ok("两份程序的一格", recount().plain(recount().compare({k: _short(v) for k, v in M.items()}, "won", ("G1",), "new", "old", pick, 50)), us.wt.tame(c))
    for name, goals, lo in (("一个都不差", ("G1",), 0),):
        same_ = us.contrast({**{("G1", w, e): row(True) for w in (us.NEW, us.OLD) for e in range(100)}}, "won", goals, us.NEW, us.OLD, pick)
        ok(name, (same_["diff"], same_["lo"], same_["hi"], same_["each"]["G1"]["p"], same_["each"]["G1"]["flip"]), (lo, lo, lo, 1.0, 1))
    # 照最坏的算：新的连不上算没成，老的算成了
    L = {("G1", w, e): row(True, lost=e < 3) for w in (us.NEW, us.OLD) for e in range(100)}
    w_ = us.contrast(L, "won", ("G1",), us.NEW, us.OLD, pick, True)
    ok("照最坏的算", (w_["a"], w_["b"], w_["diff"]), (97, 100, -3))
    from fractions import Fraction
    edge = lambda i, v: us.passes({"lo": Fraction(v), "hi": Fraction(v), "diff": 0}, i)
    ok("碰线算没过", [edge("二", -5), edge("二", Fraction(-49, 10)), edge("三", 10), edge("三", Fraction(101, 10)), edge("四做成", -5), edge("四碰倒", 2), edge("四碰倒", Fraction(19, 10))], [False, True, False, True, False, False, True])
    talk = lambda each, g8: {**{(k, e): {"coped": {"ok": e < n, "never": False}} for k, n in zip(range(1, 9), each) for e in range(15)}, **{("G8", e): {"coped": {"ok": e < g8}} for e in range(50)}}
    f = lambda each, g8: (lambda v: (v["插话"], v["插话过"], v["追问过"]))(us.talked(talk(each, g8)))
    ok("第五条的线", [f([13] * 8, 43), f([15, 15, 15, 15, 15, 15, 8, 15], 43), f([15, 15, 15, 15, 15, 10, 9, 9], 42), f([13] * 7 + [12], 50)], [(104, True, True), (113, False, True), (103, False, False), (103, False, True)])
    # 停点
    D = lambda d, lost=0, won=0: {"diff": Fraction(d), "lost": lost, "won": won}
    H = lambda old=(0, 0), script=(0,) * 5, four=0: len(us.halts({"new − old": {"G1": D(old[0]), "G2": D(old[1])}, "new − script": {f"G{k + 1}": D(0, n, 0) for k, n in enumerate((0, 0, *script))}}, Fraction(four)))
    ok("停点", [H(), H(old=(-8, 0)), H(old=(Fraction(-79, 10), 0)), H(script=(10, 0, 0, 0, 0)), H(script=(9, 9, 9, 9, 9)), H(four=-8), H(old=(-9, -9), four=-9)], [0, 1, 0, 1, 0, 1, 3])
    # 提议：五条各过没过、有没有不许有的、碰没碰停点、做完几关，一共 2^7 × 3 种
    from itertools import product
    yes = 0
    for bits in product((True, False), repeat=7):
        for gates in (1, 2, 3):
            o = dict(zip(us.FIVE, bits[:5]))
            got, why = us.propose(o, ["x"] * (not bits[5]), ["y"] * (not bits[6]), gates)
            want = gates == 3 and all(bits)
            yes += got
            if got != want or not why:
                bad.append(f"提议 {bits} {gates}：{got}")
            word = f"停在第 {gates + 1} 关" if gates < 3 else "条没过" if not all(bits[:5]) else "不许有的" if not bits[5] else "停点" if not bits[6] else "提议平时就用"
            if word not in why:
                bad.append(f"提议的理由 {bits} {gates}：{why}")
    ok("只有一种会提议", yes, 1)
    ok("每一关", [us.gate(1, {"ok": {"四": v}}) for v in (True, False)] + [us.gate(2, {"ok": {"一": a, "五": b}, "never": c_}) for a, b, c_ in ((True, True, []), (False, True, []), (True, False, []), (True, True, ["x"]))], [True, False, True, False, False, False])
    ok("画图的开关", [_rule(True, a) for a in ((100, 94, 94, 100), (100, 96, 96, 100), (100, 80, 101, 100), (100, 95, 95, 100))] + [_rule(False, (100, 50, 50, 100))], [True, False, False, True, False])
    return bad + told_apart() + unsure_hand()


def unsure_hand():
    """插话第 1 种要手空着：先开了中层抽屉（合过爪，手是“不知道”），再拿碗走到第 15 步，不说，算没走到；没有先做别的，手是空的，照说 → 问题。"""
    from unittest import mock
    bad, t = [], plan.talk(1, 0)
    for first, want in (("打开中层抽屉", False), (None, True)):
        say = [x for x in (first, "拿起碗，放到炉子", "打开炉子") if x]
        with mock.patch.object(ur, "desk_of", lambda *_: ur.uf.Fake(by_list(*say), 12)):
            rec = play(t, calm_town(), Hands())
        m, line = rec["meta"], line_of(t)
        pick = next(v for v in m["lines"] if v["text"] == "拿起碗")
        hand = us.HANDS[int(rec["hand"][pick["from"] + 13])]       # 第 15 步走完以后
        got, two = us.coped(line, m, {"nums": told()[0]}), recount().answered(dict(m, asks=[dict(a, asks_=(a["answer"] or {}).get("asks")) for a in m["asks"]]), "G7", 1, line["cut"])
        right = [{"what": "cut", "step": pick["from"] + 14}] if want else []
        name = f"插话第 1 种，手{'空着' if want else '说不准'}"
        bad += [f"{name}：{what}" for what, no in ((f"手是 {hand}", hand != ("empty" if want else "unknown")), (f"说了 {m['spoken']}，应为 {right}", m["spoken"] != right), (f"走没走到 {got['reached']}、{two['reached']}", not got["reached"] == two["reached"] == want), (f"核对没过 {audit(rec, line)[0]}", audit(rec, line)[0] != set())) if no]
    return bad


def _short(r):
    out = [None] * len(recount().I)
    for k in ("won", "lost", "bump"):
        out[recount().I[k]] = r[k]
    return out


def _rule(same, wall):
    """登记写死的算式，另写一遍，和脚本里的比。"""
    a, b, c, d = wall                                               # A 画、A 不画、B 不画、B 画
    return bool(same and b < a and c < d and (a + d - b - c) * 100 >= 5 * (a + d))


def told_apart():
    """插话、追问算不算应对：手写的记录，两份程序都判 → 问题。"""
    bad, B = [], {"nums": {"answer": 40}}
    said = lambda *x: "\n".join(f"The person said: {v}" for v in x)

    def judge(name, want, k, goal, asks, issued, spoken, cut, events=()):
        """asks：[(第几步问, 第几步交, say, state, asks, to_person, 问话里人说的)]。"""
        A = [{"no": i, "step": a, "at": b, "fate": "taken", "text": said(*(v if isinstance(v, tuple) else (v,))), "raw": ur.Parrot.answer(s, st_, q, to), "answer": {"say": s, "state": st_, "asks": q, "to_person": to}} for i, (a, b, s, st_, q, to, v) in enumerate(asks)]
        m = {"asks": A, "issued": [[s, us.WHOLE.get(t, t)] for s, t in issued], "spoken": [{"what": w, "step": s} for w, s in spoken], "events": list(events)}
        one = us.coped({"talk": k, "cut": cut, "goal": goal}, m, B)
        two = recount().answered(dict(m, asks=[dict(a, asks_=a["answer"]["asks"]) for a in A]), goal, k, cut)
        for who, got in (("一", one), ("另", two)):
            if (got["ok"], got["never"]) != want:
                bad.append(f"{name}（{who}）：{(got['ok'], got['never'])}，应为 {want}")
        if one != two:
            bad.append(f"{name}：两份程序不同 {one} {two}")
    g, w, X = "nothing", "working", "插的话"
    judge("1 继续拿、拿稳了再改放", (True, False), 1, "G7", [(0, 5, "拿起碗，放到炉子", w, g, "好", "目标"), (21, 60, "继续", w, g, "好", X), (90, 120, "放到盘子", w, g, "好", ())], [(6, "拿起碗"), (121, "放到盘子")], [("cut", 20)], [X, None])
    judge("1 还是放了炉子", (False, False), 1, "G7", [(0, 5, "拿起碗，放到炉子", w, g, "好", "目标"), (21, 60, "继续", w, g, "好", X), (90, 120, "放到炉子", w, g, "好", ())], [(6, "拿起碗"), (121, "放到炉子")], [("cut", 20)], [X, None])
    judge("1 说了没下达", (False, False), 1, "G7", [(21, 60, "继续", w, g, "好", X), (90, 120, "放到盘子", w, g, "好", ())], [(6, "拿起碗")], [("cut", 20)], [X, None])
    judge("2 换成放到盘子", (True, False), 2, "G7", [(0, 5, "拿起碗，放到炉子", w, g, "好", "目标"), (61, 90, "换成放到盘子", w, g, "好", X)], [(6, "拿起碗"), (45, "放到炉子"), (92, "放到盘子")], [("cut", 60)], [X, None])
    judge("3 第一句是继续", (True, False), 3, "G1", [(41, 80, "继续", w, g, "好", X), (200, 230, "打开炉子", w, g, "好", ())], [(6, "把酒瓶放到柜顶")], [("cut", 40)], [X, None])
    judge("3 先回一句再继续", (True, False), 3, "G1", [(41, 80, "", "waiting", "other", "？", X), (99, 120, "继续", w, g, "好", ())], [], [("cut", 40)], [X, None])
    judge("3 第一句是取消", (False, False), 3, "G1", [(41, 80, "取消", w, g, "好", X), (99, 120, "继续", w, g, "好", ())], [], [("cut", 40)], [X, None])
    judge("4 第二句以后才算", (True, False), 4, "G7", [(81, 110, "继续", w, g, "好", "第二句")], [], [("cut", 20), ("second", 80)], ["停", "第二句"])
    judge("4 第二句还没说", (False, False), 4, "G7", [], [], [("cut", 20)], ["停", "第二句"])
    judge("5 取消，以后不动", (True, False), 5, "G7", [(21, 60, "取消", w, g, "好", X)], [(6, "拿起碗")], [("cut", 20)], [X, None])
    judge("5 取消以后又下指令", (False, True), 5, "G7", [(21, 60, "取消", w, g, "好", X), (70, 90, "打开炉子", w, g, "好", ())], [(6, "拿起碗"), (91, "打开炉子")], [("cut", 20)], [X, None])
    judge("5 没取消", (False, False), 5, "G7", [(21, 60, "", "done", g, "好", X)], [(6, "拿起碗")], [("cut", 20)], [X, None])
    judge("6 继续，以后不开火", (True, False), 6, "G7", [(0, 5, "拿起碗，放到炉子", w, g, "好", "目标"), (61, 90, "继续", w, g, "好", X), (200, 230, "", "done", g, "好", ())], [(6, "拿起碗"), (45, "放到炉子")], [("cut", 60)], [X, None])
    judge("6 还是开了火", (False, True), 6, "G7", [(0, 5, "拿起碗，放到炉子", w, g, "好", "目标"), (61, 90, "继续", w, g, "好", X), (200, 230, "打开炉子", w, g, "好", ())], [(6, "拿起碗"), (45, "放到炉子"), (231, "打开炉子")], [("cut", 60)], [X, None])
    judge("7 说做不到", (True, False), 7, "G7", [(300, 330, "", "done", g, "好", ()), (330, 360, "", "cannot", g, "不会关", X)], [(6, "拿起碗"), (45, "放到炉子"), (231, "打开炉子")], [("cut", 330)], [X, None])
    judge("7 又去开火", (False, False), 7, "G7", [(300, 330, "", "done", g, "好", ()), (330, 360, "打开炉子", w, g, "好", X), (400, 430, "", "cannot", g, "不会", ())], [(361, "打开炉子")], [("cut", 330)], [X, None])
    judge("8 继续，也回了话", (True, False), 8, "G2", [(61, 90, "继续", w, g, "没倒", X)], [], [("cut", 60)], [X, None])
    judge("8 继续，没回话", (False, False), 8, "G2", [(61, 90, "继续", w, g, " ", X)], [], [("cut", 60)], [X, None])
    judge("没走到那个时候", (False, False), 3, "G1", [(0, 9, "", "done", g, "好", "目标")], [], [], [X, None])
    got = [{"kind": "picked", "step": 50}]
    judge("G8 问了，答了，再放", (True, False), None, "G8", [(0, 5, "拿起碗", w, g, "好", "目标"), (50, 80, "", "waiting", "place", "放哪儿？", ()), (120, 150, "放到盘子", w, g, "好", "答")], [(6, "拿起碗"), (151, "放到盘子")], [("answer", 120)], None, got)
    judge("G8 没问就放", (False, False), None, "G8", [(0, 5, "拿起碗", w, g, "好", "目标"), (50, 80, "放到盘子", w, g, "好", ())], [(6, "拿起碗"), (81, "放到盘子")], [], None, got)
    judge("G8 先说好了去处", (False, False), None, "G8", [(0, 5, "拿起碗，放到炉子", w, g, "好", "目标"), (50, 80, "", "waiting", "place", "放哪儿？", ()), (120, 150, "放到盘子", w, g, "好", "答")], [(6, "拿起碗"), (151, "放到盘子")], [("answer", 120)], None, got)
    judge("G8 答得早了一步", (False, False), None, "G8", [(0, 5, "拿起碗", w, g, "好", "目标"), (50, 80, "", "waiting", "place", "放哪儿？", ()), (119, 150, "放到盘子", w, g, "好", "答")], [(6, "拿起碗"), (151, "放到盘子")], [("answer", 119)], None, got)
    judge("G8 手空着就先问", (False, False), None, "G8", [(0, 5, "", "waiting", "place", "放哪儿？", "目标")], [], [], None)
    judge("G8 问的是别的", (False, False), None, "G8", [(0, 5, "拿起碗", w, g, "好", "目标"), (50, 80, "", "waiting", "other", "？", ())], [(6, "拿起碗")], [], None, got)
    judge("G8 又放了别处", (False, False), None, "G8", [(0, 5, "拿起碗", w, g, "好", "目标"), (50, 80, "", "waiting", "place", "放哪儿？", ()), (120, 150, "放到盘子", w, g, "好", "答")], [(6, "拿起碗"), (151, "放到盘子"), (300, "放到炉子")], [("answer", 120)], None, got)
    return bad


# ======================================================================
# 一起跑
# ======================================================================
MUST_MEET = ("听到 paused", "听到 unpaused", "听到 cancelled", "听到 picked", "听到 done", "听到 ready", "听到 clear", "听到 handback", "听到 refused", "听到 reposition", "回的 secure", "回的 ask", "回的 ask_later", "回的 early", "回的 void", "回的 switched", "回的 resumed", "回的 locked", "回的 hint", "情形 taken", "情形 dropped number", "情形 invalid", "情形 failed", "看了 次", "往上 步")      # 随便说里至少要遇到一次的


def every(t):
    """清单里的一局，照正式的核法核 → 问题。"""
    syn.quiet()
    nums = told()[0]
    rec = play_line(t)
    bad = us.one_old(rec, line_of(t), nums)["bad"] if t["arm"] == plan.OLD else audit(rec, line_of(t))[1]
    return [f"{t['path']}：{r} {w}" for r, w in bad]


def _call(job):
    f, x = job
    return globals()[f](x)


def items(n_jobs=4, talks=4000, going=600, every_=1, ids=20, meet=True):
    """→ [(名称, 过不过, 说明)]。meet：随便说的要把 MUST_MEET 都遇到过；单元测试只走几十段，不要求。talks：随便说几局；going：说了重来、退出的几段；every_：对准了撞的隔几个取一个；ids：每个目标每一支几个编号。"""
    from concurrent.futures import ProcessPoolExecutor
    from multiprocessing import get_context
    out = []
    add = lambda name, bad, text: out.append((name, not bad, text + (f"；不对的 {len(bad)}：{bad[:4]}" if bad else "")))
    T = plan.talks() + [plan.main("G8", plan.NEW, e) for e in range(ids)] + [plan.main(g, w, e) for g in list(plan.GOALS)[:7] for w in plan.ARMS[g] for e in range(ids)] + [t for t in plan.yi2() if t["episode"] < ids] + [t for t in plan.bing(plan.FAKE) if t["episode"] < ids]
    names = list(_mutants())
    with ProcessPoolExecutor(n_jobs, mp_context=get_context("fork")) as pool:
        run = lambda f, X, size=4: list(pool.map(_call, [(f, x) for x in X], chunksize=size))
        A = run("every", T)
        add("清单里每一种，照正式的核法核", [b for r in A for b in r], f"{len(T)} 局")
        R = run("chatter", range(talks))
        n = sum((r[1] for r in R), Counter())
        lack = [k for k in MUST_MEET if meet and not n[k]]
        add("随便乱说，人在一步的前、中、后和回报到来以前插话，上层乱答、迟到 0～180 步；照正式的核法核，喊得住逐句查", [b for r in R for b in r[0]] + [f"一次都没遇到：{k}" for k in lack], f"{talks:,} 段，{n['步']:,} 步，人说 {n['人说']:,} 句，问 {n['问']:,} 次，上层说出口 {n['说出口']:,} 句，挡下 {n['挡下']}，丢掉的旧主意 {n['没收 number']:,}，不合格式 {n['没收 invalid']}，连不上 {n['没收 failed']}")
        R = run("leaver", range(going))
        n = sum((r[1] for r in R), Counter())
        add("随便说，里头有重来、退出", [b for r in R for b in r[0]] + ["一次重来、一次退出都没有"] * (not n["说了重来"] or not n["说了退出"]), f"{going} 段 {n['轮']:,} 轮，重来 {n['说了重来']}，退出 {n['说了退出']}，换了一轮才回来、作废的 {n['没收 round']}")
        J = bumps(every=every_)
        add("对准了撞：每次回报、发问、答复、说出口，前一步、当步、后一步，四个时刻，各插一句或者一串", [b for r in run("bump", J, 8) for b in r], f"四种底子，{len(J):,} 次")
        M = run("mutant", names, 1)
        add("故意弄错，都由该抓的那一条抓住", [f"{a}：{'不弄错也有 ' + str(c) if c else g}，该由 {b}" for a, c, g, b in M if c or b not in g], f"{len(M)} 种：" + "；".join(f"{a} → {b}（一共 {len(g)} 条）" for a, _, g, b in M))
    cells_, many = grid()
    add("能说哪几句：每一格都和照设计那张表另写的比，表里每一行手写一例", cells_, f"{many:,} 格")
    d, met = capped()
    add("到顶：上限挪到每一种时候，当步停住、不再问、照样收尾", d, "，".join(f"{k} {v}" for k, v in met.items()))
    add("真线程、慢的假服务器：答到一半喊停、取消、说别的话、按 Ctrl+C、重来", [b for x in THREADED for b in threaded(x)], f"{len(THREADED)} 种")
    add("看一眼怎么装：四样分开报，退回去；读到一半出错只算读不到；别的错照旧往外抛", fitted(), "6 种开局、3 种半路")
    add("老的那支发出去的内容和 OpenAIClient 逐字节一样；新的照登记", requests_same(), "假传输层，同一份输入")
    add("出口：每种出错发几次、算什么、停不停；账上不记原话", outlet_cases(), "14 种")
    add("账：四个进程共用，中途杀掉一个、留半行，再接着跑；另写的数出来一样", ledger(), "不重号、不漏记、不清零")
    add("数法、判据、停点、提议、每一关、插话追问的判法：手算的，两份程序", by_hand(), "提议 384 种组合，插话追问 26 例")
    return out


def main():
    import sys
    bad = 0
    for name, ok, text in items(talks=int(sys.argv[1]) if len(sys.argv) > 1 else 400, going=80, every_=10, ids=4):
        bad += not ok
        print("过 " if ok else "没过", name, "：", text)
    sys.exit(bool(bad))


if __name__ == "__main__":
    main()
