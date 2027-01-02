"""上层直接指挥（U）的装配、出口、账（设计见 docs/gen2/upper_direct.md 第 3 节和登记）。默认不装，没有老入口用它；看一眼默认关。场景由调用方给，本模块不载入 LIBERO。

    state = scene.reset(...)                                         # scene 要包着这里的 SoftSlack，不包也能用，只是看不了肘
    rig, fit = assemble(kit, scene, 目录, is_done, state, look=True)  # 照 entry_rig 装；每一轮重来都重新核、重新装
    up = Director(rig.words, SAID, desk, Frames(scene))
    up.mid, up.look = rig.mid, lambda: look_of(rig)

看一眼怎么装   assemble 先核四样，分开报：没包上报的、臂不对或者缺那个关节、读的时候出错、有数但标着读不到（WHY）。哪一样不对都退回现在的走法，照常能用；fit 里写要的是哪种、实际是哪种、为什么
SoftSlack    只兜住读肘的那一个调用：出错就报成读不到，不把这一轮弄断。reset、step 自己出的错照旧往外抛，不重走一步
look_of      中间层这会儿的样子 → director.Look。翻中间层内部的只有这里
怎么叫模型（desk，director.py 要的两样：send、fetch）
  Live       跑批用：当场真的叫，量它用了几秒，折成 L = ⌈20 × 秒⌉ 步，走足 L 步才交出去
  Fake       假上层：brain(问题) → 原话，晚 L 步
  Canned     不联网重放：照存下的原话、错误、L 依次交
  Phone      真人用：叫模型另开一条线程，主循环不等；重来以后 drop()，还没回来的不等了
  OldSeat    老入口那支的 client：decide(...)，同样的请求体，走同一个出口；出错只抛类别
Outlet       唯一的出口。库自己的重试关掉；只重试连不上、限流、对方出错，一次问话最多发 TRIES 次；超过 SLOWEST 秒算连不上。出错只记类别和状态码，不记原话
Till         一本账，几个进程共用，逐行追加、落盘。每发一次以前先占号：照见过的最贵一次先加上去，会超次数或者超钱就不发，并且从此停住
             钱一律用整数，单位百万分之一美元：输入 token × 8 + 输出 token × 40。命中缓存的也照 8 算，省了多少另报。没拿到用量的照见过的最贵一次；一次都没见过照 5 美分
             写到一半断电的残行跳过去；占了号没有下文的，算发过
API key 只由 openai 库从环境变量 OPENAI_API_KEY 读，这里不碰、不打印、不记。
"""
import contextlib
import fcntl
import json
import math
import os
import threading
import time
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

from cerebel.envs.libero.slack import FAR, JOINT, ArmSlack
from cerebel.evaluation import elbow_flow, entry_rig
from cerebel.evaluation.entry_rig import PLACES, SAY, Waiting
from cerebel.runtime.glance import GlanceMiddle
from cerebel.runtime.pickwait import CAUGHT, WAIT, WINDOW
from cerebel.upper.clients import encode_jpeg
from cerebel.upper.director import PAUSED, Look, Reply

PICK_WORDS = "pick up the bowl"
SAID = {"拿起碗": PICK_WORDS, **{f"拿起碗，放到{k}": f"{PICK_WORDS}, then {v}" for k, v in PLACES.items()},
        **{k: SAY[k] for k in ("打开炉子", "打开中层抽屉", "打开上层抽屉", "把碗放进上层抽屉", "把酒瓶放到柜顶", "把酒瓶放到酒架", "把盘子推到炉子前", "把奶酪放进碗里")}}      # 上层能说的 12 句，次序照设计 3.1

# ======================================================================
# 装配
# ======================================================================
NOT_WRAPPED, WRONG_ARM, READ_ERROR, UNREADABLE = "not_wrapped", "wrong_arm", "read_error", "unreadable"
WHY = {NOT_WRAPPED: "场景外面没有包报肘的那一层", WRONG_ARM: "不是这台臂，或者没有那个关节", READ_ERROR: "读肘的时候出错", UNREADABLE: "肘有数，可是标着读不到"}
LINKS = ("robot0_link3", "robot0_link4", "robot0_link5")            # 每一节在上一节里的位置，够算出伸得最远时关节 4 的角度


class SoftSlack(ArmSlack):
    """报的数和 ArmSlack 一样；读的那一下出错，报成读不到。自己的东西也带 slack_ 开头。"""

    def __init__(self, scene, readable=True):
        super().__init__(scene, readable)
        self.slack_wrong, self.slack_failed = None, 0               # 最近一次读：出的哪种错，没出错是空；一共出过几次

    def slack_added(self, state):
        self.slack_wrong = None
        try:
            q = float(self.slack_scene.physics.data.get_joint_qpos(JOINT))
        except Exception as e:                                      # 读肘出什么错都不许把这一轮弄断
            q, self.slack_wrong, self.slack_failed = math.nan, type(e).__name__, self.slack_failed + 1
        return {**state, "arm_slack": FAR - q, "arm_slack_ok": self.slack_readable and self.slack_wrong is None}

    def slack_arm(self):
        """这台臂伸得最远时关节 4 的角度，从模型里的连杆尺寸算；缺哪一节、缺那个关节 → 空。只读。"""
        try:
            m = self.slack_scene.physics.model
            m.joint_name2id(JOINT)
            a, b, c = (m.body_pos[m.body_name2id(x)] for x in LINKS)
            return -(math.atan2(abs(b[0]), abs(a[1])) + math.atan2(abs(c[0]), abs(c[1])))
        except Exception:
            return None


def unfit(scene, state):
    """看一眼能不能用 → WHY 里的一种；能用 → 空。state：这一轮 reset 刚给的。"""
    if "arm_slack" not in state or "arm_slack_ok" not in state:
        return NOT_WRAPPED
    far = getattr(scene, "slack_arm", lambda: None)()
    if far is None or abs(far - FAR) > 1e-3:
        return WRONG_ARM
    if getattr(scene, "slack_wrong", None) is not None:
        return READ_ERROR
    return None if state["arm_slack_ok"] and math.isfinite(state["arm_slack"]) else UNREADABLE


def assemble(kit, scene, root, is_done, state, look=False, cls=GlanceMiddle, layer=Waiting):
    """→ (Rig, {"want", "got", "why"})。cls：只多记东西的子类。"""
    want, why = elbow_flow.LOOK if look else elbow_flow.NOW, unfit(scene, state) if look else None
    got = elbow_flow.NOW if why else want
    return entry_rig.assemble(kit, scene, root, is_done, middle=elbow_flow.middle(got, cls), layer=layer), {"want": want, "got": got, "why": why}


def one_lock(rig, up):
    """中间层放、看、取停和取消用的那把锁，换成传话那一层的同一把：从记下听见人说停，到放进中间层，中间层那条线插不进来取走空的。
    每一轮新的中间层，在 entry_rig.drive 把 up.mid 指过去以前叫一次；两条线正用着的时候不许换。两把都是可重入的。锁里不许印字、取图、算策略。"""
    if up.mid is rig.mid:
        raise RuntimeError("中间层已经交出去了，不能再换锁")
    rig.mid._key = up._key


def look_of(rig):
    """中间层这会儿的样子。最近一窗稳不稳：停着等的时候看中间层自己数的（停着也照数），别的时候停着、取消了看外面那层数的。"""
    mid, core = rig.mid, rig.core
    phase = mid.ex.where()["phase"]
    seen = core.ok if phase == WAIT else mid.good
    with mid._key:
        asked = {k for k, _ in mid._asked}
    return Look(mode=mid.mode, held=mid.held if mid.mode == PAUSED else 0, phase=phase, hand=core.hand, picked=core.held, firm=len(seen) >= WINDOW and all(list(seen)[-WINDOW:]), now=core.hand == CAUGHT and core.secure(core.state),
                at_stop=mid.sure, locked=core.locked, checking=mid.probe, pending=mid.mode == PAUSED and bool(mid._want or asked & {"unpause", "switch"}))


# ======================================================================
# 画面
# ======================================================================
CAMERA, SIZE, EVERY, QUALITY = "agentview", 384, 10, 90


class Frames:
    """正面画面：第 0 步起每 EVERY 步存一帧（tick）。叫它就给最多两张：至少 EVERY 步以前最近存的一张，加现画的一张 → [(第几步, JPEG)]。"""

    def __init__(self, scene, size=SIZE):
        self.scene, self.size, self.kept, self.spent = scene, size, [], 0.0      # spent：画图一共用了几秒

    def _draw(self):
        t = time.monotonic()
        img = self.scene.render(CAMERA, self.size)
        self.spent += time.monotonic() - t
        return img

    def tick(self, step):
        if step % EVERY == 0:
            self.kept = [*self.kept[-1:], (step, self._draw())]     # 再早的用不到

    def __call__(self, step):
        old = [(s, v) for s, v in self.kept if s <= step - EVERY][-1:]
        return [(s, encode_jpeg(v, QUALITY)) for s, v in [*old, (step, self._draw())]]


# ======================================================================
# 账
# ======================================================================
IN, OUT_, CACHED = 8, 40, 0.4                                       # 每 token 百万分之几美元 = 每百万 token 几美元；命中缓存的只用来另报省了多少
FIRST, CALLS, USD, SLOTS, FEWEST = 50_000, 6000, 85_000_000, 14, 2  # 一次都没见过时照几个百万分之一美元；最多几次；最多多少钱；同时在外面最多几个，限流以后最少留几个
CALLS_UP, USD_UP, AUTH, QUOTA, MODEL_CHANGED = "calls", "usd", "auth", "quota", "model"      # 停住的原因


class Till:
    def __init__(self, folder, calls=CALLS, usd=USD):
        self.folder, self.calls, self.usd = Path(folder), calls, usd
        self.folder.mkdir(parents=True, exist_ok=True)
        self.path, self.at, self._me = self.folder / "till.jsonl", 0, threading.RLock()
        self.booked, self.paid_, self.lost_, self.stops, self.torn, self.slots, self.models = {}, {}, {}, [], 0, SLOTS, []
        self.path.touch()

    # ---------------- 读、写都拿着锁 ----------------
    @contextlib.contextmanager
    def _held(self):
        with self._me, open(self.folder / "lock", "a") as f:        # 同一个进程里的几条线程、几个进程都互斥
            fcntl.flock(f, fcntl.LOCK_EX)
            self._catch_up()
            yield

    def _catch_up(self):
        """读上次以后多出来的行。最后没有换行的是写到一半断了的：记一次残行，跳过去。"""
        with open(self.path, "rb") as f:
            f.seek(self.at)
            new = f.read()
        self.at += len(new)
        for line in new.split(b"\n"):
            if not line.strip():
                continue
            try:
                self._note(json.loads(line))
            except (ValueError, KeyError, TypeError):
                self.torn += 1

    def _note(self, r):
        what = r["what"]
        if what == "book":
            self.booked[r["no"]] = r
        elif what == "paid":
            self.paid_[r["no"]] = r
            if r["model"] not in self.models:
                self.models.append(r["model"])
        elif what == "lost":
            self.lost_[r["no"]] = r
        elif what == "stop":
            self.stops.append(r["why"])
        elif what == "lift":
            self.stops.clear()
        elif what == "slots":
            self.slots = r["n"]

    def _write(self, **r):
        """追加一行，落盘。前一行是残的，先换行。"""
        with open(self.path, "rb+") as f:
            f.seek(0, os.SEEK_END)
            end = f.tell()
            if end:
                f.seek(end - 1)
                if f.read(1) != b"\n":
                    f.write(b"\n")
            f.write((json.dumps({**r, "t": round(time.time(), 3)}, ensure_ascii=False) + "\n").encode())
            f.flush()
            os.fsync(f.fileno())
        self._catch_up()

    # ---------------- 钱 ----------------
    @property
    def worst(self):
        """见过的最贵一次。"""
        return max((r["usd"] for r in self.paid_.values()), default=FIRST)

    def total(self):
        """估的：拿到用量的照实算，别的（在途的、没下文的、出错的）照最贵一次。"""
        return sum(r["usd"] for r in self.paid_.values()) + self.worst * len(self.booked.keys() - self.paid_.keys())

    # ---------------- 一次发送 ----------------
    def book(self, tag, kind, nth=0):
        """占一个号 → 号；不许发 → 空。"""
        with self._held():
            if self.stops:
                return None
            why = CALLS_UP if len(self.booked) + 1 > self.calls else USD_UP if self.total() + self.worst > self.usd else None
            if why is not None:
                self._write(what="stop", why=why)
                return None
            no = max(self.booked, default=-1) + 1
            self._write(what="book", no=no, tag=tag, kind=kind, nth=nth)
            return no

    def paid(self, no, used, model):
        """used：{"in", "out", "cached"}。实际花的比占的多，照实记，超了马上停；回来的模型名变了也停。"""
        with self._held():
            before = self.models[:1]
            self._write(what="paid", no=no, usd=IN * used["in"] + OUT_ * used["out"], **used, model=model)
            for why, yes in ((USD_UP, self.total() > self.usd), (MODEL_CHANGED, before and before != [model])):
                if yes and why not in self.stops:
                    self._write(what="stop", why=why)

    def lost(self, no, why, code=None):
        with self._held():
            self._write(what="lost", no=no, why=why, code=code)

    def stop(self, why):
        with self._held():
            if why not in self.stops:
                self._write(what="stop", why=why)

    def lift(self, why):
        """人查清以后才许叫：放开因为鉴权、额度、模型名停住的。次数、钱到顶的放不开，下一次占号又会停。"""
        with self._held():
            self._write(what="lift", why=why)

    def short(self, x):
        """照这次的两条停线，再叫一次最贵的还缺哪条 → [calls、usd]，都够是空。两条都看：占号先查次数，次数报满的时候钱可能也不够了。x：reopen、told 读出来的。"""
        return [why for why, no in ((CALLS_UP, x["calls"] + 1 > self.calls), (USD_UP, x["usd"] + x["worst"] > self.usd)) if no]

    def reopen(self, why, by_hand=False):
        """看该不该放开，该就放开 → (以前, 放开了没有, 以后)。读账、判断、写、再读都在同一次持锁里：别的进程报的停，要么先写进来、判断的时候看得见，要么等放了锁才写、留得住。
        自动的：停因全是次数、钱，照这次的停线再叫一次最贵的也够，才放。by_hand（人查清以后）：停因里有别的才放；只有次数、钱的不放，停线不许这样越过去。没有停着的，一行都不写。"""
        now = lambda: {"calls": len(self.booked), "usd": self.total(), "worst": self.worst, "stops": list(self.stops)}
        with self._held():
            x = now()
            limits = set(x["stops"]) <= {CALLS_UP, USD_UP}
            go = bool(x["stops"]) and (not limits if by_hand else limits and not self.short(x))
            if go:
                self._write(what="lift", why=why)
            return x, go, now()

    def fewer(self, seen):
        """限流了：同时在外面的少开两个。seen：发的时候是几个；已经减过的不再减。"""
        with self._held():
            if seen == self.slots and self.slots > FEWEST:
                self._write(what="slots", n=max(FEWEST, self.slots - 2))

    # ---------------- 同时在外面几个 ----------------
    @contextlib.contextmanager
    def slot(self):
        """等到一个名额 → (等了几秒, 这时一共几个名额)。用完就放。"""
        t = time.monotonic()
        while True:
            with self._held():
                n = self.slots
            for i in range(n):
                f = open(self.folder / f"slot{i:02d}", "a")
                try:
                    fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    f.close()
                    continue
                try:
                    yield time.monotonic() - t, n
                finally:
                    f.close()
                return
            time.sleep(0.05)

    def told(self):
        """报表用的几样。"""
        with self._held():
            p = list(self.paid_.values())
            return {"calls": len(self.booked), "paid": len(p), "no_usage": len(self.booked) - len(p), "usd": self.total(), "worst": self.worst, "in": sum(r["in"] for r in p), "out": sum(r["out"] for r in p), "cached": sum(r["cached"] or 0 for r in p),
                    "lost": dict(Counter(r["why"] for r in self.lost_.values())), "open": len(self.booked.keys() - self.paid_.keys() - self.lost_.keys()), "stops": list(self.stops), "slots": self.slots, "models": list(self.models), "torn": self.torn, "kinds": dict(Counter(r["kind"] for r in self.booked.values()))}


# ======================================================================
# 出口
# ======================================================================
MODEL, SLOWEST, TRIES, BACK = "gpt-6.3-astra", 60.0, 4, (1.0, 2.0, 4.0)      # 最多发几次；两次之间等几秒
TIMEOUT, CONNECTION, RATE, SERVER, STOPPED, OTHER = "timeout", "connection", "rate", "server", "stopped", "other"
AGAIN = (CONNECTION, RATE, SERVER)
HZ = 20


@dataclass(frozen=True)
class Answer:
    raw: str | None
    error: str | None                                               # 哪一类；没出错是空
    seconds: float                                                  # 从第一次发出去到拿到答复，连重试
    waited: float                                                   # 排队等名额
    sent: tuple                                                     # 账上的几个号
    usage: dict = field(default_factory=dict)
    model: str | None = None

    def more(self):
        return {"seconds": self.seconds, "waited": self.waited, "till": list(self.sent), "usage": self.usage, "model": self.model}


def body(model, system, history, text, images, schema):
    """发出去的内容，和 upper/clients.py 的 OpenAIClient 一样。history：[(role, 文字)]；images：JPEG 的 data URL。"""
    items = [{"role": r, "content": x} for r, x in history]
    items.append({"role": "user", "content": [{"type": "input_text", "text": text}, *({"type": "input_image", "image_url": u} for u in images)]})
    return {"model": model, "instructions": system, "input": items, "text": {"format": {"type": "json_schema", "name": "upper_decision", "schema": schema, "strict": True}}}


def kind_of(e):
    """出了什么错 → (哪一类, 状态码)。原话只在这里看一眼，不往外带。"""
    import openai
    if isinstance(e, openai.APITimeoutError):
        return TIMEOUT, None
    if isinstance(e, openai.APIConnectionError):
        return CONNECTION, None
    if not isinstance(e, openai.APIStatusError):
        return OTHER, None
    code = e.status_code
    if code in (401, 403):
        return AUTH, code
    if code == 429:
        used_up = {getattr(e, "code", None), getattr(e, "type", None)} & {"insufficient_quota", "billing_hard_limit_reached"} or "quota" in str(e.message).lower()
        return (QUOTA if used_up else RATE), code
    return (SERVER if code >= 500 else f"http_{code}"), code


class Outlet:
    def __init__(self, till, kind, model=MODEL, http=None, clock=time.monotonic, sleep=time.sleep):
        """kind：记在账上，new、old、probe、demo、again。http：假的传输层，合成检查用。"""
        from openai import OpenAI
        self.till, self.kind, self.model, self.clock, self.sleep = till, kind, model, clock, sleep
        self.client = OpenAI(max_retries=0, timeout=SLOWEST, **({} if http is None else {"http_client": http, "api_key": "fake"}))

    def ask(self, system, history, text, images, schema, tag):
        want, sent, r, error = body(self.model, system, history, text, images, schema), [], None, STOPPED
        with self.till.slot() as (waited, slots):
            t = self.clock()
            for i in range(TRIES):
                no = self.till.book(tag, self.kind, i)
                if no is None:
                    error = STOPPED
                    break
                sent.append(no)
                r, usage, error = self._once(want, no, slots)
                if error not in AGAIN or i == TRIES - 1:
                    break
                self.sleep(BACK[i])
            seconds = self.clock() - t
        return Answer(None, error, seconds, waited, tuple(sent)) if error else Answer(r.output_text or "", None, seconds, waited, tuple(sent), usage, r.model)

    def _once(self, want, no, slots):
        t = self.clock()
        try:
            r = self.client.responses.create(**want)
        except Exception as e:                                      # 按 Ctrl+C 的不接：占了号没有下文，算发过
            why, code = kind_of(e)
            self.till.lost(no, why, code)
            if why in (AUTH, QUOTA):
                self.till.stop(why)
            elif why == RATE:
                self.till.fewer(slots)
            return None, {}, why
        u, many = getattr(r, "usage", None), {}
        if u is None or u.input_tokens is None or u.output_tokens is None:
            self.till.lost(no, "no_usage")
        else:
            i, o = getattr(u, "input_tokens_details", None), getattr(u, "output_tokens_details", None)
            many = {"in": int(u.input_tokens), "out": int(u.output_tokens), "cached": getattr(i, "cached_tokens", None), "thought": getattr(o, "reasoning_tokens", None)}
            self.till.paid(no, many, r.model)
        return (None, many, TIMEOUT) if self.clock() - t > SLOWEST else (r, many, None)


# ======================================================================
# 怎么叫
# ======================================================================
def as_history(pairs):
    return [(role, x) for q, a in pairs for role, x in (("user", q), ("assistant", a))]


def steps_of(seconds):
    """想了几秒 → 走几步才交出去。"""
    return max(1, math.ceil(HZ * seconds))


class _Later:
    """答复到了、还没走足步数的，先收着。"""
    box = None

    def fetch(self, step):
        if self.box is None or step < self.box[0]:
            return None
        (_, r), self.box = self.box, None
        return r

    def keep(self, step, L, raw, error, more):
        self.box = step + L, Reply(raw, error, {**more, "L": L})


class Live(_Later):
    def __init__(self, outlet, tag):
        self.outlet, self.tag, self.spent = outlet, tag, 0.0

    def send(self, q, step):
        a = self.outlet.ask(q.system, as_history(q.history), q.text, [u for _, u in q.frames], q.schema, self.tag)
        self.spent += a.seconds
        self.keep(step, steps_of(a.seconds), a.raw, a.error, a.more())


class Fake(_Later):
    def __init__(self, brain, L=0):
        self.brain, self.L = brain, L

    def send(self, q, step):
        raw = self.brain(q)
        self.keep(step, self.L(q) if callable(self.L) else self.L, *(raw if isinstance(raw, tuple) else (raw, None)), {})


class Canned(_Later):
    def __init__(self, asks):
        """asks：记录里的 asks，照次序。"""
        self.asks = [a for a in asks]

    def send(self, q, step):
        if not self.asks:
            raise RuntimeError("重放的时候问的次数比记录的多")
        a = self.asks.pop(0)
        self.keep(step, a["L"], a["raw"], a["error"], {k: a[k] for k in ("seconds", "waited", "till", "usage", "model") if k in a})


class Phone:
    def __init__(self, outlet, tag):
        self.outlet, self.tag, self._key, self.n, self.box, self.busy = outlet, tag, threading.Lock(), 0, None, False

    def send(self, q, step):
        with self._key:
            self.n, self.box, self.busy = self.n + 1, None, True
            n = self.n
        threading.Thread(target=self._go, args=(n, q), daemon=True).start()

    def _go(self, n, q):
        try:
            a = self.outlet.ask(q.system, as_history(q.history), q.text, [u for _, u in q.frames], q.schema, self.tag)
            r = Reply(a.raw, a.error, a.more())
        except Exception:                                           # 出口自己坏了也不能把人晾着
            r = Reply(None, OTHER)
        with self._key:
            if n == self.n:                                         # 早就不等它了的，不交
                self.box, self.busy = r, False

    def fetch(self, step):
        with self._key:
            r, self.box = self.box, None
            return r

    def drop(self):
        """重来了：还没回来的不等了，马上当它答过、作废。"""
        with self._key:
            if self.busy:
                self.n, self.busy, self.box = self.n + 1, False, Reply(None, "dropped")


class NoAnswer(RuntimeError):
    """老的那支拿不到答复。话里只有类别，planner.py 会原样写进记录。"""


class OldSeat:
    """给 upper/planner.py 的 LLMPlanner 当 client。asks：每次问的一行，照新的那支的写法，画面只存校验值。"""

    def __init__(self, outlet, tag, quality=QUALITY):
        self.outlet, self.tag, self.quality, self.asks, self.spent = outlet, tag, quality, [], 0.0
        self.name = f"openai:{outlet.model}"

    def decide(self, system, history, message, schema):
        from cerebel.upper.director import seal
        urls = [encode_jpeg(v, self.quality) for v in message["images"]]
        a = self.outlet.ask(system, [(h["role"], h["text"]) for h in history], message["text"], urls, schema, self.tag)
        self.spent += a.seconds
        self.asks.append({"no": len(self.asks), "text": message["text"], "history": len(history), "images": [seal(u) for u in urls], "raw": a.raw, "error": a.error, **a.more()})
        if a.error:
            raise NoAnswer(a.error)
        return a.raw, {"input_tokens": a.usage.get("in"), "output_tokens": a.usage.get("out"), "reasoning_tokens": a.usage.get("thought")}


if __name__ == "__main__":
    import tempfile
    assert len(SAID) == 12 and list(SAID)[1] == "拿起碗，放到炉子" and SAID["拿起碗，放到炉子"] == "pick up the bowl, then put the bowl on the stove"
    with tempfile.TemporaryDirectory() as d:
        a = Till(d, calls=3, usd=200_000)
        assert a.book("x", "new") == 0 and a.total() == FIRST
        a.paid(0, {"in": 1000, "out": 100, "cached": 0, "thought": 0}, "m")
        assert (a.total(), a.worst) == (12_000, 12_000) and a.book("x", "new") == 1 and a.total() == 24_000
        with open(a.path, "ab") as f:
            f.write(b'{"what": "pa')                                # 断电写到一半
        b = Till(d, calls=3, usd=200_000)
        assert b.book("y", "old") == 2 and b.torn == 1 and b.book("y", "old") is None and b.stops == [CALLS_UP] and a.book("x", "new") is None
        print("账、残行、停住：", b.told())
    print("能说的：", SAID)
