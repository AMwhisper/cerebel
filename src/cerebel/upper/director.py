"""上层模型坐到打字的人的位置上（设计见 docs/gen2/upper_direct.md 第 3 节；停、继续、取消的规矩见 docs/gen2/upper_fix.md 第 3 节）：说同一套短句，传话那一层（relay.py）的规矩原样用，外面只加这几样。只依赖 protocols 和 relay。

    up = Director(words, said, desk, frames, out=打印)       # said：{能说的 12 句: 英文}；desk：怎么叫模型；frames(第几步) → [(第几步的画面, 数据)]，旧的在前，最后一张是现画的
    up.mid, up.look = 中间层, 装配给的 look()                 # look() → Look，这会儿的样子。能说哪几句只从这一份算，这里不去翻中间层的内部
    up.hear("等等，放盘子里吧")                               # 人说的，哪条线程都能叫
    run_skill_episode(up, mid, ...)                          # tick_every = 1

人说的话
  控制词        去掉头尾标点、不分大小写以后整句就是 STOPS 或者取消、继续、重来、退出的：不经过上层，当场按（停、取消），或者排队（继续、重来、退出）
  别的话        拿着传话那把锁做两件事。旧的都作废：没轮到的短句和“继续”、先记着的去处、正在外面的问题；手上有活、或者停着可是还记着“继续”“换”的，按一次停
                按的时候别的线程可能正改到一半，看漏了；所以每一步结清以后再看一遍（turn），手又动着就补按
  重来、退出    不被后面的话冲掉，停、取消也不冲。重来以后说的留给下一轮；退出以后说的不接，当场回一声；停、取消照样当场按
  人说了停、取消，在有新话以前，旧的回报只记下（missed），不叫上层；说了继续，错过的再问
先讲死的五样
  答过          上层有一次有效答复，问话里带着人这句话
  办妥          上层的命令真的生效了，只认回执，对得上是哪一句、哪一件：继续要报接着做了；换成要报换好了、而且换到的就是这一件；别的整句每一句都接了（两句的，去处也记下了）；取消一说出口就算
  不放行 bar    人说了控制词以外的话以后，到办妥为止，停着的旧活不许只凭一句“继续”就动。答了做不到、做完了、等人只算答过，还是不放行
  在办          正在问，情形号还对；或者答了，正等生效（due）。自动问的也算
  取消过 off    人说了取消，或者上层说了取消，到人下一句控制词以外的话为止：旧的回报只记下，不问，不下令
人说继续        照次序看：锁住了，回一声；取消过，当场回没有停着的活；在办，只记下，不作废、不从头问；不放行、手上没有活、上层最近答的是等人，当一句普通的话去问；别的照旧往下传
人说停          当场按。答了还没生效的那一句记成没生效（lost），不放行的照旧不放行；先不问
晚到的回执      中间层已经办了、回执还在路上，人就开了口：记成没生效的那一句留着底（gone），回执到了，照第几句认准，办成的撤掉没生效那句话（两句的只撤接了的那半句），
                被拒的、换到别的一件的改成真的原因。只订正旧话：不算办妥，不放行，按下的停照旧
取消            当场按。不放行、没生效的、错过的，全清
还没开场的时候  开场以前、重来排着、两轮之间说的，都照次序排着，开场时从头照上面算一遍，停、取消那时不再按中间层；这一轮还没收口的，停、取消照旧当场按；排着退出的，后面的新活不接
在途 flight     定下了一句命令、还没确认接手，算手上有活，人开口照样按停。定命令和记在途在同一把锁里（都从 _do 出去）
重问的时候      还没答过、或者答了没生效、又不在这次消息里的原话，和上一次答的没生效、为什么，写在消息最前头
什么时候问      人说了别的话；做完了、手退开了、拿稳了（去处先说好了的不问）、交还；上层自己那句引来的不接、听不懂；取消了而且人还有话没答。锁住了不问，告诉人要重来
                手停着才问，同时只有一个问题在外面。拿着碗在半路停下的，先停满 WINDOW 步
情形号          人又说了话、来了要问的回报、按了停或者取消、重来，号就变。答复回来在同一把锁里验：这一轮、这个号、没有还没处理完的停、取消、重来、退出、这一句这会儿还能说；有一样不对，整个答复作废，看过的消息不算看过
                取图在锁外。取完、交给 desk 以前在锁里再看一遍，变了就不发
叫模型          一律在锁外：desk.send(问题, 第几步)、desk.fetch(第几步) → 答复或者空。主循环只在步与步之间收
出岔子          不合格式：带着原因再问一次，还不行告诉人。连不上：告诉人。人每说一次话最多问 ASKS 次、下 SAYS 句；中间层同一条指令超时两次，不再问，告诉人。手都停着
记下的          asks 每次问的一行：第几步、情形号、能说的、给了几条消息、画面的步号和校验值、答复、第几步交的或者丢的、为什么丢；voiced 给人听的（上层的话、程序自己说的）；halts 人开口以后什么时候按的停
                order 先后：{"n": 号, "round", "step", "what", "ref"}，都在锁里记，只用来查，不影响做什么。what：heard 听到第几句；pressed 为第几句按的；command 第几句定下了命令；told 第几条回话；
                asked、withheld、answered 第几次问发出去了、没发、答复到了；settled 上层的哪几句办妥了；voiced 第几条给人听的
"""
import hashlib
import json
from collections import Counter, deque
from dataclasses import dataclass, field

from cerebel.protocols import CONTINUE
from cerebel.upper.relay import AGAIN, CANCEL, EDGE, GO, QUIT, SWAP, Relay

STOPS = frozenset(("停", "停下", "停一下", "停住", "别动", "先别动", "等一下", "等等", "stop", "wait"))
CONTROL = {CANCEL: "cancel", GO: "go", AGAIN: "again", QUIT: "quit"}
WORD_OF = {v: k for k, v in CONTROL.items()}
LEAVING = ("again", "quit")
COMMA = "，"                                                        # “拿起碗，放到炉子”= 两句挨着说
RUN, PAUSED, STILL = "run", "paused", "still"                       # Look.mode
ACT, MOVE, WAIT, REST, LIFT, NONE = "act", "reposition", "wait", "rest", "lift", "none"      # Look.phase
EMPTY, MAYBE, CAUGHT, LOOSE, UNKNOWN = "empty", "maybe", "caught", "loose", "unknown"        # Look.hand
FREE, UNSURE = (EMPTY, UNKNOWN), (MAYBE, LOOSE)
WINDOW, ASKS, SAYS, TWICE, PAIRS = 10, 20, 10, 2, 20
MUST = frozenset(("done", "clear", "ask", "handback"))              # 一定要问的
IF_MINE = frozenset(("no", "unknown", "whole", "hint", "stale", "locked"))      # 上层自己那句引来的才问
IF_OWED = frozenset(("cancelled", "secure"))                        # 人还有话没答的才问
STATES, ASKING = ("working", "waiting", "done", "cannot"), ("nothing", "place", "other")
LOCKS = " (the arm will stay locked until the person restarts)"
SHAKY = " (the arm will then check its grip and may stay locked until the person restarts; do not promise the person another try)"      # 能说的只有取消，手是抓着的：取消以后还要再查，说不准锁不锁
SPOKE, STOPPED = "the person spoke first", "the person stopped it first"
IDLE_GO, ASK_FIRST = "没有停着的活，不用继续", "先问清你刚才那句，再动"
NOT_YET = {"stop": "还没开始，先不动。说继续再做", "cancel": "好，还没开始的都不做了"}      # 还没开场，前面排着要做的
NO_LINE, BAD_TWICE, USED_UP, SAME_TWICE, LOCKED = "no_line", "bad_twice", "used_up", "same_twice", "locked"      # 程序自己告诉人的几种
NOTICE = {NO_LINE: "连不上上层模型，手停着。停、继续、取消、重来照样管用", BAD_TWICE: "上层模型两次都没答对格式，手停着。再说一句，或者停、继续、取消、重来", USED_UP: "上层模型这一句话已经用满次数，手停着。再说一句，或者继续、取消、重来", SAME_TWICE: "同一件事超时了两次，不再试了，手停着。换个说法，或者取消、重来", LOCKED: "锁住了，要重来"}

PROMPT = """You are the upper layer of a robot arm in a small kitchen scene. A person talks to you in everyday language.
You decide what the arm does next by giving the lower layer one short command at a time. You never control the motion.

Commands the lower layer understands (copy them exactly, nothing else works):
{commands}
拿起碗 picks up the bowl and holds it until it is told where to put it. 拿起碗，放到… picks it up and then puts it
there; use it when the person has already said where the bowl goes.

Each message tells you what has happened since your last answer: what the person said, and what the lower layer
reported, in its own words. It also lists what you can say now.
- 做完了 / 放好了: the lower layer's own check of that one command passed. It does not know the person's goal; you do.
- 超时，没做成: the command ran out of time. Look at the last image. You may give it once more. After it has failed
  twice, tell the person.
- 放到哪儿？: the bowl is in the hand and steady. Name the place if the person has said one, otherwise ask the person.
- 作废: a command or a place that was waiting has been dropped, for example because the arm was stopped. Say it again
  when it is needed.
- 不接: the command was refused, with the reason.
If the person speaks while the arm is moving, the arm has already been stopped for you. Then say 继续 if the current
command should go on, 换成… if another command should replace it, 取消 if it should be dropped.
If the person changes where something goes, the new place replaces the old one.
The images come from the robot's camera, oldest first. The last image is now.

Answer with:
- say: one command from the list of what you can say now, or empty.
- state: working (you gave a command), waiting (you need the person's answer), done (the goal is reached),
  cannot (it cannot be done with these commands).
- asks: what you are asking the person: nothing, place (where something should go), or other.
- to_person: one short sentence for the person, in the person's language.
Before done, check every part of the goal in the last image, one by one, not from memory. For done, name each part
and what the last image shows for it. Give only commands that the person's goal needs."""


def system_prompt(said):
    """附录甲，{commands} 每行“短句 = 英文”，次序照 said。"""
    return PROMPT.replace("{commands}", "\n".join(f"{k} = {v}" for k, v in said.items()))


@dataclass(frozen=True)
class Look:
    """中间层这会儿的样子。"""
    mode: str                                                       # 没停、停着、取消了
    held: int                                                       # 停了几步
    phase: str                                                      # 在哪个阶段
    hand: str                                                       # 手的状态
    picked: bool                                                    # 报过拿稳
    firm: bool                                                      # 最近一窗每步都稳：正在等的看中间层自己数的，停着、取消以后的看外面那层数的
    now: bool                                                       # 这一步稳不稳
    at_stop: bool                                                   # 停的那一刻稳不稳
    locked: bool
    checking: bool                                                  # 取消以后还在查拿没拿稳
    pending: bool                                                   # 还记着“继续”“换”没有做（等停满，或者还没处理）


def busy(x):
    """手上有活：在照策略做、在移位、拿稳了等着、停满、抬手；停着、可是还记着“继续”“换”的也算。"""
    return x.mode == RUN and x.phase != NONE or x.mode == PAUSED and x.pending


def can_say(x, said, put):
    """这会儿能说的几句（设计 3.3 那张表）。said：那 12 句；put：放到三个地方。"""
    swap = [SWAP + s for s in said if COMMA not in s]
    held_well = x.hand == CAUGHT and x.picked
    if x.locked:
        return []
    if x.mode == PAUSED:
        if x.phase == NONE:                                         # 停着，手上没有活
            return [*swap, CANCEL] if x.hand in FREE else [CANCEL]
        if x.hand in FREE:
            return [GO, CANCEL, *swap]
        return [GO, CANCEL] + ([SWAP + s for s in put] if held_well and x.at_stop and x.firm else [])
    if x.mode == STILL:                                             # 取消了
        if x.hand in FREE:
            return list(said)
        return list(put) if held_well and x.firm and not x.checking else []
    if x.phase in (ACT, MOVE, REST, LIFT):                          # 手在动，或者放好了还没退开：不问，也不说
        return []
    if x.hand in FREE:
        return list(said) if x.phase == NONE else [CANCEL]
    return (list(put) if held_well and (x.firm if x.phase == WAIT else x.now) else []) + [CANCEL]


def will_lock(x):
    """这会儿取消，之后只能重来。抓着可是不稳的，取消以后还要再查，事先说不准，不算。"""
    return x.hand in UNSURE and not x.locked


def answer_schema(can):
    text = lambda values: {"type": "string", "enum": list(values)}
    return {"type": "object", "properties": {"say": text([*can, ""]), "state": text(STATES), "asks": text(ASKING), "to_person": {"type": "string"}}, "required": ["say", "state", "asks", "to_person"], "additionalProperties": False}


def check_answer(raw, can):
    """→ (答复, 哪里不对)，两样里有一样是空。哪里不对是写给模型看的，英文。"""
    try:
        a = json.loads(raw)
    except (TypeError, ValueError):
        return None, "it is not valid JSON"
    if not isinstance(a, dict) or set(a) != {"say", "state", "asks", "to_person"} or not all(isinstance(v, str) for v in a.values()):
        return None, "it must be a JSON object with say, state, asks and to_person, all text"
    if a["state"] not in STATES or a["asks"] not in ASKING:
        return None, "state or asks is not one of the allowed values"
    if a["say"] and a["say"] not in can:
        return None, "say is not in the list of what you can say now"
    if (a["state"] == "working") != bool(a["say"]):
        return None, "say must be given when state is working, and must be empty otherwise"
    if (a["state"] == "waiting") != (a["asks"] != "nothing"):
        return None, "asks must name what you ask when state is waiting, and must be nothing otherwise"
    if a["state"] == "waiting" and not a["to_person"].strip():
        return None, "to_person must not be empty when state is waiting"
    return a, None


@dataclass
class Question:
    no: int                                                         # 第几次问，从 0 数，重来也接着数
    round: int
    number: int                                                     # 情形号
    step: int
    can: tuple
    locks: bool                                                     # 旁边要不要写明“取消以后只能重来”
    news: tuple                                                     # 给它看的消息：[(谁, 原话)]
    wrong: str | None                                               # 上一次哪里不合格式
    history: tuple
    system: str
    head: tuple = ()                                                # 重问的时候多写的几句：还没办妥的原话，上一次答的没生效
    shaky: bool = False                                             # 取消后面要不要写可能锁住
    frames: tuple = ()                                              # [(第几步, 数据)]

    @property
    def text(self):
        said = {"人": "The person said", "下": "The lower layer reported"}
        head = [f"Your previous answer was not valid: {self.wrong}. Answer again."] if self.wrong else []
        return "\n".join([*head, "What has happened since your last answer:", *self.head, *(f"{said[w]}: {x}" for w, x in self.news), "You can say now:", *(s + (LOCKS * self.locks or SHAKY * self.shaky) * (s == CANCEL) for s in self.can), f"Images: {len(self.frames)}, oldest first; the last one is now."])

    @property
    def schema(self):
        return answer_schema(self.can)


@dataclass(frozen=True)
class Reply:
    """desk 交回来的。raw 空、error 不空 = 连不上，error 只写哪一类。"""
    raw: str | None
    error: str | None = None
    more: dict = field(default_factory=dict)                        # 用量、几秒、几步、账上的号……原样记下


def seal(data):
    """一张图发出去的那份数据的校验值。"""
    return hashlib.sha256(data if isinstance(data, bytes) else str(data).encode()).hexdigest()


class Director(Relay):
    _answering = False                                              # 正在回的是不是一句继续、换

    def __init__(self, words, said, desk, frames, out=None, voice=None):
        super().__init__(words, out=out)
        self.said, self.put, self.desk, self.frames, self.voice = dict(said), [f"放到{k}" for k in words.places], desk, frames, voice
        self.system, self.look = system_prompt(self.said), None
        self.asks, self.voiced, self.halts, self.later = [], [], [], []
        self.own, self.number, self.out_q, self.sent, self.doer = set(), 0, None, {}, False      # 上层说的是第几句；情形号；在外面的问题；最近说出去的继续、换各是不是上层说的；正在回的这一声是不是回上层的
        self.order = []                                             # 先后，只用来查
        self._fresh()

    def _fresh(self):
        """新的一轮：问的次数、历史、情形都从头。"""
        self.number += 1
        self.news, self.history = [], deque(maxlen=PAIRS)
        self.want = self.owed = False                               # 该问；人有话还没答
        self.quiet = self.missed = False                            # 人说了停、取消，还没有新话；这期间有没有该问没问的
        self.wrong = self.last = None                               # 上一次哪里不合格式；最近收下的答复
        self.off = self.bar = False                                 # 取消过；不放行
        self.due = self.lost = self.gone = None                     # 答了、正等生效的那一句：{"say", "kind", "to", "left"}；没生效的：(哪一句, 为什么)；那一句留的底，等晚到的回执
        self.flight = self.doing = None                             # 定下了、还没确认接手的：(第几句, 哪种命令)；最近停下的时候手上那件
        self.unsettled = []                                         # 人说的、还没答过或者还没办妥的原话
        self._count()

    def _mark(self, what, ref=None):
        self.order.append({"n": len(self.order), "round": self._round, "step": self._step, "what": what, "ref": ref})

    def _count(self):
        """人每说一次话，从头数。"""
        self.calls = self.says = 0
        self.late, self.spent, self.stuck = Counter(), None, None   # 中间层哪条指令超时几次；超时两次的那条；程序说了停在这儿的原因

    # ---------------- 听 ----------------
    def understand(self, text):
        x = text.strip(EDGE).lower()
        return "stop" if x in STOPS else CONTROL.get(x, "talk")

    def _mind(self):
        """拿着锁。Ctrl+C 只立了标志的，先登记。"""
        known = self._bye
        self._heed()
        if self._bye != known:
            self._mark("heard", self._bye)

    def hear(self, text):
        """人说的一句话 → 第几句。哪条线程都能叫。"""
        with self._key:
            self._mind()
            if self._shut:
                i = self._too_late(text, "人")
                self._mark("heard", i)
                return i
            kind, i = self.understand(text), self._hear_down(text, "人")
            self._mark("heard", i)
            leaving = [k for _, k, *_ in self._line if k in LEAVING]
            if self._bye is not None or "quit" in leaving or any(k == "quit" for _, k, _ in self.later):      # 说了退出：新活不接；停、取消照样按
                self._press(i, kind) if kind in ("stop", "cancel") else self._tell("closed", "已经在退出，不接了", i)
            elif not self._open or leaving:                         # 还没开场：排着，留给下一轮
                self._aside(i, kind, text)
            else:
                self._heard(i, kind, text)
            return i

    def _aside(self, i, kind, text):
        """还没开场的时候说的：排着，开场时从头算。停、取消另外当场按：旧的一轮还没收口的；前面排着要做的，告诉人先不做了。"""
        if kind in ("stop", "cancel"):
            waits = False                                           # 前面排着要做的，没有被后来的取消废掉
            for _, k, _ in self.later:
                waits = k == "talk" or waits and k != "cancel"
            if not waits or self._open and self._at_work():
                self._press(i, kind)
            if waits:
                self._voice("程序", NOT_YET[kind], "not_yet")
        self.later.append((i, kind, text))

    def _at_work(self):
        """手上有活：定下了、还没接手的命令也算。"""
        return busy(self.look()) or self.flight is not None

    def _heard(self, i, kind, text, live=True):
        """轮到人说的一句。live：不是开场时从头算的，停、取消要按。"""
        self._count()
        if kind == "go":
            if self._locked or self.off:                            # 锁住了、取消过：回一声
                self.number += 1
                self._notice(LOCKED) if self._locked else self._tell("no", IDLE_GO, i)
                return
            if self.out_q is not None and self.out_q.number == self.number or self.due is not None:      # 在办：只记下，不作废，不从头问
                self.news.append(("人", text))
                return
            if self.bar or self.look().phase == NONE and self.flight is None or self.last is not None and self.last["state"] == "waiting":      # 当一句普通的话去问
                if self.bar:
                    self._voice("程序", ASK_FIRST, "ask_first")
                kind = "talk"
        self.number += 1
        if kind == "talk":
            self._failed(SPOKE)
            self.news.append(("人", text))
            if self.understand(text) != "go":
                self.unsettled.append(text)
            self.want = self.owed = self.bar = True
            self.quiet = self.missed = self.off = False
            self._void()
            self._hold(i)
            if self._locked:                                        # 锁住以后又说话：再告诉一次
                self.want = False
                self._notice(LOCKED)
        elif kind == "stop":                                        # 人有话没答的、不放行的都留着；先不问
            self._failed(STOPPED)
            self.want, self.quiet = False, True
            if live:
                self._press(i, kind)
        elif kind == "cancel":
            self.quiet = True
            self._drop()
            if live:
                self._press(i, kind)
            else:
                self.news.clear()
        elif kind == "go":                                          # 停着的时候错过的，说了继续再问
            self.want, self.quiet, self.missed = self.want or self.missed, False, False
            self._line.append((i, kind, WORD_OF[kind], None))
        else:                                                       # 重来、退出
            self.owed = self.want = False
            self.quiet = True
            self._line.append((i, kind, WORD_OF[kind], None))

    def _drop(self):
        """取消：人说的、上层说的都一样。从这时到人下一句新话，旧的回报只记下。"""
        self.off = True
        self.bar = self.owed = self.want = self.missed = False
        self.due = self.lost = self.gone = None
        self.unsettled.clear()

    def _failed(self, why):
        """答了、正等生效的那一句没成。两句只接了一半的，只写没成的那半句。"""
        u = self.due
        if u is not None:
            self.lost, self.gone, self.due = (COMMA.join(u["left"].values()), why), {**u, "left": dict(u["left"])}, None

    def _hold(self, i=None):
        """人的话没答以前不接着做：手上有活就按停。i：为哪一句按的；空 = 每步结清以后补按的。"""
        if "stop" not in self._pend and self._at_work():
            self._pend.add("stop")
            self.halts.append({"word": i, "step": self._step, "round": self._round})
            self.mid.pause()
            self._mark("pressed", i)

    def _press(self, i, kind):
        """停、取消照旧当场按，只是不冲掉还没轮到的重来、退出。"""
        keep = [v for v in self._line if v[1] in LEAVING]
        self._line = deque(v for v in self._line if v[1] not in LEAVING)
        super()._press(i, kind)
        self._line.extend(keep)
        self._mark("pressed", i)

    # ---------------- 回话 ----------------
    def _tell(self, kind, text, word=None):
        super()._tell(kind, text, word)
        self._mark("told", len(self.told) - 1)
        self._follow(kind, text, word)
        self.news.append(("下", text))
        mine = word in self.own if word is not None else self.doer
        known = kind == "ask" and self._s.early is not None or kind == "done" and self._placed      # 去处先说好了，拿稳了自己接着放；放好了，等手退开
        if kind in MUST and not known or kind in IF_OWED and self.owed or kind in IF_MINE and mine:
            self.number += 1
            if self.quiet or self.off:
                self.missed = True
            else:
                self.want = True
        if self._locked:
            self.want = False
            self._notice(LOCKED)
        elif self.spent is not None:
            self.want = False
            self._notice(SAME_TWICE)
        return CONTINUE

    def _follow(self, kind, text, word):
        """一条回执：定下的命令接手了没有，上层那一句办妥了没有。只看回的是哪一句、哪一件。"""
        ev = self.trace[-1] if self.trace else None                 # 正在送来的那件事
        if kind == "paused":
            self.doing = ev["text"]
        f, u, no = self.flight, self.due, kind in ("no", "unknown", "whole", "hint", "stale", "locked", "handback", "void")
        right = lambda x: kind == "resumed" if x["kind"] == "go" else kind == "switched" and ev["info"].get("switched") == x["to"]      # 接着做了、换好了：对得上是这一件才算
        if f is not None and (word == f[0] and (kind == "ok" or no) if f[1] == "instruct" else kind in ("resumed", "switched", "paused", "cancelled") or no and word is None and self._answering):
            self.flight = None
        if u is None:
            return self._late(kind, text, word, f, no, right)
        if u["kind"] in ("go", "swap"):
            if kind in ("resumed", "switched"):
                self._settled() if right(u) else self._failed(text)
            elif no and word is None and self.doer:
                self._failed(text)
        elif word in u["left"]:
            if kind in ("ok", "early"):
                del u["left"][word]
                if not u["left"]:
                    self._settled()
            elif no:
                self._failed(text)

    def _late(self, kind, text, word, f, no, right):
        """晚到的回执：记成没生效以后才到的。照第几句认准是那一句，只订正那句旧话，别的一样不动。f：回执到以前在途的那一句。"""
        g = self.gone
        if g is None or self.lost is None:
            return
        if g["kind"] in ("go", "swap"):
            if f is None or f[0] not in g["left"]:
                return
            if kind in ("resumed", "switched") and right(g):
                self.lost = self.gone = None
            elif kind in ("resumed", "switched") or no and word is None:
                self.lost, self.gone = (self.lost[0], text), None
        elif word in g["left"]:
            if kind in ("ok", "early"):
                del g["left"][word]
                self.lost = (COMMA.join(g["left"].values()), self.lost[1]) if g["left"] else None
            elif no and kind != "void":                             # 作废的是人那一句冲掉的，原因没有变
                self.lost = self.lost[0], text

    def _settled(self):
        self._mark("settled", self.due["ids"])
        self.bar, self.due = False, None
        self.unsettled.clear()

    def _voice(self, who, text, kind=None):
        r = {"step": self._step, "round": self._round, "who": who, "kind": kind, "text": text}
        self.voiced.append(r)
        self._mark("voiced", len(self.voiced) - 1)
        if self.voice is not None:
            self.voice(r)

    def _notice(self, kind):
        """程序自己告诉人的。同一种，人没有新话以前只说一遍。"""
        if self.stuck != kind:
            self.stuck = kind
            self._voice("程序", NOTICE[kind], kind)

    def _on_handback(self, ev, info):
        if info.get("why") in ("timeout", "not_picked"):
            which = (info.get("which") or [ev.instruction])[0]
            self.late[which] += 1
            self.spent = which if self.late[which] >= TWICE else self.spent
        return super()._on_handback(ev, info)

    def _do(self, item):
        if item[1] in ("go", "swap"):                               # 回音要到下一步才来，中间可能又办了别的一句：记下这一句是谁说的
            self.sent["unpause" if item[1] == "go" else "switch"] = item[0] in self.own
        out = super()._do(item)
        if out.kind in ("instruct", "unpause", "switch"):           # 定下了：和记在途在同一把锁里
            self.flight = item[0], out.kind
            self._mark("command", item[0])
        return out

    def _on_refused(self, ev, info):
        self.doer, self._answering = self.sent.get(info.get("asked"), False), info.get("asked") in ("unpause", "switch")
        out = super()._on_refused(ev, info)
        self.doer = self._answering = False
        return out

    # ---------------- 问 ----------------
    def _ready(self, step):
        """拿着锁。该问就拼一个问题。"""
        if not self.want or self.off or self.out_q is not None or self._pend or self._line or not self._open or self._bye is not None:
            return None
        x = self.look()
        if x.pending:                                               # 继续、换还没做，做了再说
            return None
        if x.mode == RUN and x.phase in (ACT, MOVE, REST, LIFT):    # 手在动：不问，消息留着
            self.want = self.owed
            return None
        if x.mode == PAUSED and x.hand == CAUGHT and x.phase not in (WAIT, NONE) and x.held < WINDOW:      # 拿着碗在半路停下的：停满一窗，稳不稳有数了再问
            return None
        can = can_say(x, self.said, self.put)
        if not can:                                                 # 一句都说不了：等下一件事
            self.want = False
            return None
        if self.calls >= ASKS:
            self.want = False
            self._notice(USED_UP)
            return None
        self.out_q = Question(len(self.asks), self._round, self.number, step, tuple(can), will_lock(x), tuple(self.news), self.wrong, tuple(self.history), self.system, self._reminder(x), can == [CANCEL] and x.hand == CAUGHT)
        return self.out_q

    def _reminder(self, x):
        """重问的时候多写的几句。"""
        here = [t for w, t in self.news if w == "人"]
        out = [f"Not settled yet. The person said: {t}" for t in self.unsettled if t not in here]
        if self.lost is not None:
            out.append("Your last answer, {}, did not take effect ({}).".format(*self.lost) + (f" The arm is still on: {self.words.short(self.doing)}." if x.mode == PAUSED and x.phase != NONE and self.doing else ""))
        return tuple(out)

    def turn(self, step):
        """步与步之间：收答复，补按停，该问就问。只有主循环叫。"""
        r = self.desk.fetch(step)
        with self._key:
            self._step = max(self._step, step)
            self._mind()
            if r is not None:
                self._take(r, step)
            if self.owed and self._open:
                self._hold()
            q = self._ready(step)
        if q is None:
            return
        q.frames = tuple(self.frames(step))
        with self._key:
            self._mind()
            if self._stale(q) is not None:                          # 取图的时候变了：还没交出去，不发
                self.out_q = None
                self._mark("withheld", q.no)
                return
            self.calls += 1
            self._mark("asked", q.no)
            self.asks.append({"no": q.no, "round": q.round, "number": q.number, "step": step, "can": list(q.can), "locks": q.locks, "seen": len(q.news), "text": q.text, "history": len(q.history), "frames": [s for s, _ in q.frames], "images": [seal(v) for _, v in q.frames], "raw": None, "error": None, "fate": None, "why": None, "at": None, "answer": None})
        self.desk.send(q, step)                                     # 锁外
        r = self.desk.fetch(step)
        if r is not None:
            with self._key:
                self._mind()
                self._take(r, step)

    # ---------------- 答 ----------------
    def _stale(self, q):
        """旧主意 → 为什么不算；还算数 → 空。"""
        if q.round != self._round or not self._open:
            return "round"
        if q.number != self.number:
            return "number"
        if self._pend or self._bye is not None or any(k in LEAVING for _, k, *_ in self._line):
            return "press"
        return None

    def _take(self, r, step):
        """拿着锁。答复到了：先验号，再看合不合格式，再看这会儿还能不能说，都对才说出口。"""
        q, self.out_q = self.out_q, None
        row = self.asks[q.no]
        row.update(raw=r.raw, error=r.error, at=step, **r.more)
        self._mark("answered", q.no)
        why = self._stale(q)
        if why is not None:
            row.update(fate="dropped", why=why)
            return
        if r.error is not None:
            row.update(fate="failed", why=r.error)
            self.want = False
            self._notice(NO_LINE)
            return
        a, wrong = check_answer(r.raw, q.can)
        if wrong is not None:
            row.update(fate="invalid", why=wrong)
            if self.wrong is not None:                              # 带着原因问过一次了
                self.want, self.wrong = False, None
                self._notice(BAD_TWICE)
            else:
                self.wrong = wrong
            return
        if a["say"] and a["say"] not in can_say(self.look(), self.said, self.put):
            row.update(fate="dropped", why="cannot_now")
            return
        row.update(fate="taken", answer=a)
        del self.news[:len(q.news)]                                 # 收下了，看过的才算看过
        self.history.append((q.text, r.raw))
        self.want, self.owed, self.wrong, self.last = False, False, None, a
        self.lost = self.gone = None                                # 这次的问话里写过了
        if not a["say"]:                                            # 答过了；停着的旧活还是不放行
            self.unsettled.clear()
        if a["to_person"].strip():
            self._voice("上层", a["to_person"], a["state"])
        if a["say"]:
            if self.says >= SAYS:
                row.update(fate="used_up")
                self._notice(USED_UP)
                return
            self.says += 1
            left = {self._speak(one): one for one in a["say"].split(COMMA)}
            kind, x = self.words.parse(a["say"])
            if kind != "cancel":                                    # 取消一说出口就算办妥
                w = self.words
                self.due = {"say": a["say"], "kind": kind if kind in ("go", "swap") else "say", "to": w.places.get(x) or w.only.get(x) or w.say.get(x), "left": left, "ids": list(left)}
        self._taken(a, step)

    def _speak(self, text):
        """上层说的一句短句，走传话那条路 → 第几句。"""
        kind, x = self.words.parse(text)
        i = self._hear_down(text, "上层")
        self._mark("heard", i)
        self.own.add(i)
        if kind == "cancel":
            self._drop()
            self._press(i, kind)
        else:
            self._line.append((i, kind, x, None))
        return i

    def _taken(self, a, step):
        """收下以后，给跑批的子类用。"""

    # ---------------- 协议 ----------------
    def start(self, task):
        with self._key:
            out = super().start(task)
            self._fresh()
            later, self.later = self.later, []
            for k, (i, kind, text) in enumerate(later):
                if any(v[1] in LEAVING for v in self._line):        # 又说了重来、退出：后面的照样留着，或者不接
                    self.later = later[k:] if self._line[-1][1] == "again" else []
                    break
                self._heard(i, kind, text, live=False)              # 停、取消只改问不问、算不算取消过，不按中间层
        if out.kind == "finish":
            return out
        self.turn(0)
        with self._key:
            return self._do(self._line.popleft()) if self._line and not self._pend else CONTINUE

    def on_tick(self, step):
        self.turn(step)
        with self._key:
            self._mind()
            return super().on_tick(step)


if __name__ == "__main__":
    from cerebel.protocols import Event
    from cerebel.upper.relay import Words

    class Buttons:
        step, log = 0, []

        def pause(self):
            self.log.append("停")

        def cancel(self):
            self.log.append("取消")

        def pressed(self):
            return set()

    class Table:
        """假的 desk：照给的答复依次答，晚 late 步。"""

        def __init__(self, answers, late=0):
            self.answers, self.late, self.box, self.saw = list(answers), late, None, []

        def send(self, q, step):
            self.saw.append(q)
            self.box = step + self.late, self.answers.pop(0)

        def fetch(self, step):
            if self.box is None or step < self.box[0]:
                return None
            (_, r), self.box = self.box, None
            return Reply(json.dumps(r) if isinstance(r, dict) else r)
    W = Words(places={"炉子": "S", "盘子": "P"}, say={"放到炉子": "S", "放到盘子": "P", "打开炉子": "F", "拿起碗": "拿"}, only={}, phrases={}, pick="拿")
    say = lambda s, state="working", asks="nothing", to="好": {"say": s, "state": state, "asks": asks, "to_person": to}
    calm = Look(RUN, 0, NONE, EMPTY, False, False, False, False, False, False, False)
    desk = Table([say("拿起碗，放到炉子"), "不是 JSON", say("继续")], late=0)
    d = Director(W, {"拿起碗": "a", "拿起碗，放到炉子": "b", "打开炉子": "c"}, desk, lambda s: [(s, b"x")])
    d.mid, d.look = Buttons(), lambda: calm
    d.hear("碗搁灶上")
    assert d.start("t").instruction == "拿" and "The person said: 碗搁灶上" in desk.saw[0].text and d.on_tick(1).kind == "continue" and d._s.early[2] == "放到炉子"
    d.look = lambda: Look(RUN, 0, ACT, EMPTY, False, False, False, False, False, False, False)
    d.hear("Wait, put it on the plate")                             # 手在动：旧去处作废，按停
    assert d.mid.log == ["停"] and d._s.early is None and d.owed
    d.look = lambda: Look(PAUSED, 1, ACT, EMPTY, False, False, False, False, False, False, False)
    d.on_event(Event("paused", "拿", 2, 0, 0, {}))
    assert d.on_tick(2).kind == "continue" and d.asks[-1]["fate"] == "invalid" and d.on_tick(3).kind == "unpause" and "not valid JSON" in desk.saw[2].text and not d.owed
    d.hear("STOP!")
    d.on_event(Event("done", "拿", 4, 0, 0, {}))                    # 说了停：旧的回报只记下
    assert d.missed and not d.want and len(d.asks) == 3 and [a["fate"] for a in d.asks] == ["taken", "invalid", "taken"]
    print("上层直接指挥的自检通过")
