"""传话的上层（设计见 docs/gen2/new_entry.md 第 9、10 节和"乙"的补充、两处漏洞、按 Ctrl+C 退出）：把人说的话变成命令。只管传话，不猜意思；以后由大模型替换它。只依赖 protocols。

    relay = Relay(words, out=打印)          # words：听得懂哪些话（Words），启动时由装配算好（evaluation/entry_rig.py）
    relay.mid = 中间层                       # 只用它的 pause()、cancel()、step，和 pressed()：收下了、还没处理的停、取消有哪几种（entry_rig.Waiting）
    relay.say("停")                          # 人说的，哪条线程都能叫
    relay.answer("盘子", 票)                 # 慢上层的口：只收带票的地方名，别的都不收
    relay.leave()                            # 要退出了（第一次 Ctrl+C）：只立一个标志，信号处理函数里可以叫
    relay.so_far()                           # (听到几句, 回了几句)：存盘时照这两个数截，不会截在半句话上
    run_skill_episode(relay, mid, ...)       # tick_every = 1：一步只处理一句

一句话怎么走
  停、取消    不排队，当场按（runtime/pause.py 的那两个按钮，别的线程可以按）。它们以前说的、还没轮到的话，先记着的早答，没用掉的票，都作废，逐句回一声。
              之后说的话要等收到 paused、cancelled 才处理。一轮没开始、正在重来的时候说：只回一句，不带进下一轮
              按的时候可能一步正算到一半，这一步的消息还在后面：取消以后才送到的"拿稳了"不算在问；收到"取消了"时再清一次，别的消息写回来的也不留
              每次都真的按，不因为上一次的还没有回音就省掉：上一次的可能已经处理完了。按下就记着（_pend），一直留到收到回音；收到时整个换成中间层还没处理的那几样，不自己一样样划掉
  别的话      排队，一步处理一句，按说的先后。停着的时候说的普通的话不接，也不留着
  停着的时候说的"盘子""放到盘子""只放到盘子"也不接、不记；继续以后拿稳了照样问。先说的规矩只管没停着的时候
  地方名      它问了才算回答。正在拿、还没问就先说的（"放到盘子""只放到盘子"也一样）先记着，拿稳了自动答，说了几次算最后一次。别的时候单说地方名不算
  放到盘子    卡片正在问，而且恰好对得上一个地方名：当成回答，卡片接着做。对不上、对得上不止一个、没在问：照整句，只做这一句
被拒的话等于没说过：说之前的样子先存一份（_snap），被拒就退回去。回话要等确定没被拒，下一步再说（_settle）
票            每问一次发一张一次性的票。有人答了、换了地方、换了别的活、停、取消、报做完、交还、重来，没用掉的都作废；被拒的换不动票。号一直往上加，重来也不重号。
              停还没处理完、停着的时候不发票；继续以后重新问，才发新票。票在轮到它的那一刻验
退出        打"退出"的排队，轮到才走。leave() 的不排队：say、answer、start、on_tick 一进来先看标志，立了就登记成听到一句"退出"（_bye），后来的话都排在它后面，停、取消、重来都不能把它作废。
              收口（_shut）以后一句都不接，停、取消也不再按，当场回一声。收口以前受理的停、取消，等到它自己的回音再走。不管谁一直喊停，3 步以内一定走
              这一步刚自动发出过早答，又没有停、取消在等：先不收口，等下一步，这会儿说停还来得及按
排队、作废、票、一轮开没开始，都在同一把锁里，锁里只改这几样，不跑策略。标志不用锁：信号处理函数在主线程里插进来，拿锁会和读字的线程互等，动队列会和正在逐句作废的那一段撞上。

回话都在 told 里：{"n": 第几条, "step": 第几步, "kind": 哪种, "text": 念给人听的, "word": 回的是第几句话（没有为空）, "t": 什么时候, "round": 第几轮}；听到的在 heard 里
"""
import threading
import time
from collections import deque
from dataclasses import dataclass, field, replace

from cerebel.protocols import CONTINUE, Command

STOP, CANCEL, GO, SWAP, AGAIN, QUIT = ("停", "停下", "停一下", "停住"), "取消", "继续", "换成", "重来", "退出"
EDGE = " \t\r\n　，。！？；：、…—～·,.!?;:~\"'“”‘’（）()《》<>【】[]"
PAUSED_TEXT = "在暂停：先说继续、换成…，或者取消"
NO_WORK, LOCKED = "手上没有活，要做新的先说取消", "锁住了，只能重来"


@dataclass(frozen=True)
class Words:
    """听得懂哪些话。整句 = 中间层认的指令。"""
    places: dict                                                    # 地方名 → 整句（"盘子" → 放到盘子的那句）
    say: dict                                                       # 短句 → 整句
    only: dict                                                      # "只放到盘子" 这样的短句 → 整句
    phrases: dict                                                   # 口令 → 卡片名
    pick: str                                                       # "拿起"那句的整句
    answers: dict = field(default_factory=dict)                     # 卡片名 → {整句: 恰好对得上的那个地方名}

    def short(self, text):
        """中间层的话 → 念给人听的。卡片里还没答的那一步写的是问句，念成"放到你说的地方"。"""
        if str(text).endswith("？"):
            return "放到你说的地方"
        return next((k for k, v in self.say.items() if v == text), None) or next((k for k, v in self.phrases.items() if v == text), None) or (f"放到{text}" if text in self.places else str(text))

    def parse(self, text):
        """一行字 → (哪种, 内容)。先认控制的那几个，再认口令、地方名、短句。听不懂 → ("?", 原话)。"""
        x = text.strip(EDGE)
        if x in STOP:
            return "stop", x
        if x in (CANCEL, GO, AGAIN, QUIT):
            return {CANCEL: "cancel", GO: "go", AGAIN: "again", QUIT: "quit"}[x], x
        if x.startswith(SWAP):
            y = x[len(SWAP):].strip(EDGE)
            return ("swap", y) if y in self.places or y in self.say or y in self.only else ("?", x)
        for kind, table in (("phrase", self.phrases), ("place", self.places), ("only", self.only), ("say", self.say)):
            if x in table:
                return kind, x
        return "?", x


@dataclass(frozen=True)
class State:
    """说一句话会改的几样；被拒就整个退回去。"""
    card: str = None                                                # 正在做哪个口令（没有卡片为空）
    picking: bool = False                                           # 正在拿，还没问
    asked: bool = False                                             # 问了放哪儿，还没答
    early: tuple = None                                             # 没问就先说的：(第几句, 哪种, 内容)
    ticket: int = None                                              # 还没用掉的那张票


class Relay:
    """满足 protocols.Planner。"""

    def __init__(self, words, out=None, on_ask=None):
        """out(回话)：每回一句叫一次。on_ask(票, 能选的地方)：每发一张票叫一次，给慢上层。"""
        self.words, self.out, self.on_ask, self.mid = words, out, on_ask, None
        self._key = threading.RLock()
        self.told, self.heard, self.trace = [], [], []
        self._line, self._no, self._round = deque(), 0, 0           # 排着的话；发到第几号票；第几轮（从 1 数）
        self._open = False                                          # 一轮正在走
        self._away, self._bye, self._shut = False, None, False      # 要退出的标志（只有 leave 立）；登记成了第几句；收口了，后来的话不接
        self._clear()

    def _clear(self):
        """新的一轮。排着的话留着：上一轮说了"重来"以后又说的，下一轮做。"""
        self._s, self._snap = State(), None
        self._pend = set()                                          # 按了、还没收到回音的停、取消。只问中间层不行："拿稳了"和"停住了"同一步送到时，那边已经处理完，这边还没收到
        self._paused = self._locked = self._placed = False          # 停着；锁住了；"放好了"已经说过，还没退开
        self._word = self._note = None                              # 刚说出去、还不知道接没接的那句；接了以后说什么
        self._used, self._step = -1, 0

    # ---------------- 回话 ----------------
    def _tell(self, kind, text, word=None):
        r = {"n": len(self.told), "step": self._step, "kind": kind, "text": text, "word": word, "t": time.monotonic(), "round": self._round}
        self.told.append(r)
        if self.out is not None:
            self.out(r)
        return CONTINUE

    def so_far(self):
        """→ (听到几句, 回了几句)。同一把锁里一起取：听到了、当场要回的那一句，不会只数到一半。"""
        with self._key:
            return len(self.heard), len(self.told)

    # ---------------- 听 ----------------
    def leave(self):
        """要退出了。给信号处理函数用：只立标志，不拿锁、不打印、不碰队列。"""
        self._away = True

    def _heed(self):
        """拿着锁。立了标志、还没登记的，先记成听到一句"退出"。已经在退出的并进去，不再登记。"""
        if self._away and self._bye is None and not self._shut:
            self._bye = self._hear_down(QUIT, "人")

    def _too_late(self, text, who):
        """收口以后说的：不接，当场回一声。"""
        i = self._hear_down(text, who)
        self._tell("closed", "已经在退出，不接了", i)
        return i

    def say(self, text):
        """人说的一句话 → 第几句。哪条线程都能叫。"""
        with self._key:
            self._heed()
            if self._shut:
                return self._too_late(text, "人")
            kind, x = self.words.parse(text)
            i = self._hear_down(text, "人")
            if kind in ("stop", "cancel"):
                self._press(i, kind)
            else:
                self._line.append((i, kind, x, None))
            return i

    def answer(self, place, ticket):
        """慢上层的口：拿着票答一个地方。没带票的、不是地方名的不收；带了的排队，轮到它时再验。"""
        with self._key:
            self._heed()
            if self._shut:
                return self._too_late(str(place), "慢上层")
            i = self._hear_down(str(place), "慢上层")
            if place not in self.words.places:
                self._tell("slow_only_places", f"这个口只收地方名：{place}", i)
            elif ticket is None:
                self._tell("no_ticket", f"没带票，不收：{place}", i)
            else:
                self._line.append((i, "place", place, ticket))
            return i

    def _hear_down(self, text, who):
        self.heard.append({"i": len(self.heard), "text": text, "who": who, "step": getattr(self.mid, "step", 0) if self._open else None, "t": time.monotonic(), "round": self._round})
        return len(self.heard) - 1

    def _void(self, words=True):
        """没用掉的票、先记着的早答（和排着的话）作废，逐句回一声。"""
        if words:
            for i, _, x, _ in self._line:
                self._tell("void", f"作废：{x}", i)
            self._line.clear()
        if self._s.early is not None:
            self._tell("void", f"作废：先记着的“{self._s.early[2]}”", self._s.early[0])
        self._s = replace(self._s, early=None, ticket=None)
        if self._snap is not None:                                  # 说出去的那句要是被拒，退回去的也不能带着旧票、旧的早答
            self._snap = replace(self._snap, early=None, ticket=None)

    def _press(self, i, kind):
        """停、取消：当场按，每次都真的按。上一次按的可能刚处理完、回音还没到，不能拿它顶这一次；早就停了、取消了的，中间层自己会回一句。"""
        self._void()
        if not self._open:
            self._tell("nothing", "这会儿没有在做的，不用" + ("停" if kind == "stop" else "取消"), i)
            return
        if kind == "cancel":
            if self._word is not None:                              # 刚说出去、还不知道接没接的那句，也一起取消
                self._tell("void", "刚说的那句也取消了", self._word)
                self._word = None
            self._s = State()
            self._snap = None if self._snap is None else State()
            self._note = None
        self._pend.add(kind)
        self._tell("pressed", "好，这就" + ("停" if kind == "stop" else "取消"), i)
        self.mid.pause() if kind == "stop" else self.mid.cancel()

    # ---------------- 说 ----------------
    def _send(self, i, state, cmd, note=None):
        """说出去一句，先存下说之前的样子。note：接了以后要说清楚的。"""
        self._snap, self._s, self._word, self._note, self._used = self._s, state, i, note, self._step
        return cmd

    def _settle(self, step):
        """上一步说的那句没有被拒：这时才说接了，和后面还做不做。"""
        if self._word is None or self._used >= step:
            return
        early = None if self._snap is None else self._snap.early    # 换了别的活：先记着的早答用不上了
        if early is not None and self._s.early is None and early[0] != self._word:
            self._tell("void", f"作废：先记着的“{early[2]}”", early[0])
        self._tell("ok", self._note or "好", self._word)
        self._snap = self._word = self._note = None

    def _do(self, item):
        """轮到一句话 → 命令。"""
        i, kind, x, ticket = item
        s, w = self._s, self.words
        if ticket is not None and ticket != s.ticket:
            return self._tell("stale", f"旧答复，不用了：{x}", i)
        if kind == "?":
            return self._tell("unknown", f"听不懂：{x}", i)
        if kind in ("again", "quit"):
            self._void(words=kind == "quit")                        # 说了重来以后又说的，留给下一轮
            self._open, self._s, self._snap = False, State(), None
            self._shut = kind == "quit"                             # 走了以后再说的，当场回一声；说了重来的，留给下一轮
            self._pend.clear()
            self._tell("bye", "好，重来" if kind == "again" else "好，退出", i)
            return Command("finish", reason=AGAIN if kind == "again" else QUIT)
        if kind == "go":
            self._tell("sent", "好，继续" if self._paused else "继续", i)
            return Command("unpause")
        if kind == "swap":
            self._tell("sent", f"换成{x}", i)
            return Command("switch", x if s.card is not None and x in w.places else w.places.get(x) or w.only.get(x) or w.say[x])
        if self._paused:                                            # 停着的时候说的普通的话都不接，也不留着
            return self._tell("no", f"不接“{x}”：{PAUSED_TEXT}", i)
        whole = w.places.get(x) or w.only.get(x) or w.say.get(x)
        place = whole in w.places.values()
        if place and s.picking and not s.asked:
            if s.early is not None:
                self._tell("void", f"作废：先记着的“{s.early[2]}”", s.early[0])
            self._s = replace(s, early=(i, kind, x))
            return self._tell("early", f"先记着“{x}”，拿稳了再放", i)
        if kind == "phrase":
            return self._send(i, State(card=x, picking=True), Command("instruct", w.phrases[x]), f"好，{x}：先拿起碗")
        if kind == "place":
            if not s.asked:
                return self._tell("whole", f"请说整句，比如“放到{x}”", i)
            return self._send(i, replace(s, asked=False, ticket=None), Command("instruct", x if s.card is not None else whole), f"好，放到{x}" + (f"，之后接着做{s.card}" if s.card is not None else ""))
        if kind == "say" and s.card is not None and s.asked and whole in (match := w.answers.get(w.phrases[s.card], {})):
            return self._send(i, replace(s, asked=False, ticket=None), Command("instruct", match[whole]), f"{x}，之后接着做{s.card}")
        name = x[1:] if kind == "only" else x
        return self._send(i, State(picking=whole == w.pick), Command("instruct", whole), f"好，{name}" if s.card is None else f"只做“{name}”，{s.card}后面的不做了")

    # ---------------- 协议 ----------------
    def start(self, task):
        with self._key:
            self._heed()
            self._clear()
            self._open, self._round, self._shut = True, self._round + 1, False
            if self._bye is not None:                               # 一步不走
                return self._go()
            return self._do(self._line.popleft()) if self._line else CONTINUE

    def on_tick(self, step):
        with self._key:
            self._heed()
            self._step = step
            self._settle(step)
            if self._bye is not None and self._open:
                return CONTINUE if self._used == step and not self._pend else self._go()
            if not self._open or self._pend or self._used == step:  # 停、取消还没有回音；或者这一步已经说过一句
                return CONTINUE
            if self._s.early is not None and self._s.asked and not self._paused:
                return self._auto()
            return self._do(self._line.popleft()) if self._line else CONTINUE

    def _go(self):
        """收口；受理过的停、取消还没有回音就先等，都有了就走。"""
        self._shut = True
        return CONTINUE if self._pend else self._do((self._bye, "quit", QUIT, None))

    def on_event(self, ev):
        with self._key:
            self._step = max(self._step, getattr(self.mid, "step", ev.step))
            self.trace.append({"step": ev.step, "what": ev.kind, "text": ev.instruction, "info": ev.info})
            f = getattr(self, f"_on_{ev.kind}", None)
            return CONTINUE if f is None else f(ev, ev.info or {}) or CONTINUE

    # ---------------- 收到的事 ----------------
    def _ask(self):
        """问放哪儿。停还没处理完、停着的时候只记下要问，不发票。取消还没处理完：不问，也不记。"""
        if "cancel" in self._pend:
            return
        self._s = replace(self._s, picking=False, asked=True, ticket=None)
        if self._paused or self._pend:
            self._tell("ask_later", "拿稳了。继续以后再问放到哪儿")
            return
        self._no += 1
        self._s = replace(self._s, ticket=self._no)
        self._tell("ask", f"放到哪儿？（{'、'.join(self.words.places)}）")
        if self.on_ask is not None:
            self.on_ask(self._no, list(self.words.places))

    def _auto(self):
        """自动补上先记着的早答：占这一步的一句。"""
        early = self._s.early
        self._s = replace(self._s, early=None)
        return self._do((*early, None))

    def _on_picked(self, ev, info):
        self._ask()
        if self._s.early is not None and self._s.ticket is not None and self._used != self._step:
            return self._auto()

    def _on_ask(self, ev, info):
        if info.get("why") is None:
            return self._on_picked(ev, info)
        self._tell("ask", f"放到哪儿？（{'、'.join(self.words.places)}）")

    def _on_refused(self, ev, info):
        asked, why, text = info.get("asked"), info.get("why"), info.get("text", "")
        if asked == "unpause":
            if self._locked:
                return self._tell("locked", LOCKED)
            return self._tell("hint", NO_WORK) if self._paused and why == "no_work" else self._tell("no", "没有停着的活，不用继续" if why == "no_work" else text)
        if asked == "switch":                                       # 被拒的换什么都不动，票也不动
            return self._tell("no", "没换成：" + ("没有停着，先说停" if why == "no_work" and not self._paused else NO_WORK if why == "no_work" else text))
        i, self._word, self._note = self._word, None, None          # 外面那层回的带 asked = instruct；照卡片的执行器自己回的没有 asked，写的是卡片名
        if self._snap is not None:
            self._s, self._snap = self._snap, None
        return self._tell("no", f"不接：{text}", i)

    def _on_paused(self, ev, info):
        self._paused = True
        self._tell("paused", "已经停着" if info.get("already") else "停住了")
        self._pend = self.mid.pressed()

    def _on_unpaused(self, ev, info):
        self._paused, to = False, info.get("switched")
        if to is None:
            self._tell("resumed", f"接着做：{self.words.short(ev.instruction)}")
            if self._s.asked:                                       # 还没答的，重新问，发新票
                self._ask()
            return
        card, w = self._s.card, self.words
        self._void(words=False)
        if card is not None and to in w.places:                     # 说的是地方：卡片接着做
            self._s = State(card=card)
            return self._tell("switched", f"换成放到{to}了，之后接着做{card}")
        self._s = State(picking=to == w.pick)
        return self._tell("switched", f"换成“{w.short(to)}”了" + (f"，{card}后面的不做了" if card is not None else ""))

    def _on_cancelled(self, ev, info):
        if info.get("secure"):                                      # 取消以后又查了一窗：手里还拿着碗
            return self._tell("secure", "碗还拿得稳。接下来只能说放到哪儿")
        self._s, self._snap = State(), None                         # 按下以后，那一步的消息可能又写回来一些：再清一次。排着的新话（_line）不动
        self._paused, self._locked = False, self._locked or bool(info.get("locked"))
        self._placed = False
        say = lambda xs: "、".join(self.words.short(x) for x in xs) or "没有"
        self._tell("cancelled", ("早就取消了" if info.get("already") else f"取消了。做完的：{say(info.get('finished', ()))}；没做的：{say(info.get('undone', ()))}") + (f"。{LOCKED}" if self._locked else ""))
        self._pend = self.mid.pressed()

    def _on_done(self, ev, info):
        if self._s.card is not None and info.get("why") != "complete":
            return None
        card = self._s.card
        self._void(words=False)
        self._s = State()
        self._placed = ev.instruction in self.words.places.values()
        return self._tell("done", f"{card}做完了" if card is not None else "放好了，等手退开" if self._placed else f"做完了：{self.words.short(ev.instruction)}")

    def _on_reposition(self, ev, info):
        return self._tell("moved", f"到位了，开始：{self.words.short(ev.instruction)}")

    def _on_clear(self, ev, info):
        told, self._placed = self._placed, False
        return self._tell("clear", "手退开了" if told else "放好了，手也退开了")

    def _on_handback(self, ev, info):
        why, i = info.get("why"), self._word
        self._word = self._note = self._snap = None
        self._void(words=False)
        self._s, self._placed = State(), False
        again = "dropped" in info and info["dropped"] is not None and self._locked
        self._locked = self._locked or why in ("not_clear", "maybe_held") or info.get("window") == "paused"
        if again:                                                   # 早就锁住了：这是对刚说的那句的回话
            return self._tell("locked", LOCKED, i)
        which = (info.get("which") or [ev.instruction])[0]          # 照卡片做的，instruction 写的是卡片名
        if why == "timeout" and which not in self.words.places.values():
            return self._tell("handback", f"超时，没做成：{self.words.short(which)}。可以说别的", i)
        if why == "timeout":                                        # 放超时：没张过爪、碗还拿稳着的，规矩准许再说一次放到哪儿
            return self._tell("handback", f"超时，没做成：{self.words.short(which)}。碗还拿稳着的话，可以再说一次放到哪儿；不然就取消，或者重来", i)
        what = {"not_picked": "没拿起来", "not_clear": "手没有退开"}.get(why, "没拿稳")
        return self._tell("handback", f"{what}。" + (LOCKED if self._locked else "可以取消，或者重来"), i)


if __name__ == "__main__":
    from cerebel.protocols import Event

    class Buttons:
        step = 0

        def __init__(self):
            self.log, self.new = [], set()

        def pause(self):
            self.log.append("pause")
            self.new.add("stop")

        def cancel(self):
            self.log.append("cancel")
            self.new.add("cancel")

        def pressed(self):
            return set(self.new)
    W = Words(places={"炉子": "S", "盘子": "P"}, say={"放到盘子": "P", "打开炉子": "F", "拿起碗": "拿"}, only={"只放到盘子": "P"}, phrases={"备餐": "rule-2"}, pick="拿", answers={"rule-2": {"P": "盘子"}})
    assert [W.parse(x) for x in ("  停。", "换成 盘子！", "“备餐”", "开饭", "换成备餐")] == [("stop", "停"), ("swap", "盘子"), ("phrase", "备餐"), ("?", "开饭"), ("?", "换成备餐")]
    r = Relay(W)
    r.mid = m = Buttons()
    r.say("停")                                                     # 还没开始：只回一句，不按
    assert r.start("t").kind == "continue" and m.log == [] and r.told[-1]["kind"] == "nothing"
    r.say("备餐")
    assert r.on_tick(1).instruction == "rule-2" and r.on_tick(2).kind == "continue" and r.told[-1]["kind"] == "ok"
    r.on_event(Event("ask", "rule-2", 30, 30, 0, {}))
    assert r.told[-1]["kind"] == "ask"
    r.say("放到盘子")
    assert r.on_tick(31).instruction == "盘子"
    assert r.on_event(Event("refused", "盘子", 31, 0, 0, {"asked": "instruct", "why": "hand_full", "text": "还没拿稳"})).kind == "continue" and r._s.asked and r._s.ticket == 1
    r.answer("盘子", 1)
    assert r.on_tick(32).instruction == "盘子" and r.on_tick(33).kind == "continue" and "接着做备餐" in r.told[-1]["text"]
    r.say("打开炉子")
    r.say("停")
    assert m.log == ["pause"] and r.told[-2]["kind"] == "void" and r.on_tick(34).kind == "continue"
    r.start("t")                                                    # 取消按在一步算到一半的时候，那一步正好报拿稳了：不算在问
    r.say("拿起碗")
    assert r.on_tick(1).instruction == "拿" and r.on_tick(2).kind == "continue"
    r.say("取消")
    m.new.clear()                                                   # 中间层处理了，回音还没到
    r.on_event(Event("picked", "拿", 30, 30, 0, {}))
    r.on_event(Event("cancelled", "拿", 30, 0, 0, {"secure": None}))
    r.say("盘子")
    assert r.on_tick(31).kind == "continue" and r.told[-1]["kind"] == "whole" and r._s == State() and not any(t["kind"] in ("ask", "ask_later") for t in r.told if t["round"] == 2)
    m.log.clear()
    r.say("取消")
    m.new.clear()                                                   # 又处理了，回音还没到，这时又说停：照样真的按，等到它自己的回音才处理后面的话
    r.say("停")
    r.say("打开炉子")
    r.on_event(Event("cancelled", "拿", 32, 0, 0, {"secure": None, "already": True, "voided": ["pause"]}))
    assert m.log == ["cancel", "pause"] and r._pend == {"stop"} and r.on_tick(33).kind == "continue" and r.told[-1]["text"] == "早就取消了"
    m.new.clear()
    r.on_event(Event("paused", "拿", 33, 0, 0, {}))
    assert not r._pend and r.on_tick(34).kind == "continue" and r.told[-1]["text"].startswith("不接“打开炉子”")
    r.start("t")                                                    # 第一次 Ctrl+C：只立标志；以后说的排在"退出"后面，停照样真的按，等到它的回音再走，走了以后不接
    r.say("备餐")
    r.leave()
    assert [h["text"] for h in r.heard][-1] == "备餐" and r._line
    m.log.clear()
    r.say("停")
    assert r.on_tick(1).kind == "continue" and m.log == ["pause"] and [h["text"] for h in r.heard][-3:] == ["备餐", QUIT, "停"]
    r.say("取消")
    m.new.clear()
    r.on_event(Event("paused", "拿", 1, 0, 0, {}))
    assert m.log == ["pause"] and r.told[-2]["kind"] == "closed" and r.on_tick(2).reason == QUIT and r.told[-1]["text"] == "好，退出"
    r.answer("盘子", 1)
    assert r.told[-1]["kind"] == "closed" and r.so_far() == (len(r.heard), len(r.told)) and all(any(t["word"] == h["i"] for t in r.told) for h in r.heard[-5:])
    print("传话的上层自检通过")
