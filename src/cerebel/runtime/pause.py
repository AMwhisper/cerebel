"""停、继续、换、取消：套在现有执行器外面的一层（设计见 docs/gen2/stop_go.md）。默认不装；不套就和现在完全一样。

    mid = Pausable(执行器, max_pos=0.05, max_rot=0.5, spec=scene.state_spec, atoms=会做的指令)      # 执行器：Cerebel、HoldMiddle、SkillMiddle、SlotMiddle；后两种自己知道会做什么，不用给 atoms
    out = run_skill_episode(planner, mid, ...)                                     # 两个运行循环都能用
    mid.pause()、mid.unpause()、mid.switch("盘子")、mid.cancel()                    # 直接叫：人按按钮，下一步就生效；别的线程也可以叫，只有这四个（和 command）可以
    Command("pause" / "unpause" / "switch" / "cancel", instruction=换成什么)         # 上层用命令：循环转给 command()

三种情形（mode）
  run     没停。原样转交，一步都不改
  paused  停着。自己发停住的命令：锁住停的那一刻实测的位姿，每步最多 max_pos 米、max_rot 弧度，爪子发 0（冻住内部目标，手指可能还会动一点）。
          不叫里面的 act、observe，只替它更新最新的状态、观测历史、总步数；别的全都冻住
          例外：拿起后停着等的那段（从抓到那一步起），里面本来就停着，照旧让它自己发命令、自己查、自己报，这里只记"在暂停"
  still   取消了，手上没有活。也由这里发停住的命令；说了能做的新话才离开

同一步里撞上了：先由循环把这一步的事件和上层的回话结清，到发下一步动作之前才处理（_boundary）。几句一起来：取消 > 停 > 换 > 继续，只算最前的那句；连说两次换，算后一句。
  停        再说停：回一句已经停着，锁的位姿不换；还没轮到的继续、换作废
  继续、换  最少停满 least 步才查、才做。先后都说了，只算换；换不成也不退回去照继续动
  取消      当场。从第一次取消到真正接上新活，都是同一次取消：这中间再说取消（插了停也一样）只回一句已经取消，锁的位姿、报过的清单、正在查的那一窗都不重来
继续        照策略做的：扔掉剩下的动作，用眼前的状态重新算，连续成立从 0 数，步数上限接着算。移位、停满：接着走。抬手：目标不变，步数重新给满。不查起始区域，不重置随机流
换          只在暂停时有效。能换就结束暂停、换过去；不能就回一句，仍然停着，手上的活不变
停着时普通的下指令不算换：回一句"在暂停"，什么都不变，以后也不补发

手里有什么，只有 HoldMiddle 知道（hand，见 pickwait.py 开头）；别的执行器报"不知道"，换和取消照现在的规矩
           换                                             取消
  空着、不知道  照现在的规矩                               停下，不锁
  没抓到    不换                                          停下，锁住（maybe_held）
  抓到以后  最后 WINDOW 步都拿稳、停的那一刻也稳才换，      停下，再查 WINDOW 步：都拿稳就不锁，再说新话只接"放到哪儿"，放行时最后 WINDOW 步都要稳；
            而且只换成"放到哪儿"那几句（看最后要做的那句）   不是就报没拿稳，锁住（unsure）
  松过手    不换                                          停下，锁住（not_clear）
  停着时一直查拿没拿稳，只在：抓到以后、报过拿稳、停的那一刻也稳。连续 WINDOW 步不稳，或者继续时最后 WINDOW 步不全稳 → 交还（handback，why = unsure，window = paused），这件活作废，锁住
  停的那一刻就不稳的，不当成掉了，可以继续，不许换（快放到的时候碗本来就低）
锁是 HoldMiddle 的那一把：停、继续、换、取消都解不开，新一轮 reset 才解开

没停的时候也看手里有什么（guard，默认关；由来见 docs/gen2/new_entry.md）。关着时没停就原样转交。打开时，外面来的普通的下指令先过这一关，再往里传；卡片自己往下接的不过
  空着、不知道、锁着的，放好以后停满、抬手的时候      照旧（停满、抬手时先记着）
  没抓到                                  不接（hand_full）
  抓到以后，停着等                        只接"放到哪儿"，而且报过拿稳、最后 WINDOW 步都稳。正在问的时候说了谁都不认识的，照旧再问一次
  抓到以后，别的时候（放的路上，没张过爪就超时了）    只接"放到哪儿"，而且报过拿稳、这一步也稳
  松过手，还没退开                        不接（in_bowl）
  不接 = 只回一句 refused（asked = instruct），里面一样都不动：问着的还在问，卡片还是那张。该接的走"换"那条路（put）：说卡片里的地方，卡片接着做；说整句，只做这一句，卡片不要了
  照卡片的执行器装卡片时也多查一样：每个地方最后要做的，必须是"放到哪儿"那几句，不是就 bad_card

报的事（Event.info）
  paused     doing 正在做哪句、phase 在哪个阶段、skill 哪张卡片、hand 手的状态、caught 抓到了没有、already 是不是早就停着
  unpaused   steps 停了几步；moved 各物体从停下到现在挪了多少米、turned 转了多少度、joints 抽屉和旋钮变了多少：只报数，不据此拒绝；switched 换成了什么（继续时为空）
  cancelled  finished 做完的、undone 没做的（含排队的）、hand、locked、why 锁的原因、secure：None = 不用查，或者还要再查；手里拿着的，查完再报一次，secure = True
             already = True：早就取消了，这句只是回话（清单还是第一次报的，secure 总是 None）
  refused    why：no_work 没有停着的活；paused 在暂停；unknown_skill 等（CardError 的 kind）不认识、不能做；in_bowl 手可能还在碗里；hand_full 手里有碗，或者说不准
  handback   没拿稳
  被更要紧的一句盖掉的，写在那件事的 voided 里：只写是哪种话，同一种只写一次；前一句换被后一句换盖掉的也写（switch）
一步里有几件事要报就排队：observe 每步先给里面报的那件，循环接着用 more() 取完这一步剩下的。这一步里又说话得到的回话，run_episode 不当场取，下一步再报。
回合结束后循环用 drain() 把剩的取走，不多走一步

别的线程按停：四种话只往 _asked 里放一句；放进去、照一份来看（idle）、全部取走（_boundary），都在 _key 这把锁里，各只做这一下，锁里不跑策略、不碰执行器，所以按的人不用等。
取走以后才放进去的，下一步动作之前处理：正在算的那一步拦不住，再下一步一定拦得住。别的方法都只许循环那条线程叫。reset 会清掉还没处理的话，正好碰上的那一下会丢
"""
import threading
from collections import deque

import numpy as np
from scipy.spatial.transform import Rotation

from cerebel.protocols import EefDelta, Event
from cerebel.runtime.pickwait import ACT, CAUGHT, EMPTY, LIFTING, LOOSE, MAYBE, MOVE, NONE, UNKNOWN, WAIT, WINDOW, limited

RUN, PAUSED, STILL = "run", "paused", "still"
LEAST = 20                                                          # 最少停几步
HANDS = {EMPTY: "empty", MAYBE: "maybe", CAUGHT: "maybe", LOOSE: "loose", UNKNOWN: "unknown"}      # 对外报的手的状态
IN_BOWL, UNSURE, FULL = "手可能还在碗里，先继续，或者取消", "手里可能有碗，说不准拿没拿稳，先继续，或者取消", "手里有碗，只能说放到哪儿，或者先继续、取消"
RUN_IN_BOWL, RUN_MAYBE, RUN_SHAKY, RUN_FULL = "手可能还在碗里，先停，或者取消", "手里可能有碗，还没确认，等它拿稳，或者先停、取消", "还没拿稳，等一下再说，或者先停、取消", "手里有碗，只能说放到哪儿，或者先停、取消"      # 没停的时候


class Bare:
    """直接套在 Cerebel 外面时，补上执行器该有的几样。"""

    def __init__(self, inner):
        self.inner, self.over = inner, False

    step = property(lambda self: self.inner.step)

    def reset(self, state, seed):
        self.over = False                                           # 手上那条已经报过完成或超时
        self.inner.reset(state, seed)

    def set_instruction(self, text, mode="new"):
        self.over = False
        self.inner.set_instruction(text, mode=mode)

    def take_report(self):
        return None

    def act(self):
        return self.inner.act()

    def observe(self, state):
        ev = self.inner.observe(state)
        self.over = self.over or ev is not None and ev.kind in ("done", "timeout")
        return ev

    def status(self):
        return self.inner.status()

    def where(self):
        busy = self.inner.instruction is not None and not self.over
        return {"doing": self.inner.instruction if busy else None, "phase": NONE if not busy else MOVE if self.inner.repositioning else ACT, "skill": None}

    def work(self):
        doing = self.where()["doing"]
        return {"finished": [], "undone": [] if doing is None else [doing]}

    def cancel(self):
        self.over = True


class Pausable:
    """满足 cerebel.protocols.MiddleLayer，另有 idle、take_report()，和给循环用的 command()、more()、drain()。"""

    def __init__(self, inner, *, max_pos, max_rot, spec=None, atoms=None, least=LEAST, guard=False):
        """guard：没停的时候也看手里有什么（见模块开头）。spec：StateSpec，给了就按名字报每样东西动了多少。atoms：会做的指令；执行器自己不知道的（Cerebel、HoldMiddle）必须给，不然换成不认识的话，要到编码那一步才在循环里报错。"""
        if atoms is None and not hasattr(inner, "can"):
            raise ValueError(f"{type(inner).__name__} 自己不知道会做什么，要给 atoms（会做的指令）")
        self.ex = inner if hasattr(inner, "where") else Bare(inner)
        self.core, self.atoms = inner, None if atoms is None else frozenset(atoms)
        while hasattr(self.core, "inner"):
            self.core = self.core.inner                             # 最里面的 Cerebel
        self.hand = self.core if hasattr(self.ex, "put") else None  # 知道手里有什么的（HoldMiddle）
        self.max_pos, self.max_rot, self.spec, self.least, self.guard = max_pos, max_rot, spec, least, guard
        if guard and hasattr(self.ex, "strict"):
            self.ex.strict = True
        self._key, self._asked = threading.RLock(), deque()         # 还没处理的话；放、看、取都在这把锁里（可重入：信号处理函数里也能按停）

    # ---------------- 协议 ----------------
    step = property(lambda self: self.ex.step)

    @property
    def idle(self):
        """停着、取消以后，或者刚喊了停、取消还没处理，都不算空着：不然循环会直接结束。"""
        with self._key:
            asked = tuple(self._asked)
        return self.mode == RUN and not any(k in ("pause", "cancel") for k, _ in asked) and getattr(self.ex, "idle", False)

    def status(self):
        return self.ex.status()

    def reset(self, state, seed):
        self.ex.reset(state, seed)
        self.mode, self.held, self.own = RUN, 0, False              # 停的第几步；这一步的命令是不是这里发的
        self.now = {"mode": RUN, "held": 0, "own": False}           # 发动作之前的样子，给逐步记录用
        self.log = []                                               # 这一层报过的每件事
        self._want = []                                             # 等着停满的继续、换：[(哪种话, 换成什么)]
        with self._key:
            self._asked = deque()
        self._queue, self._out, self._report = deque(), deque(), None      # 要报的事；这一步正在报的；当场的回话
        self._leave()

    def _leave(self):
        """离开停住：下次再停，重新锁位姿、重新查。"""
        self.pose, self.at = None, None                             # 锁住的位姿；停下那一刻的状态
        self.good = deque(maxlen=WINDOW)                            # 停住以后最近一窗，每步稳不稳
        self.sure = self.watch = self.probe = False                 # 停的那一刻稳不稳；要不要一直查；取消以后还在查
        self.dropped = False                                        # 取消过，还没接上新活

    def sent(self, cmd):
        """这一步实际发给环境的命令。这里自己发的停住命令不转给里面：爪子的 0 不算合，也不算张。"""
        if self.hand is not None and not self.own:
            self.hand.sent(cmd)

    # ---------------- 四种话 ----------------
    def _ask(self, kind, text=None):
        with self._key:
            self._asked.append((kind, text))

    def pause(self):
        self._ask("pause")

    def unpause(self):
        self._ask("unpause")

    def switch(self, text):
        self._ask("switch", text)

    def cancel(self):
        self._ask("cancel")

    def command(self, kind, text=None):
        """上层的命令，由运行循环转来。"""
        self.switch(text) if kind == "switch" else {"pause": self.pause, "unpause": self.unpause, "cancel": self.cancel}[kind]()

    def _boundary(self):
        """上一步已经结清，下一步的动作还没发：处理这中间收到的话。"""
        with self._key:
            asked, self._asked = self._asked, deque()               # 整个换掉：换之前放进来的都在里面，之后放的留到下一步
        said, self._want = [*self._want, *asked], []
        first, text, voided = self._first(said)
        if first == "cancel":
            self._cancel(voided)
        elif first == "pause":
            self._pause(voided)
        elif first is not None and self.mode != PAUSED:
            self._tell(self._refuse(first, text, "no_work", "没有停着的活", voided))
        elif first is not None and self.held < self.least:
            self._want = said
        elif first is not None:
            self._switch(text, voided) if first == "switch" else self._unpause()

    @staticmethod
    def _first(said):
        """几句话里算哪一句 → (哪种, 换成什么, 被盖掉的有哪几种)。同一种说了几遍算最后一遍；换说了几遍，前面的也是被盖掉的。"""
        kinds = [k for k, _ in said]
        first = next((k for k in ("cancel", "pause", "switch", "unpause") if k in kinds), None)
        return first, next((x for k, x in reversed(said) if k == first), None), [k for k in dict.fromkeys(kinds) if k != first or k == "switch" and kinds.count(k) > 1]

    # ---------------- 停 ----------------
    def _pause(self, voided):
        w, already = self.ex.where(), self.mode == PAUSED
        if not already:
            h, state = self.hand, self.core.state
            if self.mode == RUN:
                self._leave()
            self.mode, self.held, self.at = PAUSED, 0, state
            self.sure = h is not None and h.hand == CAUGHT and h.secure(state)
            self.watch = self.sure and h.held and w["phase"] not in (NONE, WAIT)
            if w["phase"] != WAIT:
                self._lock_pose()
        self._tell(self._event("paused", w["doing"], **w, **self._hand(), already=already, voided=voided))

    def _lock_pose(self):
        if self.pose is None:
            s = self.core.state
            self.pose = s["eef_pos"].copy(), s["eef_quat"].copy()

    def _hand(self):
        h = self.hand
        return {"hand": "unknown", "caught": None} if h is None else {"hand": HANDS[h.hand], "caught": h.hand == CAUGHT if h.hand in (MAYBE, CAUGHT) else None}

    # ---------------- 继续、换 ----------------
    def _unpause(self):
        w = self.ex.where()
        if w["phase"] == NONE:
            return self._tell(self._refuse("unpause", None, "no_work", "没有停着的活"))
        if self.watch and not self._steady():
            self.watch = False
            return self._tell(self.ex.lose())
        if w["phase"] == ACT:
            self.core.queue.clear()
            self.core.done_count = 0
        elif w["phase"] == LIFTING:
            self.hand.relift()
        self._go(w["doing"], None, [])

    def _go(self, doing, switched, voided):
        ev = self._event("unpaused", doing, steps=self.held, **self._moved(), switched=switched, voided=voided)
        self.mode, self.held = RUN, 0
        self._leave()
        self._tell(ev)

    def _steady(self):
        """最后一窗每步都稳。"""
        return len(self.good) == WINDOW and all(self.good)

    def _switch(self, text, voided):
        no = self._cannot(text)
        if no is not None:
            return self._tell(self._refuse("switch", text, *no, voided=voided))
        doing = self.ex.where()["doing"]
        self.ex.put(text) if self._holding() else self.ex.set_instruction(text)
        self._go(doing, text, voided)
        r = self.ex.take_report()                                   # 换过去当场就有的结果（如要做的都已经做好）
        if r is not None:
            self._queue.append(r)

    def _holding(self):
        return self.hand is not None and self.hand.hand == CAUGHT

    def _cannot(self, text):
        """换不了的原因 → (why, 说的话)；能换 → None。"""
        h = self.hand
        if h is not None and h.hand == LOOSE:
            return "in_bowl", IN_BOWL
        if h is not None and h.hand == MAYBE:
            return "hand_full", UNSURE
        if self._holding():
            if self.ex.place_of(text) is None:
                return "hand_full", FULL
            waiting = self.ex.where()["phase"] == WAIT              # 里面自己在查：看它的
            ok = h.held and self.sure and (len(h.ok) >= WINDOW and all(h.ok[-WINDOW:]) if waiting else self._steady())
            return None if ok and not h.locked else ("hand_full", UNSURE)
        if hasattr(self.ex, "can"):
            e = self.ex.can(text)
            return None if e is None else (e.kind, e.text)
        return None if text in self.atoms or text == getattr(self.ex, "pick", None) else ("unknown_skill", f"不认识“{text}”")

    def _moved(self):
        a, b, s = self.at, self.core.state, self.spec
        names = (lambda k, n: getattr(s, k) if s is not None else [str(i) for i in range(n)])
        turn = [np.degrees((Rotation.from_quat(q) * Rotation.from_quat(p).inv()).magnitude()) for p, q in zip(a["obj_quat"], b["obj_quat"])]
        objects, joints = names("objects", len(turn)), names("joints", len(b["fixture_qpos"]))
        return {"moved": dict(zip(objects, np.linalg.norm(b["obj_pos"] - a["obj_pos"], axis=1).tolist())), "turned": dict(zip(objects, map(float, turn))), "joints": dict(zip(joints, (b["fixture_qpos"] - a["fixture_qpos"]).tolist()))}

    # ---------------- 取消 ----------------
    def _cancel(self, voided):
        if self.dropped:                                            # 早就取消了：只回一句，别的都接着原来的
            self.mode, self.held = STILL, 0
            return self._tell(self._cancel_event(None, voided, already=True))
        h, w, work = self.hand, self.ex.where(), self.ex.work()
        if self.mode == RUN:
            self._leave()
        self._lock_pose()
        self.ex.cancel()
        if h is not None and h.hand in (LOOSE, MAYBE):
            h.lock_up("not_clear" if h.hand == LOOSE else "maybe_held")
        self.probe = self._holding() and not h.locked
        self.mode, self.held, self.watch, self.dropped = STILL, 0, False, True
        self.good.clear()                                           # 从取消算起，再查一窗
        self._cancelled = w["doing"], {**work, **self._hand()}
        self._tell(self._cancel_event(None, voided))

    def _cancel_event(self, secure, voided=(), already=False):
        doing, info = self._cancelled
        h = self.hand
        return self._event("cancelled", doing, **info, locked=h is not None and h.locked, why=h.lock["why"] if h is not None and h.locked else None, secure=secure, already=already, voided=list(voided))

    # ---------------- 下达 ----------------
    def _unfit(self, text):
        """没停的时候，手里的情况接不了这句 → (why, 说的话)；接得了，或者照旧往里传 → None。"""
        h = self.hand
        if h is None or h.locked or h.rest or h.lifting is not None or h.hand not in (MAYBE, CAUGHT, LOOSE):      # 停满、抬手：照旧先记着
            return None
        if h.hand != CAUGHT:
            return ("in_bowl", RUN_IN_BOWL) if h.hand == LOOSE else ("hand_full", RUN_MAYBE)
        if self.ex.place_of(text) is None:
            return None if hasattr(self.ex, "stray") and self.ex.stray(text) else ("hand_full", RUN_FULL)
        firm = len(h.ok) >= WINDOW and all(h.ok[-WINDOW:]) if h.waiting else h.secure(h.state)
        return None if h.held and firm else ("hand_full", RUN_SHAKY)

    def set_instruction(self, text, mode="new"):
        self._put_off()
        if self.mode == PAUSED:
            self._report = self._logged(self._refuse("instruct", text, "paused", "在暂停：先继续、换，或者取消"))
            return
        if self.mode == STILL and self._holding() and not self.hand.locked:
            if self.ex.place_of(text) is None or self.probe or not self._steady():
                self._report = self._logged(self._refuse("instruct", text, "hand_full", FULL if self.ex.place_of(text) is None else UNSURE))
                return
            self.ex.put(text)
        elif self.guard and self.mode == RUN and (no := self._unfit(text)) is not None:
            self._report = self._logged(self._refuse("instruct", text, *no))
            return
        elif self.guard and self.mode == RUN and self._holding() and not self.hand.locked and self.ex.place_of(text) is not None:
            self.ex.put(text)                                       # 该接的"放到哪儿"：卡片那层直接下达的话，问着的时候会拒整句，放的路上会拒卡片里的地方名
        else:
            self.ex.set_instruction(text, mode=mode)
        self._report = self.ex.take_report()
        locked = self.hand is not None and self.hand.locked
        if self.mode == STILL and not locked and (self._report is None or self._report.kind != "refused"):
            self.mode = RUN                                         # 接了新的活；没接成的，仍然停在取消的地方
            self._leave()

    def take_report(self):
        r, self._report = self._report, None
        return r

    def _put_off(self):
        """当场的回话没有人取（run_episode）：排进队里。"""
        if self._report is not None:
            self._queue.append(self.take_report())

    # ---------------- 每一步 ----------------
    def act(self):
        self._boundary()
        # 没停、可是里面空着：刚换成的那件当场就报做完了，这一步也由这里停住
        self.own = self.mode == STILL or self.mode == PAUSED and self.ex.where()["phase"] != WAIT or self.mode == RUN and getattr(self.ex, "idle", False)
        self.now = {"mode": self.mode, "held": self.held + 1 if self.mode == PAUSED else 0, "own": self.own}
        if not self.own:
            return self.ex.act()
        self._lock_pose()                                           # 停着等的时候没拿稳，里面交还了：从这一步起由这里停住
        s, (p0, q0) = self.core.state, self.pose
        turn = (Rotation.from_quat(q0) * Rotation.from_quat(s["eef_quat"]).inv()).as_rotvec()
        return EefDelta(dpos=limited(p0 - s["eef_pos"], self.max_pos), drot=limited(turn, self.max_rot), gripper=0.0)

    def observe(self, state):
        self._put_off()
        if self.mode == PAUSED:
            self.held += 1
        if not self.own:
            ev = self.ex.observe(state)
        else:
            self.core.hist.push(state)
            self.core.state = state
            self.core.step += 1
            if hasattr(self.ex, "state"):                           # SkillMiddle 自己也留着一份最新的状态
                self.ex.state = state
            ev = self._look(state)
        self._out.extend(self._queue)                               # 上一步没取完的还在前面
        self._queue.clear()
        return ev if ev is not None else self.more()

    def _look(self, state):
        """这里停住的时候，手里拿着碗的，每步查一次稳不稳。"""
        h = self.hand
        if not self._holding() or h.locked:
            return None
        self.good.append(h.secure(state))
        if self.probe and len(self.good) == WINDOW:
            self.probe = False
            if all(self.good):
                h.held = True
                return self._logged(self._cancel_event(True))
            return self._logged(self.ex.lose())
        if self.watch and len(self.good) == WINDOW and not any(self.good):
            self.watch = False
            return self._logged(self.ex.lose())
        return None

    # ---------------- 要报的事 ----------------
    def more(self):
        """这一步要报的下一件；没有 → None。"""
        return self._out.popleft() if self._out else None

    def drain(self):
        """回合结束：最后一步也要结清，再把没报的全取走。"""
        self._boundary()
        self._put_off()
        out = [*self._out, *self._queue]
        self._out, self._queue = deque(), deque()
        return out

    def _event(self, kind, which, **info):
        return Event(kind, which, self.step, 0, 0, info)

    def _refuse(self, asked, which, why, words, voided=()):
        return self._event("refused", which, why=why, text=words, asked=asked, voided=list(voided))

    def _logged(self, ev):
        self.log.append({"step": ev.step, "kind": ev.kind, "text": ev.instruction, "info": ev.info})
        return ev

    def _tell(self, ev):
        self._queue.append(self._logged(ev))


if __name__ == "__main__":
    from cerebel.evaluation import stopgo_synth
    stopgo_synth.main()
