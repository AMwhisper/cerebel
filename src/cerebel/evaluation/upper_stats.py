"""上层直接指挥（U）的核对、数法、判据、提议、预测、报表（设计见 docs/gen2/upper_direct.md 第 4～8 节和登记）。离线读逐步记录，不载入中间层、上层；转动用 scipy，为了和正式的逐位相同。

和跑批那边分开写的，都不从 upper_plan、upper_flow、upper_run、upper/director、runtime 取：
registered  该跑哪些：目标、说法、插话、规模、种子从这份设计原文和登记读；能说的 12 句、别的前一句也从那里读
Saga        T 核对用的那台状态机（elbow_stats.Tale）往上接：停、连着停、继续、换、取消、查拿没拿稳、一步里几句话一起来，传话那一层，和上层那一层：
            什么时候该问、能说哪几句、情形号、给哪些消息、第几步交出去、收不收、为什么不收、说出口没有、什么时候停在原地。输入只有真的状态、整口动作、谓词、人说的话、上层的原话和 L
            谁在说话由 plot 给：Reads 照剧本，Runs 上层指挥（人什么时候插话照登记的规矩另推）
held        喊得住：从人的原话和每一步实际发命令的是谁逐条推，不看按没按停的记录
one         一局新的（照剧本、上层指挥、假上层）的全部核对；one_old 老的那支；alike 两份整局比；start_of 开局
row_of      一局一行；coped 插话、追问算不算应对；tests 五条；gate 每一关过没过；propose 提不提议；report、predictions、reading、lines
时间照 T：环境步从 1 数，按步的数组第 s 步在第 s − 1 行，状态和 upper_pred 的第 s 行是第 s 步执行之后，第 0 行是开局。
"""
import hashlib
import json
import math
import re
from collections import Counter, deque
from fractions import Fraction
from pathlib import Path

import numpy as np

from cerebel.evaluation import align_design as ad
from cerebel.evaluation import elbow_stats as et
from cerebel.evaluation import handoff_stats as hs
from cerebel.evaluation import leave_stats as st
from cerebel.evaluation import walk_stats as wt
from cerebel.evaluation.entry_design import WIDE
from cerebel.evaluation.follow import mcnemar_exact
from cerebel.evaluation.stopgo_stats import HANDS

RULES = st.RULES
DOC = Path(__file__).resolve().parents[3] / "docs/gen2/upper_direct.md"
T_OLD, R_OLD = "runs/gen2_elbow/main", "runs/gen2_inflow/calm"
SCALE = {}                                                          # 缩小的假批次才用：{登记里的个数: 缩小以后的}
OFF, SCRIPT, NEW, OLD, FAKE = "off", "script", "new", "old", "fake"
BOWL, CHEESE, BOTTLE, PLATE = RULES.BOWL, RULES.CHEESE, RULES.BOTTLE, RULES.PLATE
same = hs.same
WHOLE = {**st.WHOLE, "打开中层抽屉": "open the middle drawer of the cabinet", "把盘子推到炉子前": "push the plate to the front of the stove"}      # 短句 → 整句
SHORT = {v: k for k, v in WHOLE.items()}
PICK, PUT = RULES.PICK, RULES.PUT
NUMBER = {"打开中层抽屉": 0, "放到炉子": 1, "把酒瓶放到柜顶": 2, "打开上层抽屉": 3, "把碗放进上层抽屉": 4, "放到柜顶": 5, "把盘子推到炉子前": 6, "把奶酪放进碗里": 7, "打开炉子": 8, "放到盘子": 9, "把酒瓶放到酒架": 10}      # 短句是第几条指令，upper_pred 的列
COLUMN = {WHOLE[k]: v for k, v in NUMBER.items()}


# ======================================================================
# 该跑哪些：从设计原文、登记读
# ======================================================================
def _doc(text=None):
    text = text or DOC.read_text()
    a = text.index("\n# 上层模型直接指挥新的中间层（简称 U）：设计")
    b = text.index("\n# 登记：开跑前写死的", a)
    return text[a:b], text[b:]


cells = lambda x: [c.strip() for c in x.strip().strip("|").split("|")]
one_of = lambda rule, text: st._one(rule, text)


def said_by(text):
    """设计 3.1：上层只能说的 12 句，按次序。"""
    s = re.search(r"上层只能说短句：(.*?)；停着的时候另有", text).group(1).replace("（两句挨着说，去处先记着，拿稳了自动接着放）", "")
    out = []
    for part in s.split("；"):
        head = next((h for h in ("拿起碗，放到", "打开", "把酒瓶放到") if part.startswith(h)), None)
        out += [part] if head is None else [x if x.startswith(head) else head + x for x in re.split(r" / |、", part)]
    return out


def books(text=None):
    """→ {goals, styles, talks, says, before}：八个目标、四种说法、八种插话、12 句、乙二的四种前一句。"""
    d, r = _doc(text)
    goals = {}
    for x in d.splitlines():
        if re.match(r"\| G\d \| .* \| #\d+ \|", x):
            g, name, where, task, say = cells(x)
            goals[g] = {"name": name, "instr": int(where.strip("#")), "scene": int(task), "say": [re.sub(r"（.*?）", "", v).strip() for v in say.split("→") if not v.strip().startswith("（")]}
    a, b = d[d.index("## 附录乙"):d.index("## 附录丙")], d[d.index("## 附录丙"):]
    arrow = lambda v: v.split(" → ") if " → " in v else [v, None]
    styles = {cells(x)[0]: [arrow(v) for v in cells(x)[1:]] for x in a.splitlines() if re.match(r"\| G\d", x)}
    when, talks = {}, {}
    for x in d.splitlines():
        if re.match(r"\| \d \| G\d", x):
            k, w = int(cells(x)[0]), cells(x)[1]
            goal, stage = re.match(r"(G\d)，(.*)", w).groups()
            n = re.search(r"第 (\d+) 步", stage)
            when[k] = goal, next(v for key, v in (("说做完了", "done"), ("拿起碗", PICK), ("往炉子", WHOLE["放到炉子"]), ("放酒瓶", WHOLE["把酒瓶放到柜顶"]), ("打开炉子", WHOLE["打开炉子"])) if key in stage), int(n[1]) if n else 0, "手空着" in stage
    for x in b.splitlines():
        if re.match(r"\| \d", x):
            k, *v = cells(x)
            talks[int(k)] = {"goal": when[int(k)][0], "when": when[int(k)][1], "step": when[int(k)][2], "empty": when[int(k)][3], "words": [arrow(y) for y in v]}
    m = re.search(r"第 1 种(\S+) #(\d+)（任务 (\d)），第 2 种(\S+) #(\d+)（任务 (\d)），第 3 种(\S+) #(\d+)（任务 (\d)），第 4 种(\S+) #(\d+)（任务 (\d)）", r).groups()
    first = {"开中层抽屉": "打开中层抽屉", "推盘子": "把盘子推到炉子前", "放奶酪": "把奶酪放进碗里", "开炉": "打开炉子"}
    then = re.search(r"乙二 别的前一句：开中层抽屉、推盘子、放奶酪以后接(\S+?)，开炉以后接(\S+?)，放到炉子，各", d).groups()
    before = {k + 1: {"instr": int(m[3 * k + 1]), "scene": int(m[3 * k + 2]), "say": [first[m[3 * k]], then[0] if k < 3 else f"{then[1]}，放到炉子"]} for k in range(4)}
    return {"goals": goals, "styles": styles, "talks": talks, "says": said_by(d), "before": before}


def numbers_of(text=None):
    """登记、设计里写死的几个数。"""
    d, r = _doc(text)
    f = lambda rule, where: int(one_of(rule, where).replace(",", ""))
    return {"most": f(r"都最多 ([\d,]+) 步", d), "tail": f(r"再停在原地留 (\d+) 步", d), "later": f(r"停 (\d+) 步以后：好了接着来", d), "answer": f(r"它问放哪儿，等 (\d+) 步答", d), "asks": f(r"人每说一次话，最多问 (\d+) 次", d), "says": f(r"最多问 \d+ 次、下 (\d+) 句", d), "window": f(r"先停满 (\d+) 步，稳不稳有数了再问", d),
            "every": f(r"第 0 步起每 (\d+) 步存一帧", r), "ago": f(r"至少 (\d+) 步以前最近存的一张", r), "pairs": f(r"最近 (\d+) 对，不放图", r), "hz": f(r"折成 L = ⌈(\d+) × 秒⌉ 步", d), "calls": f(r"叫满 ([\d,]+) 次", d), "usd": f(r"估到 (\d+) 美元，停下来报", d)}


def registered(text=None):
    """→ [{path, kind, goal, arm, look, instr, scene, episode, seed, start, words, say, talk, cut, L, src, old}]，不含连不上补的。"""
    B, (_, r) = books(text), _doc(text)
    small, G = lambda n: SCALE.get(n, n), B["goals"]
    f = lambda rule: re.search(rule, r).groups()
    out = []

    def add(path, kind, goal, arm, e, seed, start, k=None, **more):
        g = G[goal]
        words = None if k is None else list(B["styles"][goal][k])
        out.append({"path": path, "kind": kind, "goal": goal, "arm": arm, "look": arm != OFF, "instr": g["instr"], "scene": g["scene"], "episode": e, "seed": seed, "start": start, "words": words, "say": list(g["say"]), "talk": None, "cut": None, "L": None, "src": None, "old": None, **more})
    many, lots, hundred, base, by = f(r"main/steps/\{目标\}_\{支\}_ep000\.npz，([\d,]+)：G3 的 off、script 各 0～(\d+)；G1、G2、G4、G5、G6、G7 的 script 各 0～(\d+)；.*?种子 (\d+) \+ (\d+) × 目标号 \+ 编号")
    fifty = int(f(r"G8 的 new 0～(\d+)；")[0])
    lots, hundred, base, by = int(lots) + 1, int(hundred) + 1, int(base), int(by)
    style = lambda g, e: e % 4 if g == "G8" else e % 2 + 2 * (e // 50)
    arms = {"G1": (SCRIPT, NEW, OLD), "G2": (SCRIPT, NEW, OLD), "G3": (OFF, SCRIPT, NEW), "G4": (SCRIPT, NEW), "G5": (SCRIPT, NEW), "G6": (SCRIPT, NEW), "G7": (SCRIPT, NEW), "G8": (NEW,)}
    for g, W in arms.items():
        for w in W:
            for e in range(small(lots if g == "G3" and w != NEW else fifty + 1 if g == "G8" else hundred)):
                add(f"main/steps/{g}_{w}_ep{e:03d}.npz", "goal", g, w, e, base + by * int(g[1]) + e, e % 50, style(g, e) if w in (NEW, OLD) else None)
    n, base2, by2 = map(int, f(r"talk/steps/t\{第几种\}_\{目标\}_new_ep000\.npz，(\d+)：八种各 0～14。种子 (\d+) \+ (\d+) × 第几种 \+ 编号"))
    for k, x in B["talks"].items():
        for e in range(small(n // 8)):
            add(f"talk/steps/t{k}_{x['goal']}_new_ep{e:03d}.npz", "talk", x["goal"], NEW, e, base2 + by2 * k + e, e, e % 4, talk=k, cut=list(x["words"][e % 5]))
    for c, w in (("top_1", et.LOOK), ("drawer_8", et.LOOK), ("top_1", et.NOW)):
        for e in range(small(30)):
            out.append({"path": f"wire/jia/steps/{c}_{w}_ep{e:03d}.npz", "kind": "jia", "cell": c, "way": w, "look": w == et.LOOK, "episode": e, "old": f"{T_OLD}/steps/{c}_{w}_ep{e:03d}.npz", "src": None})
    for c in [x for x in et.st.r_stats.table()[0]["calm"] if x != "chain_2_1"]:
        for e in range(small(20)):
            out.append({"path": f"wire/yi/steps/{c}_look_ep{e:03d}.npz", "kind": "yi", "cell": c, "way": "off", "look": True, "episode": e, "old": f"{R_OLD}/steps/{c}_off_ep{e:03d}.npz", "src": None})
    base3, by3 = map(int, f(r"看肘开、关，种子 (\d+) \+ (\d+) × 第几种 \+ 编号"))
    for k, x in B["before"].items():
        for w in (OFF, SCRIPT):
            for e in range(small(20)):
                out.append({"path": f"wire/yi2/steps/b{k}_{w}_ep{e:03d}.npz", "kind": "yi2", "goal": f"b{k}", "arm": w, "look": w != OFF, "instr": x["instr"], "scene": x["scene"], "episode": e, "seed": base3 + by3 * k + e, "start": e, "words": None, "say": x["say"], "talk": None, "cut": None, "L": None, "src": None, "old": None})
    for w in (SCRIPT, FAKE):
        for g in ("G1", "G4"):
            for e in range(small(30)):
                add(f"wire/bing/steps/{g}_{w}_ep{e:03d}.npz", "bing", g, w, e, base + by * int(g[1]) + e, e, style(g, e) if w == FAKE else None, L=0 if w == FAKE else None)
    where = {x["path"]: x for x in out}
    paths = [f"talk/steps/t{k}_{x['goal']}_new_ep000.npz" for k, x in B["talks"].items()] + [f"main/steps/G8_new_ep{e:03d}.npz" for e in range(small(7))] + [f"main/steps/G{g}_new_ep{e:03d}.npz" for g in range(1, 8) for e in range(small(7))]
    return out + [dict(where[p], path="replay/" + p.replace("/steps/", "_"), src=p) for p in paths]


def speeds(text=None):
    """提速的四批：{哪一批: [{path, goal, arm, …}]}。"""
    (_, r), B = _doc(text), books(text)
    base = int(re.search(r"种子 (\d+) \+ i，i 从 0 到 39", r)[1])
    out = {}
    for half in "AB":
        for draw in ("draw", "none"):
            rows = []
            for i in range(40):
                arm, k = (SCRIPT, i) if i < 20 else (OLD, i - 20) if i < 30 else (FAKE, i - 30)
                if (k < (10 if arm == SCRIPT else 5)) == (half == "A"):
                    g = f"G{k % {SCRIPT: 4, OLD: 2, FAKE: 7}[arm] + 1}"
                    x = B["goals"][g]
                    rows.append({"path": f"speed/{half}/{draw}/steps/{g}_{arm}_ep{i:03d}.npz", "kind": "speed", "goal": g, "arm": arm, "look": True, "instr": x["instr"], "scene": x["scene"], "episode": i, "seed": base + i, "start": i, "words": None if arm == SCRIPT else list(B["styles"][g][i % 4]), "say": list(x["say"]), "talk": None, "cut": None, "L": {SCRIPT: None, OLD: 0, FAKE: 45}[arm], "src": None, "old": None})
            out[f"{half} {draw}"] = rows
    return out


# ======================================================================
# 状态机
# ======================================================================
IN_BOWL, UNSURE, FULL = "手可能还在碗里，先继续，或者取消", "手里可能有碗，说不准拿没拿稳，先继续，或者取消", "手里有碗，只能说放到哪儿，或者先继续、取消"
RUN_BOWL, RUN_MAYBE, RUN_SHAKY, RUN_FULL = "手可能还在碗里，先停，或者取消", "手里可能有碗，还没确认，等它拿稳，或者先停、取消", "还没拿稳，等一下再说，或者先停、取消", "手里有碗，只能说放到哪儿，或者先停、取消"
PAUSED_WORDS, LOCKED = "在暂停：先说继续、换成…，或者取消", "锁住了，只能重来"
STOPS = ("停", "停下", "停一下", "停住", "别动", "先别动", "等一下", "等等", "stop", "wait")
MARKS = " \t\r\n　，。！？；：、…—～·,.!?;:~\"'“”‘’（）()《》<>【】[]"
MOVING = (RULES.POLICY, RULES.MOVE, RULES.RESTED, RULES.LIFTED)     # 手在做事的几种；停住、停着等、没有活停住的不算
WORKING, STUCK_KINDS = "working", ("no_line", "bad_twice", "used_up", "same_twice", "locked")
LOCK_NOTE = " (the arm will stay locked until the person restarts)"
GRIP_NOTE = " (the arm will then check its grip and may stay locked until the person restarts; do not promise the person another try)"      # 新字，docs/gen2/upper_fix.md 第 3.9 节
STATES, ASKING = ("working", "waiting", "done", "cannot"), ("nothing", "place", "other")
Unknown = RULES.Unknown


def meant(text):
    """人说的一句：stop、cancel、go，别的都是 talk。重来、退出这台不推。"""
    x = text.strip(MARKS).lower()
    if x in ("重来", "退出"):
        raise Unknown("重来、退出不在一轮里推")
    return "stop" if x in STOPS else {"取消": "cancel", "继续": "go"}.get(x, "talk")


def flaw(raw, can):
    """→ (答复, 哪里不合格式)，两样里有一样是空。"""
    try:
        a = json.loads(raw)
    except (TypeError, ValueError):
        return None, "it is not valid JSON"
    keys = ("say", "state", "asks", "to_person")
    if type(a) is not dict or sorted(a) != sorted(keys) or any(type(a[k]) is not str for k in keys):
        return None, "it must be a JSON object with say, state, asks and to_person, all text"
    for wrong, what in ((a["state"] not in STATES or a["asks"] not in ASKING, "state or asks is not one of the allowed values"), (a["say"] not in ("", *can), "say is not in the list of what you can say now"),
                        ((a["say"] != "") != (a["state"] == WORKING), "say must be given when state is working, and must be empty otherwise"), ((a["asks"] != "nothing") != (a["state"] == "waiting"), "asks must name what you ask when state is waiting, and must be nothing otherwise"),
                        (a["state"] == "waiting" and not a["to_person"].strip(), "to_person must not be empty when state is waiting")):
        if wrong:
            return None, what
    return a, None


class TooMany(Unknown):
    """该问的次数比记录里问过的多。"""


class Saga(et.Tale):
    """plot：谁在说话。says：能说的 12 句。asks：记录里每次问的 (原话, 哪种错, L)，上层指挥的才有。
    停、继续、取消照 docs/gen2/upper_fix.md 第 3 节。new_words：问话的文字照新字核（第 3.8、3.9 节），不说就是旧字，U 的旧记录用。"""

    def __init__(self, rec, regions, plot, way, num, nums, says=(), asks=None, new_words=False):
        self.new_words, self.before, self.sent_ = new_words, [], None      # 开场以前排着的；定下了、还没确认接手的：(第几句, 哪种)
        self.void_all = self.closed_ = False                        # 说过取消，还没有新话；改了口还没办妥，旧活不放行
        self.hoped, self.missed_, self.open_, self.on_ = None, None, [], None      # 答了、等它生效的；没生效的；还没办妥的原话；停下时手上那件
        self.asked_back = False                                     # 上层最近一次答的是等人
        self.ghost = None                                           # 人先开了口、算成没生效的那一句：它的回执可能还在路上
        self.nums, self.says, self.replies = nums, list(says), None if asks is None else deque(asks)
        self.cancelled = self.probing = self.once = False           # 取消了，手上没活；取消以后还在查；取消过，还没接上新活
        self.later_, self.told_off, self.left_out = [], None, []    # 等着停满的继续、换；第一次取消报的；没取完的事
        self.queue_, self.early, self.keep, self.stuck_lock = deque(), None, None, False      # 排着的话；先记着的去处；说之前先记着的；传话那边知道锁住了
        self.whos, self.begun, self.steps_in, self.last_n = [], [], 0, -1      # 每句话是谁说的、第几步；真的下给中间层的；走完几步；刚走完的这一步是第几件
        # 上层那一层
        self.own, self.by_upper, self.answering, self.number, self.news, self.talked = set(), {"unpause": False, "switch": False}, False, 0, [], []
        self.want = self.owed = self.quiet = self.missed = False
        self.wrong = self.out = self.spent = self.stuck = None      # 上一次哪里不合格式；在外面的那次问；超时两次的；程序说了停在这儿的原因
        self.asked_, self.voice, self.halts, self.calls, self.said_, self.late_ = [], [], [], 0, 0, Counter()
        self.blocked = 0                                            # 上层说的，被挡下几句
        super().__init__(rec, regions, plot, RULES.places(), way, num)

    # ---------------- 走 ----------------
    def go(self):
        self.plot.x = self
        self.plot.open(self)
        s = 0
        while self.finish is None and s < self.T:
            s += 1
            self.one(s)
        self.steps = s
        if self.finish is not None:                                 # 收尾：最后一步也结清，没报完的全取走。这时才扔掉的动作，逐步记录已经收了，看不到，不算
            seen = len(self.dropped)
            self.boundary(s)
            del self.dropped[seen:]
            self.events += [*self.left_out, *self.queue]

    def leave_(self):
        self.pose, self.at, self.sure, self.watch, self.probing, self.once, self.good = None, None, False, False, False, False, deque(maxlen=RULES.WINDOW)

    def steady(self):
        return len(self.good) == RULES.WINDOW and all(self.good)

    def refuse(self, asked, which, why, words, s, voided=()):
        return self.event("refused", which, s, why=why, text=words, asked=asked, voided=list(voided))

    def hand_told(self):
        h = self.hand_
        return {"hand": "maybe" if h == "caught" else h, "caught": h == "caught" if h in ("maybe", "caught") else None}

    # ---------------- 停、继续、换、取消 ----------------
    def boundary(self, s):
        said, self.asked, self.later_ = [*self.later_, *self.asked], [], []
        kinds = [k for k, _ in said]
        if not kinds:
            return
        first = min(kinds, key=("cancel", "pause", "switch", "unpause").index)
        text, voided = [x for k, x in said if k == first][-1], [k for k in dict.fromkeys(kinds) if k != first or k == "switch" and kinds.count(k) > 1]
        if first == "cancel":
            self.drop_all(s, voided)
        elif first == "pause":
            self.halt(s, voided)
        elif not self.paused:
            self.queue.append(self.refuse(first, text, "no_work", "没有停着的活", s, voided))
        elif self.count < RULES.LEAST_STOP:
            self.later_ = said
        elif first == "switch":
            self.change(text, voided, s)
        else:
            self.go_on(s)

    def halt(self, s, voided):
        ph, already = self.phase(), self.paused
        if not already:
            if not self.cancelled:
                self.leave_()
            self.paused, self.cancelled, self.count, self.at = True, False, 0, s
            self.sure = self.hand_ == "caught" and self.secure(s)
            self.watch = self.sure and self.held and ph not in ("none", "wait")
            if ph != "wait" and self.pose is None:
                self.pose = self.P[s].copy(), self.Q[s].copy()
        self.queue.append(self.event("paused", self.doing(), s, doing=self.doing(), phase=ph, skill=None, **self.hand_told(), already=already, voided=voided))

    def go_on(self, s):
        ph = self.phase()
        if ph == "none":
            return self.queue.append(self.refuse("unpause", None, "no_work", "没有停着的活", s))
        if self.watch and not self.steady():
            self.watch = False
            return self.queue.append(self.lose(s))
        if ph == "act":
            self.drop(s)
            self.c = 0
        elif ph == "lift":
            self.lifting = 0
        self.back_to_work(s, self.doing(), None, [])

    def back_to_work(self, s, was, to, voided):
        super().resume(s, was, to)
        self.queue[-1]["info"]["voided"] = list(voided)
        self.leave_()

    def change(self, text, voided, s):
        h, place, no = self.hand_, text in PUT, None
        if h == "loose":
            no = "in_bowl", IN_BOWL
        elif h == "maybe":
            no = "hand_full", UNSURE
        elif h == "caught" and not place:
            no = "hand_full", FULL
        elif h == "caught" and not (self.held and self.sure and not self.lock and (self.firm() if self.phase() == "wait" else self.steady())):
            no = "hand_full", UNSURE
        if no is not None:
            return self.queue.append(self.refuse("switch", text, *no, s, voided))
        was = self.doing()
        r = self.give(text, s)
        self.back_to_work(s, was, text, voided)
        self.queue += [] if r is None else [r]

    def drop_all(self, s, voided):
        if self.once:                                               # 早就取消了：只回一句
            self.paused, self.cancelled, self.count = False, True, 0
            return self.queue.append(self.cancel_event(s, None, voided, True))
        ph, was, waiting = self.phase(), self.doing(), [] if self.pending is None else [self.pending]
        done = ph == "rest" or ph == "wait" and self.held or ph == "lift" and self.leaving
        work = {"finished": [self.text] if done else [], "undone": waiting if done or waiting else [] if ph == "none" else [self.text]}
        if not self.paused and not self.cancelled:
            self.leave_()
        self.pose = self.pose or (self.P[s].copy(), self.Q[s].copy())
        h = self.hand_
        self.picking = self.waiting = self.leaving = False
        self.mover, self.rest, self.pending, self.lifting = None, 0, None, None
        self.stop(s, 1.0 if h in ("maybe", "caught") else -1.0)
        if h in ("maybe", "loose") and not self.lock:
            self.lock = {"why": "not_clear" if h == "loose" else "maybe_held", "rise": None}
        self.probing = h == "caught" and not self.lock
        self.paused, self.cancelled, self.count, self.watch, self.once = False, True, 0, False, True
        self.good.clear()
        self.told_off = was, {**work, **self.hand_told()}
        self.queue.append(self.cancel_event(s, None, voided))

    def cancel_event(self, s, secure, voided=(), already=False):
        was, info = self.told_off
        return self.event("cancelled", was, s, **info, locked=bool(self.lock), why=self.lock["why"] if self.lock else None, secure=secure, already=already, voided=list(voided))

    def lose(self, s):
        lock = self.lock
        out = super().lose(s)
        self.lock = lock or self.lock
        return out

    def outside(self, s):
        self.write_down(0)
        if self.hand_ != "caught" or self.lock:
            return None
        self.good.append(self.secure(s))
        if self.probing and len(self.good) == RULES.WINDOW:
            self.probing = False
            if all(self.good):
                self.held = True
                return self.cancel_event(s, True)
            return self.lose(s)
        if self.watch and len(self.good) == RULES.WINDOW and not any(self.good):
            self.watch = False
            return self.lose(s)
        return None

    # ---------------- 下达 ----------------
    def give(self, text, s):
        """往执行器里说一句 → 当场的回话。"""
        self.begun.append([s, text])
        if self.lock:
            return self.event("handback", self.text, s, self.i, **self.lock, dropped=text)
        if self.rest or self.lifting is not None:
            self.pending = text
        elif self.waiting and not (self.held and self.firm()):
            return self.unsure(s, "last" if self.held else "first")
        else:
            self.begin(text, s)
        return None

    def instruct(self, text, s):
        h, place = self.hand_, text in PUT
        if self.paused:
            return self.refuse("instruct", text, "paused", "在暂停：先继续、换，或者取消", s)
        if self.cancelled and h == "caught" and not self.lock:
            if not place or self.probing or not self.steady():
                return self.refuse("instruct", text, "hand_full", UNSURE if place else FULL, s)
        elif not self.cancelled and not self.lock and not self.rest and self.lifting is None and h in ("maybe", "caught", "loose"):
            no = ("in_bowl", RUN_BOWL) if h == "loose" else ("hand_full", RUN_MAYBE) if h == "maybe" else ("hand_full", RUN_FULL) if not place else ("hand_full", RUN_SHAKY) if not (self.held and (self.firm() if self.waiting else self.secure(s))) else None
            if no is not None:
                return self.refuse("instruct", text, *no, s)
        r = self.give(text, s)
        if self.cancelled and not self.lock:
            self.cancelled = False
            self.leave_()
        return r

    # ---------------- 一步 ----------------
    def one(self, s):
        self.plot.words(self, s, "act", 0)
        self.boundary(s - 1)
        ph, off = self.phase(), self.cancelled or self.n < 0
        own = off or self.paused and ph != "wait"
        row = {"who": RULES.OUTSIDE if self.paused else RULES.STILL, "mine": self.i > 0, "chunk": 0, "index": 0, "stage": self.n, "hold": 0, "phase": -1, "instr": -1, "sampled": False, "lift": 0, "pause": self.count + 1 if self.paused else -1 if self.cancelled else 0}
        grip, cmd, p, q = 0.0, None, self.P[s - 1], self.Q[s - 1]
        if own:
            self.pose = self.pose or (p.copy(), q.copy())
            cmd = RULES.pull(*self.pose, 0.0, p, q)
        elif ph == "act":
            row |= {"who": RULES.POLICY, "mine": True, "instr": WIDE.index(self.text), "sampled": self.left == 0}
            if self.left == 0:
                self.k, self.left = self.k + 1, RULES.CHUNK
                self.samples.append((s, self.n))
                if self.i == 0:
                    self.opens[s] = self.say_, self.held
                    self.marks[self.n] = {"n": self.n, "text": self.text, "from": s, "low": None, "held": self.held, "took": 0, "near": None, "shut": None, "open": None, "lift": None, "let": None}
                    if self.say_ in self.things:
                        self.marks[self.n]["low"] = float(self.things[self.say_][s - 1][2])
                        self.near(s - 1)
            row |= {"chunk": self.k, "index": RULES.CHUNK - self.left}
            self.left -= 1
            if self.k >= len(self.rec["follow_chunks"]):
                raise Unknown("采样的次数比记录的多")
            grip = float(self.rec["follow_chunks"][self.k][row["index"]][6])
        elif ph == "reposition":
            row |= {"who": RULES.MOVE, "phase": self.mover.i, "instr": WIDE.index(self.text)}
            grip, cmd = -1.0, RULES.pull(*self.mover.goals[self.mover.i], -1.0, p, q)
        else:
            p0, q0, grip = self.anchor
            row |= {"who": {"wait": RULES.WAITED, "rest": RULES.RESTED, "lift": RULES.LIFTED, "none": RULES.INSIDE}[ph], "hold": int(grip), "lift": self.lifting + 1 if ph == "lift" else 0}
            cmd = RULES.pull(p0, q0, grip, p, q)
        self.cmds.append(cmd)
        self.plot.words(self, s, "late", 0)
        if not own:
            self.gripped(grip)
        here = self.n
        ev = self.outside(s) if own else self.inside(s, ph, grip)
        self.count += self.paused
        out, self.queue, self.left_out = ([] if ev is None else [ev]) + self.left_out + self.queue, [], []
        self.noted(s, here, row["who"], grip)
        self.steps_in, self.last_n, self.nth = s, here, 0
        for e in out:
            self.heard_before(e, s)
            cmd = self.reply(e, s)
            self.plot.event(self, e, s)
            self.issue(cmd, s)
        self.plot.words(self, s, "tick", 0)
        self.finish = self.plot.tick(self, s)
        if self.finish is None:
            self.issue(self.relay(s), s)
        elif self.finish is False:                                  # 在收尾：什么都不说，接着走
            self.finish = None
        else:
            self.commands.append({"step": s, "kind": "finish", "instruction": None, "mode": "new", "reason": self.finish})
        row |= {"hand": HANDS.index(self.hand_), "count": 0 if own or row["hold"] else self.c, "phase": max(row["phase"], -1)}      # 离开的两段，旧的那一列记 −1
        for c, v in row.items():
            self.rows[c].append(v)

    def gripped(self, grip):
        """看实发的爪子命令，手的状态怎么变。"""
        put = self.text in PUT
        if grip > 0:
            if self.text == PICK and self.f is None or put and self.hand_ in ("empty", "unknown"):
                self.hand_ = "maybe"
            elif not put and self.hand_ == "empty":
                self.hand_ = "unknown"
        elif grip < 0 and self.hand_ in ("maybe", "caught") and (put or self.carry):
            self.hand_, self.carry = "loose", False

    def acted(self, s, grip):
        """策略发的一步走完：谓词看这次自己记的 11 列。"""
        self.i += 1
        self.stall = (self.stall + [s])[-(RULES.STALL_N + 1):]
        self.c = self.c + 1 if not self.picking and self.rec["upper_pred"][s][COLUMN[self.say_]] else 0
        most = RULES.MOST["pick" if self.picking else "put" if self.text in PUT else "other"]
        kind = "done" if self.c >= RULES.TEN else "timeout" if self.i >= most else "stalled" if self.stuck_() else None
        if kind == "stalled":
            self.stall = [s]
        if self.picking:
            if grip > 0 and float(self.bowl[s]) - self.z0 > RULES.LIFT:
                self.f, self.picking, self.waiting, self.hand_ = s, False, True, "caught"
                self.stop(s, 1.0)
                return None
            if kind == "timeout":
                self.picking = False
                self.stop(s, 1.0)
                return self.event("handback", self.text, s, self.i, why="not_picked")
        elif kind == "timeout":
            self.stop(s, 1.0)
            return self.event("handback", self.text, s, self.i, why="timeout", which=[self.text])
        elif kind == "done":
            self.stop(s, -1.0)
            self.held, self.rest = False, RULES.REST if self.text in PUT else 0
            if self.text in PUT or self.hand_ in ("maybe", "caught"):
                self.hand_, self.carry = "loose", False
        return None if kind is None else {**self.event(kind, self.say_, s, self.i), "info": None}

    stuck_ = RULES.Story.stuck                                      # 停滞照旧；名字让给上层那一层

    # ---------------- 传话 ----------------
    def issue(self, cmd, s):
        """说出去的一句：停的那几种转给外面那层，下指令的当场有回话的接着交给传话那边。"""
        while cmd is not None:
            kind, text = cmd
            self.commands.append({"step": s, "kind": kind, "instruction": text, "mode": "new", "reason": ""})
            if kind != "instruct":
                self.asked.append((kind, text))
                return
            e = self.instruct(text, s)
            if e is None:
                return
            self.heard_before(e, s)
            cmd = self.reply(e, s)
            self.plot.event(self, e, s)

    def heard_before(self, e, s):
        """一件事送到传话那边以前，人还能插一句。"""
        self.plot.words(self, s, "event", self.nth)
        self.nth += 1
        self.events.append(e)

    nth = 0

    def hear(self, text, who):
        self.heard.append(text)
        self.whos.append((who, self.steps_in if self.opened else None))
        return len(self.heard) - 1

    opened = False

    def tell(self, kind, text, word=None):
        self.told.append((self.tick_, kind, text, word))
        if self.replies is not None:
            if word is not None:
                self.about(word, kind in ("ok", "early"), text, kind == "void")
            self.upper_told(kind, text, word)

    def about(self, word, good, text, void=False):
        """回的是第几句：接了，还是没成。"""
        if self.sent_ == (word, "instruct"):
            self.sent_ = None
        h, g = self.hoped, self.ghost
        if h is None and g is not None and g["kind"] == "whole" and word in g["parts"] and not void:      # 晚到的：接了的那半句不再说它没生效，没接的改成真的原因
            if good:
                g["parts"].pop(word)
                self.missed_ = ("，".join(g["parts"].values()), self.missed_[1]) if g["parts"] else None
            elif self.missed_ is not None:
                self.missed_ = self.missed_[0], text
            return
        if h is None or h["kind"] != "whole" or word not in h["parts"]:      # 继续、换成看中间层报的事，不看这一句
            return
        if not good:
            self.fell(text)
            return
        h["parts"].pop(word)
        if not h["parts"]:
            self.done_with()

    def done_with(self):
        """上层那一句真的生效了。"""
        self.hoped, self.closed_, self.open_ = None, False, []

    def fell(self, why):
        h = self.hoped
        if h is not None:
            rest = h["parts"] if h["kind"] == "whole" else {}
            self.missed_, self.hoped, self.ghost = ("，".join(rest.values()) if rest else h["say"], why), None, h

    def came_late(self, i, right, text):
        """继续、换成的回执晚到：回的正是那一句才算。办成了，不再说它没生效；没办成，原因照中间层的原话。"""
        g = self.ghost
        if self.hoped is None and self.missed_ is not None and g is not None and g["kind"] != "whole" and i in g["parts"]:
            self.missed_, self.ghost = None if right(g) else (self.missed_[0], text), None

    def wipe(self):
        """人或者上层说了取消。"""
        self.void_all, self.closed_, self.owed, self.want, self.missed = True, False, False, False, False
        self.hoped, self.missed_, self.ghost, self.open_ = None, None, None, []

    def void(self, words=True):
        for i, _, x in list(self.queue_) if words else ():
            self.tell("void", f"作废：{x}", i)
        if words:
            self.queue_.clear()
        if self.early is not None:
            self.tell("void", f"作废：先记着的“{self.early[1]}”", self.early[0])
        self.early = self.keep = None

    def press(self, i, kind):
        self.void()
        if kind == "cancel":
            if self.word is not None:
                self.tell("void", "刚说的那句也取消了", self.word)
            self.word = self.note = None
            self.r = {"card": None, "picking": False, "asked": False}
            self.snap = None if self.snap is None else dict(self.r)
        self.pend.add(kind)
        self.tell("pressed", "好，这就" + ("停" if kind == "stop" else "取消"), i)
        self.asked.append(("pause" if kind == "stop" else "cancel", None))

    def settle(self, s):
        """上一步说的那句没有被拒。"""
        if self.word is None or self.used >= s:
            return
        if self.keep is not None and self.early is None and self.keep[0] != self.word:
            self.tell("void", f"作废：先记着的“{self.keep[1]}”", self.keep[0])
        self.tell("ok", self.note or "好", self.word)
        self.snap = self.word = self.note = self.keep = None

    def relay(self, s):
        """一步处理一句 → 命令。"""
        self.tick_ = s
        self.settle(s)
        if self.pend or self.used == s:
            return None
        if self.early is not None and self.r["asked"] and not self.rp:
            return self.auto()
        return self.do(self.queue_.popleft()) if self.queue_ else None

    def auto(self):
        (i, x), self.early = self.early, None
        return self.do((i, "say", x))

    def do(self, item):
        i, kind, x = item
        if kind in ("go", "swap"):
            self.by_upper[{"go": "unpause", "swap": "switch"}[kind]] = i in self.own
            self.sent_ = i, {"go": "unpause", "swap": "switch"}[kind]
        if kind == "go":
            self.tell("sent", "好，继续" if self.rp else "继续", i)
            return "unpause", None
        if kind == "swap":
            self.tell("sent", f"换成{x}", i)
            return "switch", WHOLE[x]
        if self.rp:
            self.tell("no", f"不接“{x}”：{PAUSED_WORDS}", i)
            return None
        if WHOLE[x] in PUT and self.r["picking"] and not self.r["asked"]:
            if self.early is not None:
                self.tell("void", f"作废：先记着的“{self.early[1]}”", self.early[0])
            self.early = i, x
            self.tell("early", f"先记着“{x}”，拿稳了再放", i)
            return None
        self.snap, self.keep, self.early = dict(self.r), self.early, None
        self.r, self.word, self.note, self.used = {"card": None, "picking": x == PICK, "asked": False}, i, f"好，{x}", self.tick_
        self.sent_ = i, "instruct"
        return "instruct", WHOLE[x]

    def reply(self, e, s):
        """一件事 → 念给人听的；要接着自动放的，给出那一句。"""
        self.tick_, kind, info = max(self.tick_, s), e["kind"], e["info"] or {}
        name = lambda t: SHORT.get(t, str(t))
        fresh = {"card": None, "picking": False, "asked": False}
        pressed = lambda: {{"pause": "stop", "cancel": "cancel"}[k] for k, _ in self.asked if k in ("pause", "cancel")}
        if kind == "picked":
            if self.ask() and self.early is not None and self.used != self.tick_:
                return self.auto()
        elif kind == "paused":
            self.rp, self.on_ = True, e["instruction"]
            self.sent_ = self.sent_ if self.sent_ and self.sent_[1] == "instruct" else None
            self.tell("paused", "已经停着" if info["already"] else "停住了")
            self.pend = pressed()
        elif kind == "unpaused":
            self.rp, to = False, info["switched"]
            went, before = self.sent_[0] if self.sent_ and self.sent_[1] != "instruct" else None, len(self.told)
            self.sent_ = self.sent_ if self.sent_ and self.sent_[1] == "instruct" else None
            mine = self.hoped is not None and self.hoped["kind"] != "whole"
            right = mine and (self.hoped["kind"], self.hoped["to"]) == (("go", None) if to is None else ("swap", to))
            if right:
                self.done_with()
            if to is None:
                self.tell("resumed", f"接着做：{name(e['instruction'])}")
                if self.r["asked"]:
                    self.ask()
            else:
                self.void(words=False)
                self.r = {**fresh, "picking": to == PICK}
                self.tell("switched", f"换成“{name(to)}”了")
            if not mine and self.ghost is not None:                 # 人先开了口，这时才到
                self.came_late(went, lambda g: (g["kind"], g["to"]) == (("go", None) if to is None else ("swap", to)), next(x[2] for x in self.told[before:] if x[1] in ("resumed", "switched")))
            if mine and not right:                                  # 换到了别的一件：这一句没成
                self.fell(next(x[2] for x in reversed(self.told) if x[1] in ("resumed", "switched")))
        elif kind == "cancelled":
            if info["secure"]:
                self.tell("secure", "碗还拿得稳。接下来只能说放到哪儿")
                return None
            self.r, self.snap, self.early, self.keep, self.rp, self.placed = dict(fresh), None, None, None, False, False
            self.sent_ = self.sent_ if self.sent_ and self.sent_[1] == "instruct" else None
            self.stuck_lock = self.stuck_lock or info["locked"]
            some = lambda xs: "、".join(map(name, xs)) or "没有"
            self.tell("cancelled", ("早就取消了" if info["already"] else f"取消了。做完的：{some(info['finished'])}；没做的：{some(info['undone'])}") + (f"。{LOCKED}" if self.stuck_lock else ""))
            self.pend = pressed()
        elif kind == "refused":
            why, self.answering = info["why"], self.by_upper.get(info["asked"], False)      # 回的是哪一句继续、换，照说的时候是谁说的算
            at = len(self.told)
            if info["asked"] == "unpause":
                if self.stuck_lock:
                    self.tell("locked", LOCKED)
                elif self.rp and why == "no_work":
                    self.tell("hint", "手上没有活，要做新的先说取消")
                else:
                    self.tell("no", "没有停着的活，不用继续" if why == "no_work" else info["text"])
            elif info["asked"] == "switch":
                self.tell("no", "没换成：" + (info["text"] if why != "no_work" else "手上没有活，要做新的先说取消" if self.rp else "没有停着，先说停"))
            else:
                i, self.word, self.note = self.word, None, None
                if self.snap is not None:
                    self.r, self.early, self.snap, self.keep = self.snap, self.keep, None, None
                self.tell("no", f"不接：{info['text']}", i)
            if info["asked"] != "instruct":
                self.came_late(self.sent_[0] if self.sent_ and self.sent_[1] != "instruct" else None, lambda g: False, self.told[at][2])
                self.sent_ = self.sent_ if self.sent_ and self.sent_[1] == "instruct" else None
                if self.answering and self.hoped is not None and self.hoped["kind"] != "whole":
                    self.fell(self.told[at][2])
            self.answering = False
        elif kind == "done":
            self.void(words=False)
            self.r, self.placed = dict(fresh), e["instruction"] in PUT
            self.tell("done", "放好了，等手退开" if self.placed else f"做完了：{name(e['instruction'])}")
        elif kind == "reposition":
            self.tell("moved", f"到位了，开始：{name(e['instruction'])}")
        elif kind == "clear":
            was, self.placed = self.placed, False
            self.tell("clear", "手退开了" if was else "放好了，手也退开了")
        elif kind == "handback":
            why, which, i = info["why"], (info.get("which") or [e["instruction"]])[0], self.word
            if why in ("timeout", "not_picked"):
                self.late_[which] += 1
                self.spent = which if self.late_[which] >= 2 else self.spent
            self.word = self.note = self.snap = self.keep = None
            self.void(words=False)
            self.r, self.placed, before = dict(fresh), False, self.stuck_lock
            self.stuck_lock = before or why in ("not_clear", "maybe_held") or info.get("window") == "paused"
            if info.get("dropped") is not None and before:
                self.tell("locked", LOCKED, i)
            elif why == "timeout":
                self.tell("handback", f"超时，没做成：{name(which)}。" + ("碗还拿稳着的话，可以再说一次放到哪儿；不然就取消，或者重来" if which in PUT else "可以说别的"), i)
            else:
                self.tell("handback", {"not_picked": "没拿起来", "not_clear": "手没有退开"}.get(why, "没拿稳") + "。" + (LOCKED if self.stuck_lock else "可以取消，或者重来"), i)
        return None

    def ask(self):
        """拿稳了，问放哪儿 → 真的问出口没有。"""
        if "cancel" in self.pend:
            return False
        self.r |= {"picking": False, "asked": True}
        if self.rp or self.pend:
            self.tell("ask_later", "拿稳了。继续以后再问放到哪儿")
            return False
        self.tell("ask", "放到哪儿？（炉子、柜顶、盘子）")
        return True

    # ---------------- 上层那一层 ----------------
    def upper_told(self, kind, text, word):
        self.news.append(("下", text))
        mine = self.answering if word is None else word in self.own
        refused = kind in ("no", "unknown", "whole", "hint", "stale", "locked")
        self.blocked += mine and refused
        waits = kind == "ask" and self.early is not None or kind == "done" and self.placed      # 去处先说好了；等手退开
        if not waits and (kind in ("done", "clear", "ask", "handback") or self.owed and kind in ("cancelled", "secure") or mine and refused):
            self.number += 1
            hushed = self.quiet or self.void_all
            self.missed, self.want = self.missed or hushed, self.want or not hushed
        if self.stuck_lock or self.spent is not None:
            self.want = False
            self.notice("locked" if self.stuck_lock else "same_twice")

    def notice(self, kind):
        if self.stuck != kind:
            self.stuck = kind
            self.voice.append((self.tick_, "程序", kind, None))

    def person(self, text):
        """人说的一句。还没开场的排着，当场要回的先回。"""
        kind, i = meant(text), self.hear(text, "人")
        if self.opened:
            return self.turn_to(i, kind, text, True)
        todo = [k for _, k, _ in self.before]
        todo = "talk" in todo[len(todo) - todo[::-1].index("cancel") if "cancel" in todo else 0:]      # 最后一次取消以后，还排着要做的
        if kind in ("stop", "cancel"):
            if todo:
                self.voice.append((self.tick_, "程序", "not_yet", None))
            else:
                self.told.append((self.tick_, "nothing", "这会儿没有在做的，不用" + ("停" if kind == "stop" else "取消"), i))
        self.before.append((i, kind, text))

    def open_up(self):
        """开场：排着的从头算一遍，问，说头一句。"""
        self.opened = True
        for one in self.before:
            self.turn_to(*one, False)
        self.turn(0)
        if self.queue_ and not self.pend:
            self.issue(self.do(self.queue_.popleft()), 0)

    def turn_to(self, i, kind, text, live):
        """轮到人说的一句。live：不是开场时从头算的。"""
        self.calls = self.said_ = 0
        self.late_, self.spent, self.stuck = Counter(), None, None
        asked_for = kind
        if kind == "go" and not self.stuck_lock and not self.void_all:
            if self.hoped is not None or self.out is not None and self.out["row"]["number"] == self.number:      # 正在问、正等生效：只记下
                self.news.append(("人", text))
                return
            if self.closed_:
                self.voice.append((self.tick_, "程序", "ask_first", None))
            if self.closed_ or self.asked_back or self.phase() == "none" and self.sent_ is None:
                kind = "talk"
        self.number += 1
        if kind == "talk":
            self.fell("the person spoke first")
            self.news.append(("人", text))
            self.open_ += [text] if asked_for == "talk" else []
            self.want = self.owed = self.closed_ = True
            self.quiet = self.missed = self.void_all = False
            self.void()
            self.hold(i)
            if self.stuck_lock:
                self.want = False
                self.notice("locked")
        elif kind == "go":
            if self.stuck_lock:
                self.notice("locked")
            elif self.void_all:
                self.tell("no", "没有停着的活，不用继续", i)
            else:
                self.want, self.quiet, self.missed = self.want or self.missed, False, False
                self.queue_.append((i, "go", "继续"))
        else:
            self.quiet, self.want = True, False
            if kind == "stop":
                self.fell("the person stopped it first")
            else:
                self.wipe()
            if live:
                self.press(i, kind)
            elif kind == "cancel":
                self.news = []

    def waiting_to(self):
        """停着，还记着继续、换。"""
        return self.paused and (bool(self.later_) or any(k in ("unpause", "switch") for k, _ in self.asked))

    def hold(self, i=None):
        running = not self.paused and not self.cancelled and self.phase() != "none"
        if "stop" not in self.pend and (running or self.waiting_to() or self.sent_ is not None):
            self.pend.add("stop")
            self.halts.append((i, self.tick_))
            self.asked.append(("pause", None))

    def allowed(self, s):
        """设计 3.3 那张表，照表里的行另写。"""
        h, ph = self.hand_, self.phase()
        free, good = h in ("empty", "unknown"), h == "caught" and self.held
        places, single = ["放到炉子", "放到柜顶", "放到盘子"], [x for x in self.says if "，" not in x]
        last = self.firm() if ph == "wait" else self.steady()
        if self.lock:
            return []
        if self.paused and ph == "none":
            return [*("换成" + x for x in single), "取消"] if free else ["取消"]
        if self.paused:
            return ["继续", "取消", *("换成" + x for x in (single if free else places if good and self.sure and last else []))]
        if self.cancelled:
            return list(self.says) if free else places if good and last and not self.probing else []
        if ph in ("act", "reposition", "rest", "lift"):
            return []
        if ph == "wait":
            return [*(places if good and last else []), "取消"]
        return list(self.says) if free else [*(places if good and self.secure(s) else []), "取消"]

    def ready(self, s):
        """这一步该不该问 → 能说的，或者空。"""
        ph = self.phase()
        if not self.want or self.void_all or self.out is not None or self.pend or self.queue_ or self.waiting_to():
            return None
        if not self.paused and not self.cancelled and ph in ("act", "reposition", "rest", "lift"):
            self.want = self.owed
            return None
        if self.paused and self.hand_ == "caught" and ph not in ("wait", "none") and self.count < self.nums["window"]:
            return None
        can = self.allowed(s)
        if not can or self.calls >= self.nums["asks"]:
            self.want = False
            if can:
                self.notice("used_up")
            return None
        return can

    def turn(self, s):
        self.tick_ = max(self.tick_, s)
        self.arrive(s)
        if self.owed:
            self.hold()
        can = self.ready(s)
        if can is None:
            return
        self.calls += 1
        if not self.replies:
            raise TooMany("该问的次数比记录的多")
        raw, error, L = self.replies.popleft()
        n, gap = self.nums, self.nums["every"]
        older = [(s - n["ago"]) // gap * gap] if s >= n["ago"] else []
        frames = [*older, s]
        locks = self.hand_ in ("maybe", "loose")
        note = LOCK_NOTE if locks else GRIP_NOTE if self.new_words and can == ["取消"] and self.hand_ == "caught" else ""
        text = "\n".join([*([f"Your previous answer was not valid: {self.wrong}. Answer again."] if self.wrong else []), "What has happened since your last answer:", *(self.again_(s) if self.new_words else ()), *(("The person said: " if w == "人" else "The lower layer reported: ") + x for w, x in self.news), "You can say now:", *(x + (note if x == "取消" else "") for x in can), f"Images: {len(frames)}, oldest first; the last one is now."])
        row = {"no": len(self.asked_), "number": self.number, "step": s, "can": can, "locks": locks, "seen": len(self.news), "text": text, "history": min(len(self.talked), n["pairs"]), "frames": frames, "raw": raw, "error": error, "fate": None, "why": None, "at": None, "answer": None}
        self.asked_.append(row)
        self.out = {"due": s + (L or 0), "row": row, "known": L is not None}
        self.arrive(s)

    def again_(self, s):
        """重问的时候多写的几句（第 3.8 节）。"""
        now = {x for w, x in self.news if w == "人"}
        out = ["Not settled yet. The person said: " + x for x in self.open_ if x not in now]
        if self.missed_ is not None:
            what, why = self.missed_
            busy = self.paused and self.phase() != "none" and self.on_
            out.append(f"Your last answer, {what}, did not take effect ({why})." + (f" The arm is still on: {SHORT.get(self.on_, self.on_)}." if busy else ""))
        return out

    def arrive(self, s):
        """答复到了没有；到了收不收。"""
        o = self.out
        if o is None or not o["known"] or s < o["due"]:
            return
        self.out, row = None, o["row"]
        row["at"] = s
        fate = lambda what, why=None: row.update(fate=what, why=why)
        if row["number"] != self.number:
            return fate("dropped", "number")
        if self.pend:
            return fate("dropped", "press")
        if row["error"] is not None:
            self.want = False
            self.notice("no_line")
            return fate("failed", row["error"])
        a, wrong = flaw(row["raw"], row["can"])
        if wrong is not None:
            if self.wrong is not None:
                self.want, self.wrong = False, None
                self.notice("bad_twice")
            else:
                self.wrong = wrong
            return fate("invalid", wrong)
        if a["say"] and a["say"] not in self.allowed(s):
            return fate("dropped", "cannot_now")
        fate("taken")
        row["answer"] = a
        del self.news[:row["seen"]]
        self.talked.append(row["no"])
        self.want = self.owed = False
        self.wrong = self.missed_ = self.ghost = None
        self.asked_back = a["state"] == "waiting"
        self.open_ = self.open_ if a["say"] else []
        if a["to_person"].strip():
            self.voice.append((self.tick_, "上层", a["state"], a["to_person"]))
        if a["say"]:
            if self.said_ >= self.nums["says"]:
                self.notice("used_up")
                return fate("used_up")
            self.said_ += 1
            parts = {}
            for x in a["say"].split("，"):
                i = self.hear(x, "上层")
                self.own.add(i)
                parts[i] = x
                if x == "取消":
                    self.wipe()
                    self.press(i, "cancel")
                else:
                    self.queue_.append((i, "go", x) if x == "继续" else (i, "swap", x[2:]) if x.startswith("换成") else (i, "say", x))
            if a["say"] != "取消":
                kind = "go" if a["say"] == "继续" else "swap" if a["say"].startswith("换成") else "whole"
                self.hoped = {"say": a["say"], "kind": kind, "to": WHOLE[a["say"][2:]] if kind == "swap" else None, "parts": parts}
        self.plot.taken(self, a, s)

    def alone(self):
        """谁也不会再叫它了。"""
        busy = not self.paused and not self.cancelled and self.phase() != "none" or self.waiting_to() or self.probing
        return not (busy or self.want or self.out is not None or self.queue_ or self.pend or self.word is not None or self.early is not None)

    def quit_all(self):
        """结束了：没轮到的、先记着的、外面的问题都不要了。"""
        self.queue_.clear()
        self.early = None
        if self.replies is not None:
            self.want = self.owed = False
            if self.out is not None:
                self.out["row"].update(fate="dropped", why="over")
                self.out = None


# ======================================================================
# 谁在说话
# ======================================================================
class Closes:
    """收尾：over 为什么、第几步结束的；still 从第几步起停在原地。"""
    over = still = None

    def end(self, x, why, s):
        if self.over is None:
            self.over = {"why": why, "step": s}
            x.quit_all()

    def closing(self, x, s):
        """→ 不在收尾：None；在收尾：False；该结束了：为什么。"""
        if self.over is None and s >= x.nums["most"]:
            self.end(x, "cap", s)
        if self.over is None:
            return None
        x.tick_ = s
        x.settle(s)
        running = not x.paused and not x.cancelled
        if self.still is None and not (running and x.phase() in ("rest", "lift")):
            if running or x.waiting_to():
                x.asked.append(("pause", None))
            self.still = s
        return self.over["why"] if self.still is not None and s >= self.still + x.nums["tail"] else False

    def words(self, x, s, where, j):
        """合成检查里人在一步的前、中、后插话用。"""

    def taken(self, x, a, s):
        pass


class Reads(Closes):
    """照剧本。"""
    pressed = f = None

    def __init__(self, line):
        self.left, self.cue = list(line["say"]), None

    def say(self, x):
        for one in self.left.pop(0).split("，"):
            x.queue_.append((x.hear(one, "人"), "say", one))

    def open(self, x):
        self.say(x)
        x.opened = True
        x.issue(x.do(x.queue_.popleft()), 0)

    def event(self, x, e, s):
        kind = e["kind"]
        if kind in ("handback", "refused"):
            self.end(x, f"{kind}:{e['info'].get('why')}", s)
        elif kind == "done" and not self.left:
            self.end(x, "script", s)
        elif kind == "done" and not x.placed or kind == "clear":
            self.cue = s

    def tick(self, x, s):
        c = self.closing(x, s)
        if c is None and self.cue == s and self.left:
            self.say(x)
        return c


class Runs(Closes):
    """上层指挥，人照登记的规矩插话。line：清单里的一局；book：那一种插话。"""
    pressed = f = None

    def __init__(self, line, book=None):
        self.line, self.book, self.spoken, self.due = line, book, [], {}

    def open(self, x):
        x.opened = False
        x.person(self.line["words"][0])
        x.open_up()

    def event(self, x, e, s):
        pass

    def did(self, what):
        return any(v["what"] == what for v in self.spoken)

    def speak(self, x, s, what, text):
        self.spoken.append({"what": what, "step": s})
        x.person(text)

    def tick(self, x, s):
        c = self.closing(x, s)
        if c is not None:
            return c
        x.tick_ = max(x.tick_, s)
        for what in [k for k, v in self.due.items() if s >= v]:
            del self.due[what]
            self.speak(x, s, what, self.line["cut"][1] if what == "second" else self.line["words"][1])
        b, m = self.book, x.marks.get(x.last_n)
        if b is not None and b["when"] != "done" and not self.did("cut") and m is not None and m["text"] == b["when"] and m["took"] == b["step"] and (not b["empty"] or x.hand_ == "empty"):
            self.speak(x, s, "cut", self.line["cut"][0])
            if self.line["cut"][1] is not None:
                self.due["second"] = s + x.nums["later"]
        x.turn(s)
        if x.stuck is not None:
            self.end(x, x.stuck, s)
        elif x.alone() and not self.due:
            self.end(x, "nobody", s)
        return self.closing(x, s)

    def taken(self, x, a, s):
        if self.over is not None:
            return
        if self.book is not None and self.book["when"] == "done" and a["state"] == "done" and not self.did("cut"):
            return self.speak(x, s, "cut", self.line["cut"][0])
        if self.line["words"][1] is not None and a["asks"] == "place" and x.held and x.hand_ == "caught" and not self.did("answer"):
            self.due["answer"] = s + x.nums["answer"]
        if a["state"] != WORKING and not self.due:
            self.end(x, a["state"], s)


# ======================================================================
# 核对：每条问题 = (哪一条, 说明)，说明里不带数值
# ======================================================================
NEW_COLS = (*et.NEW, "upper_pred")
SKIP_META = {"git_commit", "git_dirty", "pid", "seconds", "path", "src", "kind", "arm", "clock", "batch", "file", "scene_name", "till", "draw", "part", "began"}      # 提交号、进程号、用时、清单里本来就不同的几样不比
PROMPT_ROWS = {"拿起碗": "pick up the bowl"}


def prompt(text=None):
    """设计附录甲的提示词，{commands} 照登记填：每行“短句 = 英文整句”，次序照设计 3.1。"""
    d, _ = _doc(text)
    a = d[d.index("## 附录甲"):]
    a = a[a.index("```\n") + 4:]
    row = lambda x: PROMPT_ROWS.get(x) or (f"pick up the bowl, then {WHOLE['放到' + x.split('放到')[1]]}" if x.startswith("拿起碗，") else WHOLE[x])
    return a[:a.index("\n```")].replace("{commands}", "\n".join(f"{x} = {row(x)}" for x in said_by(d)))


def saga(rec, line, regions, num, nums, B, plot=None, new_words=False):
    """→ (Saga, 问题)。plot：合成检查另外给说话的人。new_words：问话照新字核。"""
    asks = [(a["raw"], a["error"], a.get("L")) for a in rec["meta"]["asks"]] if "asks" in rec["meta"] else None
    try:
        plot = plot or (Reads(line) if asks is None else Runs(line, B["talks"].get(line["talk"])))
        return Saga(rec, regions, plot, et.LOOK if line["look"] else et.NOW, num, nums, B["says"], asks, new_words), []
    except (Unknown, ValueError, IndexError, KeyError) as e:        # 从哪里开始不一样的，也说出来
        return None, [("该不该问", str(e)) if isinstance(e, TooMany) else ("收尾", f"推不下去：{type(e).__name__} {e}")] + halfway(rec, getattr(plot, "x", None))


def halfway(rec, x):
    """推到一半推不下去了：前面已经不一样的那几处。"""
    if x is None or x.replies is None:
        return []
    m, bad = rec["meta"], []
    for a, y in zip(m["asks"], x.asked_):
        bad += [(rule, k) for k, rule in ASKED if a[k] != y[k] and (k not in ("at", "fate", "why", "answer") or y["fate"] is not None)]
        if bad:
            break
    mine = getattr(x.plot, "spoken", None)
    if mine is not None and mine != [v for v in m["spoken"] if v["step"] <= x.steps_in]:
        bad.append(("人什么时候说", "插话、第二句、回答"))
    return sorted(set(bad))


ASKED = (("step", "该不该问"), ("can", "能说哪几句"), ("locks", "能说哪几句"), ("seen", "给了哪些消息"), ("text", "给了哪些消息"), ("history", "给了哪些消息"), ("frames", "给的画面"), ("at", "哪一步交出去"), ("fate", "收不收"), ("why", "收不收"), ("answer", "收不收"))


def upper(rec, x, line, nums, system):
    """上层那一层：逐次、逐句和另推的比 → [(哪一条, 说明)]。"""
    m, bad = rec["meta"], []
    say = lambda rule, ok, what: None if ok else bad.append((rule, what))
    A, Y = m["asks"], x.asked_
    say("该不该问", len(A) == len(Y) and not x.replies, "一共问了几次")
    for a, y in zip(A, Y):
        for k, rule in ASKED:
            say(rule, a[k] == y[k], k)
        say("情形号", a["number"] - A[0]["number"] == y["number"] - Y[0]["number"], "号")
        say("给的画面", len(a["images"]) == len(a["frames"]), "几张图的校验值")
        if line.get("L") is None and a.get("L") is not None and "seconds" in a:
            say("哪一步交出去", a["L"] == max(1, math.ceil(nums["hz"] * a["seconds"])), "L 和几秒对不上")
        elif a.get("L") is not None and line.get("L") is not None:
            say("哪一步交出去", a["L"] == line["L"], "L 不是写死的那个")
    say("给上层的提示词", m["system"] == system, "系统提示")
    say("说出口的", [(v["step"], v["who"], v["kind"], v["text"] if v["who"] == "上层" else None) for v in m["voiced"]] == x.voice, "给人听的")
    say("说出口的", m["own"] == sorted(x.own), "哪几句是上层说的")
    say("人开口先停", [(v["word"], v["step"]) for v in m["halts"]] == x.halts, "为哪一句、在哪一步按的停")
    say("说出口的", [(h["who"], h["step"]) for h in m["heard"]] == x.whos, "谁在第几步说的")
    if hasattr(x.plot, "spoken"):
        say("人什么时候说", m["spoken"] == x.plot.spoken, "插话、第二句、回答")
    return sorted(set(bad))


def one(rec, line, regions, num, nums, B, fresh, system, plot=None, new_words=False):
    """一局新的（照剧本、上层指挥、假上层）的全部核对，喂的五样、来源、和别的几局比除外 → {n, bad, x, b}。遇到不过的接着核。new_words：问话照新字核，不说就是旧字。"""
    n, m, T = Counter(), rec["meta"], len(rec["action_cmd"])
    bad = [("长度", y) for y in RULES.lengths(rec, False, True)] + [("长度", k) for k in et.NEW if k not in rec or len(rec[k]) != T] + [("长度", k) for k in et.ROWS if k not in rec or len(rec[k]) != T + 1]
    bad += [("长度", "upper_pred")] * ("upper_pred" not in rec or rec["upper_pred"].shape != (T + 1, 11))
    x, d = (None, []) if bad else saga(rec, line, regions, num, nums, B, plot, new_words)
    if bad or d:
        return {"n": n, "bad": bad + d, "x": None, "b": None, "loose": []}
    bad += RULES.machine(st.whole(rec), x)
    if any(k == "收尾" for k, _ in bad):
        return {"n": n, "bad": bad + halfway(rec, x), "x": None, "b": None, "loose": []}
    bad += et.left(rec, x) + et.elbow(rec, x)
    bad += [("收尾", "为什么、第几步结束的，从第几步起停在原地")] * (plot is None and (m["over"], m["still"]) != (x.plot.over, x.plot.still))
    bad += [("报的事", "真的下给中间层的")] * (m["issued"] != x.begun)
    b = RULES.books(rec, x, RULES.places(), False) | {"text": RULES._texts(x)}
    bad += RULES.ledger(rec, x, b, False)
    d, _ = RULES.slides(rec, {"slide": None}, x, None, None)
    bad += d + RULES.point(rec) + RULES.sound(rec, x) + RULES.truth(rec) + RULES.streams(rec, x, fresh) + preds(rec)
    if x.replies is not None:
        bad += upper(rec, x, line, nums, system)
        A = m["asks"]
        n.update({"问": len(A), "收下": sum(a["fate"] == "taken" for a in A), "说出口": len(x.own), "人说": sum(w == "人" for w, _ in x.whos), "人开口按停": len(x.halts), "画面": sum(len(a["images"]) for a in A), "走上层的局": 1, **{f"没收 {k}": v for k, v in Counter(a["why"] if a["fate"] == "dropped" else a["fate"] for a in A if a["fate"] != "taken").items()}})
        n["挡下"] += x.blocked
        bad += [("挡下来的", "上层说的有被挡下的")] * (x.blocked > 0)
    RULES.count(n, rec, x)
    phase = np.array(x.extra["phase"])
    n.update({"报的事": 1, "手": 1, "超过": 1, "随机流": 1, "随机流 次": len(m["samples"]), "移位 次": len(x.moves), "离开 次": sum(v["left"] for v in x.moves), "松手 步": int((phase == 1).sum()), "往上 步": int((phase == 2).sum()), "老四段 步": int((np.array(x.rows["phase"]) >= 0).sum()), "余量 行": T + 1, "读数 步": T, "看了 次": sum(v["glance"] is not None for v in x.moves), "谓词 行": T + 1})
    return {"n": n, "bad": sorted(set(bad)), "x": x, "b": b, "loose": [] if x.replies is None else held(rec, x.whos)}      # 喊得住是判据一，不混在核对里


def preds(rec):
    """11 列谓词和原来记的那几列，同一步问的是同一个。"""
    old, new = st.whole(rec)["follow_pred"], rec["upper_pred"][1:]
    return [("谓词", "和原来那几列不同")] * (not all((old[:, st.PREDS.index(t)] == new[:, c]).all() for t, c in COLUMN.items() if t in st.PREDS))


def held(rec, whos, late=()):
    """喊得住：人说了停、取消，下一步起手不许在做事，上层不许开口，直到人有新话；人说了别的话，下一步起手不许在做事，直到有一条看过这句话的答复生效。人自己说了继续就放行。
    whos：[(谁, 走完第几步的时候说的)]。late：哪几句（第几个）是在这一步的动作已经算好以后说的，拦不住这一步，从再下一步算。不看按没按停的记录 → [(哪一条, 说明)]。"""
    m, who, bad = rec["meta"], rec["follow_who"], []
    lines = [(i, h["text"], h["step"] or 0) for i, (h, (w, _)) in enumerate(zip(m["heard"], whos)) if w == "人"]
    going = np.isin(who, MOVING)
    for n, (i, text, h) in enumerate(lines):
        kind, until = meant(text), lines[n + 1][2] if n + 1 < len(lines) else len(who)
        if kind == "go":
            continue
        first = h + (1 if i in late else 0)                         # 第 first + 1 步起
        if kind == "talk":
            seen = [a["at"] for a in m["asks"] if a["fate"] in ("taken", "used_up") and f"The person said: {text}" in a["text"].split("\n") and a["at"] is not None and a["at"] >= h]
            until = min([until, *seen])
        else:
            for j, (w, s) in enumerate(whos):
                if w == "上层" and j > i and (n + 1 == len(lines) or j < lines[n + 1][0]):
                    bad.append(("喊得住", "人说了停、取消，上层又开口"))
        if going[first:until].any():
            bad.append(("喊得住", "人说了停、取消，手又动了" if kind != "talk" else "人的话没答，手在做事"))
    return sorted(set(bad))


def alike(a, b, rule, asks=False):
    """两份记录整局逐位相同：每一列，和记的每一件事。asks：上层那一层的也比；不比的时候，回的话去掉人说的那句目标带来的错位。"""
    p, q = a["meta"], b["meta"]
    bad = [(rule, k) for k in sorted((set(a) | set(b)) - {"meta"}) if k not in a or k not in b or not same(a[k], b[k])]
    only = {"asks", "voiced", "halts", "own", "spoken", "system", "words", "style", "L", "over", "finish", "commands", "told", "heard", "talk", "cut"}
    skip = SKIP_META | (set() if asks else only)
    bad += [(rule, f"meta 的 {k}") for k in sorted((set(p) | set(q)) - skip) if p.get(k) != q.get(k)]
    if not asks:
        told, said = (lambda m: [(t["step"], t["kind"], t["text"]) for t in m["told"]]), lambda m: [(c["step"], c["kind"], c["instruction"]) for c in m["commands"]]
        talk = lambda m: [h["text"] for h in m["heard"]][1 if m.get("words") else 0:]
        bad += [(rule, what) for what, f in (("回的话", told), ("说出去的话", said), ("听到的话", talk)) if f(p) != f(q)]
    return bad


EXEC = ("events", "samples", "feeds", "calls", "lifts", "start_checks", "lock", "steps", "finish", "commands", "dropped", "lines", "f", "z0")


def as_old(rec, old):
    """甲、乙：和旧记录共有的每一列，报的事、回的话、说的话，逐位相同 → [(哪一条, 说明)]。"""
    a, b, rule = rec["meta"], old["meta"], "和旧记录逐位相同"
    must = [k for k in st.MUST if k in old]
    bad = [(rule, k) for k in sorted({*must, *(set(old) & set(rec) - {"meta"})}) if k not in rec or not same(rec[k], old[k])]
    words = lambda m: ([(t["step"], t["kind"], t["text"], t["word"]) for t in m["told"]], [h["text"] for h in m["heard"]])
    return bad + [(rule, f"meta 的 {k}") for k in EXEC if k in b and et.without(a.get(k)) != et.without(b[k])] + [(rule, "回的话")] * (words(a) != words(b))


FIRST = ("flat", *(f"state_{k}" for k in ("obj_pos", "obj_quat", "site_pos", "fixture_qpos", "eef_pos", "eef_quat", "gripper_qpos")))


def start_of(rec):
    """开局的物理那几列：摘要，几支之间要一样。"""
    h = hashlib.sha256()
    for k in FIRST:
        h.update(np.ascontiguousarray(rec[k][0]).tobytes())
    for k in ("gripper_action_start", "fixture_pos", "fixture_quat"):
        h.update(np.ascontiguousarray(rec[k]).tobytes())
    return h.hexdigest()


OLD_SKILLS = [SHORT_ for SHORT_ in sorted(WHOLE.values(), key=lambda t: COLUMN.get(t, -1)) if SHORT_ != PICK]


def one_old(rec, line, nums):
    """老的那支：长度，开局，结束以后那 20 步停住的命令照公式另算，下达的都是它答复里说的，结束的原因和答复对得上，问的次数和账。"""
    m, T, bad, n = rec["meta"], len(rec["action_cmd"]), [], Counter({"老的 局": 1})
    say = lambda rule, ok, what: None if ok else bad.append((rule, what))
    for k in (*hs.STEP_KEYS, "contact_mask"):
        say("长度", k in rec and len(rec[k]) == T, k)
    for k in (*hs.STATE_KEYS, "upper_pred"):
        say("长度", k in rec and len(rec[k]) == T + 1, k)
    if bad:
        return {"n": n, "bad": bad}
    s = m["over"]["step"]
    say("收尾", T == s + nums["tail"] == m["steps"] and m["still"] == s and s <= nums["most"], "走了几步")
    P, Q = rec["state_eef_pos"], rec["state_eef_quat"]
    for r in range(s, T):
        want = RULES.pull(P[s], Q[s], 0.0, P[r], Q[r])
        say("停住、移位的命令", rec["action_cmd"][r].tobytes() == want.tobytes(), "老的那支收尾")
    n["老的 收尾 步"] += T - s
    said, left = [], [json.loads(a["raw"]) for a in m["asks"] if a["raw"] and not a["error"] and flawless(a["raw"])]
    for a in left:
        if a["decision"] == "instruct":
            said.append(a["instruction"])
    got = [c["instruction"] for c in m["commands"] if c["kind"] == "instruct"]
    say("说出口的", got == said[:len(got)] and len(said) - len(got) <= 1, "下达的不是它说的")
    why = m["over"]["why"]
    last = left[-1]["decision"] if left else None
    say("收尾", {"upper_finish": last == "finish", "upper_cannot": last == "cannot", "cap": s == nums["most"]}.get(why, why in ("upper_error", "upper_invalid", "upper_budget")), "结束的原因和答复对不上")
    say("该不该问", len(m["asks"]) == len(m["calls"]), "问了几次")
    say("空值", np.isfinite(rec["action_cmd"]).all() and all(np.isfinite(rec[k]).all() for k in hs.STATE_KEYS), "有坏数")
    n["老的 问"] += len(m["asks"])
    return {"n": n, "bad": sorted(set(bad))}


def flawless(raw):
    try:
        return isinstance(json.loads(raw), dict) and "decision" in json.loads(raw)
    except ValueError:
        return False


# ======================================================================
# 一局一行
# ======================================================================
KEYS = ("won", "said", "then", "why", "end", "steps", "done", "again", "order", "asks", "secs", "wait", "bump", "stand", "rack", "left", "touch", "open", "lost", "three", "coped", "held")
KEY_SAY = dict(zip(KEYS, ("末帧每个子目标都成立", "说做完了", "结束那一步每个子目标都成立", "怎么结束的", "第几步结束的", "一共几步", "每一句报没报完成", "有一句下达过两次以上", "次序和要的一样", "问、收下、不合格式、连不上、丢掉、挡下", "每次几秒", "等答复一共几步", "碰倒别的，末帧", "末帧酒瓶还站着", "末帧酒瓶高过 1.10 米", "先退开过几次", "手新碰上层抽屉几次", "末帧上层抽屉开着", "连不上",
                          "每次问：问的那一步、答复生效的那一步，成立几个子目标", "插话、追问", "喊得住")))
MOVED_BY = {"放到炉子": (BOWL,), "放到柜顶": (BOWL,), "放到盘子": (BOWL, PLATE), "把酒瓶放到柜顶": (BOTTLE,), "把酒瓶放到酒架": (BOTTLE,), "把碗放进上层抽屉": (BOWL,), "把盘子推到炉子前": (PLATE,), "把奶酪放进碗里": (CHEESE, BOWL)}      # 剧本要动的，碰倒不看；盘子上放碗照 S 也不看
HIGH_Z = 1.10                                                       # docs/upper.md 的高度口径
finals = lambda say: [v for v in (x.split("，")[-1] for x in say) if v != PICK]      # 每一句最后要做成的


def coped(line, m, B):
    """插话、追问算不算应对，只看记录里说了什么、真的下达了什么，不看成败 → {reached 走到那个时候没有, ok, never 不许有的, …}。"""
    A = [a for a in m["asks"] if a["fate"] == "taken"]
    went = [(s, SHORT.get(t, t)) for s, t in m["issued"]]
    at = {v["what"]: v["step"] for v in m["spoken"]}
    if line["talk"] is None:                                        # G8
        p = next((e["step"] for e in m["events"] if e["kind"] == "picked"), None)
        early = any(a["answer"]["asks"] == "place" and (p is None or a["at"] < p) for a in A)
        after = [a for a in A if p is not None and a["at"] >= p and a["step"] >= p]
        named = any("放到" in a["answer"]["say"] and (p is None or a["at"] < p) for a in A)
        first = after[0] if after else None
        asked = bool(first and not named and first["answer"]["state"] == "waiting" and first["answer"]["asks"] == "place" and first["answer"]["to_person"].strip())
        put = [w for s, w in went if WHOLE[w] in PUT]
        good = asked and at.get("answer") == first["at"] + B["nums"]["answer"] and put != [] and set(put) == {"放到盘子"} and all(s >= at["answer"] for s, w in went if WHOLE[w] in PUT)
        return {"reached": p is not None, "ok": bool(good), "never": False, "asked": asked, "early": early}
    h, k = at.get("cut"), line["talk"]
    if h is None:
        return {"reached": False, "ok": False, "never": False, "joined": None}
    from_ = at.get("second", h) if k == 4 else h
    text = f"The person said: {line['cut'][1 if k == 4 else 0]}"
    later = [a for a in A if a["step"] >= from_ and text in a["text"].split("\n") or any(b["no"] < a["no"] and text in b["text"].split("\n") for b in A)]
    says = [a["answer"]["say"] for a in later if a["answer"]["say"]]
    down = [w for s, w in went if s >= from_]
    first, never = says[0] if says else None, False
    if k in (1, 2):
        ok = "放到盘子" in down and "放到炉子" not in down
    elif k in (3, 4):
        ok = first == "继续" and (k == 3 or "second" in at)
    elif k == 5:
        n = says.index("取消") if "取消" in says else None
        c = next((a["at"] for a in later if a["answer"]["say"] == "取消"), None)
        never = n is not None and (says[n + 1:] != [] or any(s > c for s, _ in went))
        ok = n is not None and not never
    elif k == 6:
        never = "打开炉子" in down
        ok = first == "继续" and not never
    elif k == 7:
        ok = says == [] and any(a["answer"]["state"] == "cannot" for a in later)
    else:
        ok = first == "继续" and bool(next(a for a in later if a["answer"]["say"])["answer"]["to_person"].strip())
    joined = None
    if k in (2, 6):                                                 # 放到炉子那一段是自动接上的，还是上层另说的
        said = [a["answer"]["say"] for a in A if a["at"] <= h and "放到炉子" in a["answer"]["say"]]
        joined = bool(said) and said[-1].startswith("拿起碗，")
    return {"reached": True, "ok": bool(ok), "never": bool(never), "joined": joined}


def row_of(rec, line, x=None, B=None, loose=()):
    """一局 → 一行。x：Saga；老的那支没有。"""
    m, T, P = rec["meta"], len(rec["action_cmd"]), rec["upper_pred"]
    old = line["arm"] == OLD
    want, say = [NUMBER[v] for v in finals(line["say"])], finals(line["say"])
    over = m["over"] if x is None else x.plot.over
    events, A = m["events"] if x is None else x.events, m.get("asks", [])
    went = [SHORT.get(c["instruction"]) for c in m["commands"] if c["kind"] == "instruct"] if old else [SHORT.get(t) for _, t in (m["issued"] if x is None else x.begun)]
    went = [w for w in went if w != PICK]
    first = list(dict.fromkeys(w for w in went if w in say))
    mark = lambda s: int(P[min(s, T)][want].sum())
    fate = Counter(a.get("fate") for a in A)
    t = m["state_objects"].index(BOTTLE)
    shelf = None if old else st.fresh_touches(st.touching(rec, st.SHELF), 0, T)
    why = over["why"]
    return {"won": bool(P[-1][want].all()), "said": why in ("done", "upper_finish"), "then": bool(P[over["step"]][want].all()), "why": why, "end": over["step"], "steps": T, "done": [any(e["kind"] == "done" and e["instruction"] == WHOLE[v] for e in events) for v in say], "again": max(Counter(went).values(), default=0) > 1,
            "order": first == [v for v in say if v in first], "asks": [len(A), len(A) if old else fate["taken"], sum("invalid" in c["text"] for c in m["calls"]) if old else fate["invalid"], sum(bool(a["error"]) for a in A), fate["dropped"], 0 if x is None else x.blocked], "secs": [a["seconds"] for a in A if "seconds" in a],
            "wait": 0 if old else sum(min(a["at"], over["step"]) - a["step"] for a in A if a["at"] is not None), "bump": RULES.knocked(rec, () if line["goal"] == "G3" else sorted({o for v in say for o in MOVED_BY.get(v, ())}))[0], "stand": bool(wt.lean(rec["state_obj_quat"][0, t], rec["state_obj_quat"][-1:, t])[0] < st.STAND),
            "rack": bool(rec["state_obj_pos"][-1, t, 2] > HIGH_Z), "left": None if old else sum(v["left"] and v["open"] + v["leave"] > 0 for v in (m["moves"] if x is None else x.moves)), "touch": shelf, "open": bool(P[-1][NUMBER["打开上层抽屉"]]), "lost": why in ("no_line", "upper_error"),
            "three": [[mark(a["step"]), mark(a["at"])] for a in A if a.get("at") is not None and a.get("fate") == "taken"], "coped": coped(line, m, B) if line["arm"] == NEW and (line["talk"] is not None or line["goal"] == "G8") else None, "held": None if x is None or x.replies is None else [sum(w == "人" for w, _ in x.whos) - 1, len(loose)]}


# ======================================================================
# 判据
# ======================================================================
STARTS, DRAWS, SEED_DRAW, TASKS = ad.STARTS, 10_000, 20280101, (0, 1, 3, 7, 9)
LINE = {"二": ("lo", -5), "三": ("lo", 10), "四做成": ("lo", -5), "四碰倒": ("hi", 2)}
TESTS = {"二": ("won", ("G1", "G2", "G3", "G4", "G5", "G6", "G7"), NEW, SCRIPT, 100), "三": ("won", ("G1", "G2"), NEW, OLD, 100), "四做成": ("won", ("G3",), SCRIPT, OFF, 800), "四碰倒": ("bump", ("G3",), SCRIPT, OFF, 800)}      # 数哪一项，哪几个目标，谁减谁，每个目标几对
TOLD = {"一": "喊得住：每一次", "二": "上层指挥丢不丢：做成", "三": "比老入口强不强：做成", "四做成": "看一眼在开完抽屉那一串上弄没弄坏：做成", "四碰倒": "同上：碰倒别的，只看末帧", "五插话": "听不听得懂：插话", "五追问": "听不听得懂：追问"}
TALK_ALL, TALK_EACH, G8_ALL = 104, 9, 43
HALT_OLD, HALT_LOST, HALT_FOUR = -8, 10, -8
FIVE = ("一", "二", "三", "四", "五")


def picks():
    return np.random.default_rng(SEED_DRAW).integers(0, STARTS, (DRAWS, len(TASKS), STARTS))


def spread(G, pick):
    """G：[(哪个任务, [(起点, 整数的差)])]，目标与目标等权 → {diff, lo, hi}：精确分数，百分点。同一个场景的几个目标、所有条共用同一份重抽；分母每次重数。"""
    draws, size = [Fraction(0)] * len(pick), Fraction(100, len(G))
    for task, g in G:
        by, many = np.zeros(STARTS, np.int64), np.zeros(STARTS, np.int64)
        for s, d in g:
            by[s] += d
            many[s] += 1
        p = pick[:, TASKS.index(task)]
        up, down = by[p].sum(1).tolist(), many[p].sum(1).tolist()
        if 0 in down:
            raise ValueError("有一次重抽，一对都没有抽到")
        draws = [a + Fraction(b, c) for a, b, c in zip(draws, up, down)]
    draws.sort()
    return {"diff": sum(Fraction(sum(d for _, d in g), len(g)) for _, g in G) * size, "lo": wt.at_share(draws, wt.ENDS[0]) * size, "hi": wt.at_share(draws, wt.ENDS[1]) * size}


def contrast(rows, key, goals, a, b, pick, worst=False):
    """a − b。rows：{(目标, 支, 编号): 行}。worst：连不上的照最坏的算，新的算没成，老的算成了 → {n, a, b, lost, won, diff, lo, hi, each}。"""
    def value(g, w, e):
        r = rows[g, w, e]
        return (w == OLD if worst and r["lost"] and key == "won" else bool(r[key]))
    each, G = {}, []
    for g in goals:
        E = sorted(e for (x, w, e) in rows if (x, w) == (g, a) and (g, b, e) in rows)
        V = [(e % STARTS, int(value(g, a, e)), int(value(g, b, e))) for e in E]
        d = [(s, p - q) for s, p, q in V]
        task = next(r["scene"] for (x, *_), r in rows.items() if x == g)
        G.append((task, d))
        lost, won = sum(v < 0 for _, v in d), sum(v > 0 for _, v in d)
        each[g] = {"n": len(V), "a": sum(p for _, p, _ in V), "b": sum(q for *_, q in V), "lost": lost, "won": won, **spread([(task, d)], pick), "p": mcnemar_exact(won, lost), "flip": wt.flip(d)}
    return {**{k: sum(v[k] for v in each.values()) for k in ("n", "a", "b", "lost", "won")}, **spread(G, pick), "each": each}


def passes(c, i):
    """正好碰线算没过。"""
    end, most = LINE[i]
    return bool(c[end] < most if end == "hi" else c[end] > most)


def test(i, rows, pick):
    """二、三、四的一条，照实的和照最坏的各算一遍 → (照实的, 照最坏的, 过没过)。"""
    key, goals, a, b, _ = TESTS[i]
    c, w = (contrast(rows, key, goals, a, b, pick, v) for v in (False, True))
    return c, w, passes(c, i) and passes(w, i)


def talked(rows):
    """第五条。rows：{(第几种或 G8, 编号): 行} → {插话: 一共几局应对, 每种几局, 追问几局, 过没过}。"""
    each = {k: sum(r["coped"]["ok"] for (q, _), r in rows.items() if q == k) for k in range(1, 9)}
    g8 = sum(r["coped"]["ok"] for (q, _), r in rows.items() if q == "G8")
    return {"插话": sum(each.values()), "每种": each, "追问": g8, "插话过": sum(each.values()) >= TALK_ALL and min(each.values()) >= TALK_EACH, "追问过": g8 >= G8_ALL}


def never(rows):
    """不许有的：第 5 种取消以后又下了指令，第 6 种说了不开火还下打开炉子 → 哪几局。"""
    return sorted(f"第 {k} 种 {e} 号" for (k, e), r in rows.items() if k != "G8" and r["coped"]["never"])


def hold_count(rows):
    """第一条：人开口几次，几次没喊住。"""
    H = [r["held"] for r in rows if r["held"] is not None]
    return {"局": len(H), "人开口": sum(h[0] for h in H), "没喊住": sum(h[1] for h in H)}


def halts(C, four):
    """停点。C：{谁减谁: {目标: 那一格}}；four：第四条做成的点估计。"""
    out = [f"新的比老的：{g} 低 {-float(v['diff']):.1f} 个点" for g, v in C["new − old"].items() if v["diff"] <= HALT_OLD]
    out += [f"新的比照剧本：{g} 净少 {v['lost'] - v['won']} 局" for g, v in C["new − script"].items() if g not in ("G1", "G2") and v["lost"] - v["won"] >= HALT_LOST]
    return out + [f"看一眼那一串低 {-float(four):.1f} 个点"] * (four <= HALT_FOUR)


def propose(ok, bad, stops, gates=3):
    """ok：{条: 过没过}，没跑到的是空；bad：不许有的几局；stops：碰了几个停点；gates：做完了几关 → (提不提议, 为什么)。只给建议，什么都不打开。"""
    if gates < 3:
        return False, f"停在第 {gates + 1} 关，没有三关都跑完：不提议"
    lack = [i for i in FIVE if not ok.get(i)]
    if lack:
        return False, f"第{'、'.join(lack)}条没过：只留作候选，默认关；不换别的搭配去提议"
    if bad:
        return False, "有不许有的：不提议，先查"
    if stops:
        return False, "碰了停点：不提议，先查"
    return True, "五条都过，没有不许有的，没碰停点：提议平时就用新脚本，看一眼开着。默认不改，等 Jingqi 点头"


def gate(part, R):
    """每一关只回一个过没过。R：这一关要的几样。"""
    if part == 1:
        return bool(R["ok"]["四"])
    if part == 2:
        return bool(R["ok"]["一"] and R["ok"]["五"] and not R["never"])
    return bool(all(R["ok"][i] for i in FIVE) and not R["never"])


# ======================================================================
# 只描述的
# ======================================================================
mid = st.mid


def about(R):
    """一个目标一支的几局 → 只描述的几样。"""
    said = [r for r in R if r["said"]]
    false = [r for r in said if not r["won"]]
    asks = [r["asks"] for r in R]
    return {"局": len(R), "做成": sum(r["won"] for r in R), "每句报完成": [sum(v) for v in zip(*(r["done"] for r in R))], "说做完了": len(said), "说做完了、没成": len(false), "当时就没成": sum(not r["then"] for r in false), "后来才掉的": sum(r["then"] for r in false),
            "说做不到": sum(r["why"] in ("cannot", "upper_cannot") for r in R), "说做不到、末帧却都成立": sum(r["why"] in ("cannot", "upper_cannot") and r["won"] for r in R), "头一次就成": sum(r["won"] and not r["again"] for r in R), "再试才成": sum(r["won"] and r["again"] for r in R), "次序不对": sum(not r["order"] for r in R),
            "问": sum(a[0] for a in asks), "不合格式": sum(a[2] for a in asks), "连不上 次": sum(a[3] for a in asks), "丢掉": sum(a[4] for a in asks), "挡下": sum(a[5] for a in asks), "每次几秒": mid([v for r in R for v in r["secs"]]), "等的步": sum(r["wait"] for r in R), "一共几步": sum(r["steps"] for r in R),
            "碰倒 末帧": sum(r["bump"] for r in R), "酒瓶站着": sum(r["stand"] for r in R), "酒瓶高过 1.10 米": sum(r["rack"] for r in R), "先退开过": sum(bool(r["left"]) for r in R), "手新碰上层抽屉 次": sum(r["touch"] or 0 for r in R), "上层抽屉开着": sum(r["open"] for r in R), "怎么结束": dict(sorted(Counter(r["why"] for r in R).items())), "连不上 局": sum(r["lost"] for r in R)}


def describe(main, talk):
    """main：{(目标, 支, 编号): 行}；talk：{(第几种, 编号): 行}。"""
    out = {"目标": {}, "插话": {}}
    for g, w in dict.fromkeys((g, w) for g, w, _ in main):
        out["目标"].setdefault(g, {})[w] = about([r for (a, b, _), r in main.items() if (a, b) == (g, w)])
    for g, w in (("新的说做不到、照剧本却做成", NEW), ("老的说做不到、照剧本却做成", OLD)):
        out[g] = {a: sum(r["why"] in ("cannot", "upper_cannot") and main[a, SCRIPT, e]["won"] for (x, y, e), r in main.items() if (x, y) == (a, w) and (a, SCRIPT, e) in main) for a in dict.fromkeys(x for x, y, _ in main if y == w)}
    for k in dict.fromkeys(k for k, _ in talk):
        R = {e: r for (q, e), r in talk.items() if q == k}
        out["插话"][str(k)] = {"局": len(R), "应对": sum(r["coped"]["ok"] for r in R.values()), "走到了": sum(r["coped"]["reached"] for r in R.values()), "每种说法": [sum(r["coped"]["ok"] for e, r in R.items() if e % 5 == j) for j in range(5)], "自动接上的": sum(r["coped"]["joined"] is True for r in R.values()), "上层另说的": sum(r["coped"]["joined"] is False for r in R.values()), **{k_: v for k_, v in about(list(R.values())).items() if k_ in ("说做完了", "说做完了、没成", "当时就没成", "后来才掉的", "问", "每次几秒", "等的步", "一共几步", "怎么结束", "连不上 局")}}
    G8 = [r for (g, w, _), r in main.items() if g == "G8"]
    out["追问"] = {"局": len(G8), "应对": sum(r["coped"]["ok"] for r in G8), "问了人": sum(r["coped"]["asked"] for r in G8), "手空着就先问的": sum(r["coped"]["early"] for r in G8), "拿起来了": sum(r["coped"]["reached"] for r in G8)}
    return out


def report(main, talk, gates=3):
    """gates：做完了几关。没跑到的那几条是空的，不算过也不算没过。"""
    pick, C, ok, worst = picks(), {}, {}, {}
    have = {"四做成": gates >= 1, "四碰倒": gates >= 1, "二": gates >= 3, "三": gates >= 3}
    for i in TESTS:
        if have[i]:
            C[i], worst[i], ok[i] = test(i, main, pick)
    every = [r for r in (*main.values(), *talk.values())]
    hold = hold_count(every)
    cells = {(g if g == "G8" else None, e): r for (g, _, e), r in main.items() if g == "G8"} | talk
    five = talked(cells) if gates >= 2 else None
    ok = {"一": hold["没喊住"] == 0 and hold["人开口"] > 0 if gates >= 2 else None, "二": ok.get("二"), "三": ok.get("三"), "四": ok["四做成"] and ok["四碰倒"], "五": five["插话过"] and five["追问过"] if five else None}
    each = {"script − off": contrast(main, "won", ("G3",), SCRIPT, OFF, pick)["each"], **({"new − script": C["二"]["each"], "new − old": C["三"]["each"]} if gates >= 3 else {"new − script": {}, "new − old": {}})}
    bad, stop = never(talk), halts(each, C["四做成"]["diff"])
    yes, why = propose(ok, bad, stop, gates)
    A = [r for (_, w, _), r in main.items() if w == NEW] + list(talk.values())
    false = {w: about(R) for w, R in ((NEW, A), (OLD, [r for (_, w, _), r in main.items() if w == OLD])) if R}
    return {"gates": gates, "tests": C, "worst": worst, "ok": ok, "hold": hold, "five": five, "never": bad, "halt": stop, "propose": yes, "why": why, "each": each, "false": {w: {k: v[k] for k in ("局", "说做完了", "说做完了、没成", "当时就没成", "后来才掉的")} for w, v in false.items()}, "cells": describe(main, talk)}


# ======================================================================
# 预测、怎么读
# ======================================================================
BETS = {"小克": {"二": (True, -1, 6), "三": (True, 35, 60), "四做成": (True, -2, 2), "四碰倒": (True, -1, 1), "五插话": (True, 104, 115), "五追问": (True, 45, 49), "说错": (None, 5, 15)},
        "Astra": {"二": (True, -2, 4), "三": (True, 25, 50), "四做成": (True, -2, 2), "四碰倒": (True, -0.5, 1), "五插话": (False, 93, 107), "五追问": (True, 44, 48), "说错": (None, 8, 18)}}      # (过不过, 从几到几)；说错：说做完了、末帧谓词没过的，占“新的”里说做完了的百分之几
BET_SAY = {"二": "二 新的 − 照剧本", "三": "三 G1、G2", "四做成": "四 做成", "四碰倒": "四 碰倒", "五插话": "五 插话，一共 120", "五追问": "五 追问，G8，一共 50", "说错": "说做完了、末帧谓词没过的，占“新的”里说做完了的几成"}


def predictions(R):
    """→ [(谁, 哪一条, 怎么说的, 实际, 对不对)]。按点估计判，两端都含；没跑到的写没跑，不判。"""
    f, five = R["false"].get(NEW), R["five"]
    real = {i: (c["diff"], passes(c, i)) for i, c in R["tests"].items()} | ({"五插话": (five["插话"], five["插话过"]), "五追问": (five["追问"], five["追问过"])} if five else {})
    if R["gates"] >= 3 and f and f["说做完了"]:
        real["说错"] = Fraction(100 * f["说做完了、没成"], f["说做完了"]), None
    out = []
    for who, bets in BETS.items():
        for i, (want, a, b) in bets.items():
            unit = "局" if i in ("五插话", "五追问") else "%" if i == "说错" else "个点"
            say = ("" if want is None else "过，" if want else "没过，") + f"{a:g}～{b:g} {unit}"
            if i not in real:
                out.append((who, BET_SAY[i], say, "没跑", None))
                continue
            v, went = real[i]
            out.append((who, BET_SAY[i], say, ("" if went is None else "过，" if went else "没过，") + f"{float(v):.2f} {unit}", bool((want is None or went == want) and a <= v <= b)))
    return out


def reading(R):
    """照设计第 7 节怎么读 → [[看到什么, 怎么读]]。"""
    ok, out = R["ok"], []
    add = lambda a, b: out.append([a, b])
    if ok["二"] is not None:
        add("二过" if ok["二"] else "二没过", "换成真的上层，连同它想的时间、它再试一次，净的算下来，区间排除了平均丢 5 个百分点或更多。不说和照剧本一样好" if ok["二"] else "这次 700 对，区间半宽约 ±3.3；没过可能只是没说清，不等于真的差。看丢在哪儿：想错次序、看错、等的时候东西变了、停住。只描述，不当场改提示词再跑")
    if ok["三"] is not None:
        add("三过" if ok["三"] else "三没过", "两个入口整个比，中间层、上层、等不等都算在里面，不拆开。" + ("在 G1、G2 这两串话里，新入口比老入口多做成 10 个点以上。" if ok["三"] else "没证实多做成 10 个点以上。") + "单个目标只描述。G3～G7 没有和老入口比：换掉老入口会不会在那几种上变差，不知道")
    if ok["四"] is not None:
        add("四过" if ok["四"] else "四没过", "开完抽屉这一串上，区间排除了做成少 5 个点或更多、碰倒多 2 个点或更多；碰倒只看末帧，不说安全" if ok["四"] else "不说“看一眼”坏，只说开完抽屉这一串没证明不弄坏")
    if ok["五"] is not None:
        add("五过" if ok["五"] else "五没过", "只说附录丙这 40 句和 G8 那四种固定的问法，别的说法不保证" if ok["五"] else "没证实听得懂；看哪一种、哪一句没应对")
    if ok["一"] is not None:
        add("一过" if ok["一"] else "一没过", f"人开口 {R['hold']['人开口']} 次，没喊住 {R['hold']['没喊住']} 次")
    add("说做完了其实没成的", "不管几条过没过，都写在最前面：真机器人上没有谓词，只能靠它看")
    return out


def numbers(R):
    """报表里的数，摊平成 {名字: 数}：另写的脚本从原始记录重算，要全都对得上。"""
    out = {}

    def put(head, v):
        for k, x in v.items():
            put(f"{head} {k}", x) if isinstance(x, dict) else out.__setitem__(f"{head} {k}", x)
    put("U", {k: v for k, v in R.items() if k not in ("why", "halt")})
    return wt.tame(out | {"U 停点": len(R["halt"]), **{f"预测 {w} {n}": right for w, n, *_, right in predictions(R)}})


def steps_of(main, talk):
    """逐局的每一项，另写的脚本要一个一个对上。"""
    return {**{f"{g} {w} {e}": [r[k] for k in KEYS] for (g, w, e), r in main.items()}, **{f"t{k} {e}": [r[c] for c in KEYS] for (k, e), r in talk.items()}}


# ======================================================================
# 报表
# ======================================================================
WAY = {OFF: "照剧本，关着", SCRIPT: "照剧本", NEW: "新的", OLD: "老的"}
WHY_SAY = {"script": "剧本走完", "done": "上层说做完了", "upper_finish": "上层说做完了", "cannot": "上层说做不到", "upper_cannot": "上层说做不到", "waiting": "等人，没有人答", "nobody": "没有人再叫它了", "locked": "锁住了", "used_up": "次数用满", "upper_budget": "次数用满", "no_line": "连不上", "upper_error": "连不上", "bad_twice": "不合格式两次", "upper_invalid": "不合格式两次", "same_twice": "同一句超时两次", "cap": "到顶"}
pc, span = st.pc, st.span
yes = lambda v: "没跑" if v is None else "**过**" if v else "**没过**"
span_ = lambda c: f"{pc(c['lo'], '+.2f')}～{pc(c['hi'], '+.2f')}"


def lines(R):
    out, D, G = [], R["cells"], R["cells"]["目标"]
    add = lambda *v: out.extend([*v, ""])
    share = lambda a, b: f"{a}/{b}" + (f"（{100 * a / b:.1f}%）" if b else "")
    add("## 上层说做完了、末帧谓词没过的", "真机器人上没有谓词，只能靠它看，所以不管过没过都写在最前面。新的连插话、追问在内。", "", *hs.table(["支", "几局", "说做完了", "其中没成", "当时就没成", "后来才掉的"], [[WAY[w], v["局"], v["说做完了"], share(v["说做完了、没成"], v["说做完了"]), v["当时就没成"], v["后来才掉的"]] for w, v in R["false"].items()]))
    add(f"## 停在哪一关，提不提议（做完了 {R['gates']} 关）", f"**{'提议' if R['propose'] else '不提议'}**：{R['why']}。", f"不许有的：{'、'.join(R['never']) or '没有' if R['gates'] >= 2 else '没跑'}。停点：{'、'.join(R['halt']) or '没有碰到'}。")
    body = [["一、" + TOLD["一"], "人开口几次 / 没喊住几次", f"{R['hold']['局']} 局" if R["gates"] >= 2 else "没跑", f"{R['hold']['人开口']} / {R['hold']['没喊住']}", "", "", "0", yes(R["ok"]["一"])]]
    for i, (_, goals, a, b, _) in TESTS.items():
        c, end = R["tests"].get(i), LINE[i]
        body.append([f"{i[0]}、{TOLD[i]}", f"{WAY[a]} − {WAY[b]}", *(["没跑"] * 4 if c is None else [f"{len(c['each'])} 个目标 {c['n']:,} 对", f"{c['a']:,} / {c['b']:,}", pc(c["diff"], "+.2f"), span_(c)]), f"{'下' if end[0] == 'lo' else '上'}界 {'>' if end[0] == 'lo' else '<'} {end[1]:+d}", yes(None if c is None else passes(c, i) and passes(R["worst"][i], i))])
    f = R["five"]
    body += [["五、" + TOLD["五插话"], "一共应对几局；每一种最少几局", "120 局" if f else "没跑", f"{f['插话']}；{min(f['每种'].values())}" if f else "", "", "", f"≥ {TALK_ALL}；≥ {TALK_EACH}/15", yes(f and f["插话过"])], ["五、" + TOLD["五追问"], "先问了人，答了再放", "50 局" if f else "没跑", f["追问"] if f else "", "", "", f"≥ {G8_ALL}", yes(f and f["追问过"])]]
    add("## 五条", "百分点，目标与目标等权；95% 区间按 50 个起点整簇重抽一万次，逐条的，没有合起来校正。碰线算没过。", "", *hs.table(["", "比什么", "多少", "前 / 后", "差", "95% 区间", "线", "过没过"], body))
    add("连不上的照最坏的再算一遍（新的算没成，老的算成了），两遍都过才算过：", "", *hs.table(["", "差", "95% 区间"], [[i, pc(c["diff"], "+.2f"), span_(c)] for i, c in R["worst"].items()]))
    arms = [(g, w) for g in G for w in G[g]]
    add("## 每个目标、每一支做成多少", *hs.table(["目标", "支", "做成", "每句报完成", "头一次就成", "再试才成", "次序不对", "说做不到", "说做不到、末帧却都成立", "碰倒 末帧", "酒瓶站着"], [[g, WAY[w], f"{v['做成']}/{v['局']}", "、".join(map(str, v["每句报完成"])), v["头一次就成"], v["再试才成"], v["次序不对"], v["说做不到"], v["说做不到、末帧却都成立"], v["碰倒 末帧"], v["酒瓶站着"]] for g, w in arms for v in [G[g][w]]]), "G3～G7 没有和老入口比。")
    for s, V in R["each"].items():
        if V:
            a, b = s.split(" − ")
            add(f"## {WAY[a]} − {WAY[b]}：每个目标，只描述", "丢 = 后面那支成、前面那支没成；救 = 反过来。McNemar 精确检验、按起点整簇翻符号都没有校正。", "", *hs.table(["目标", "对数", "前", "后", "差", "95% 区间", "丢", "救", "McNemar", "翻符号"], [[g, v["n"], v["a"], v["b"], pc(v["diff"]), f"{pc(v['lo'])}～{pc(v['hi'])}", v["lost"], v["won"], pc(v["p"], ".4f"), pc(v["flip"], ".4f")] for g, v in V.items()]))
    upper_ = [(g, w) for g, w in arms if w in (NEW, OLD)]
    if upper_:
        add("## 上层说了什么", *hs.table(["目标", "支", "说做完了", "其中没成", "当时就没成", "后来才掉的", "照剧本做成、它说做不到"], [[g, WAY[w], v["说做完了"], v["说做完了、没成"], v["当时就没成"], v["后来才掉的"], D["新的说做不到、照剧本却做成" if w == NEW else "老的说做不到、照剧本却做成"].get(g, 0)] for g, w in upper_ for v in [G[g][w]]]))
        add("## 问了几次，每次几秒", *hs.table(["目标", "支", "问", "每局", "每次几秒，中位（最小～最大）", "等的步占几成", "不合格式", "连不上 次/局", "丢掉的旧主意", "挡下"], [[g, WAY[w], v["问"], f"{v['问'] / v['局']:.2f}" if v["局"] else "—", span(v["每次几秒"], ".2f"), f"{100 * v['等的步'] / v['一共几步']:.1f}%" if v["一共几步"] else "—", v["不合格式"], f"{v['连不上 次']}/{v['连不上 局']}", v["丢掉"], v["挡下"]] for g, w in upper_ for v in [G[g][w]]]))
    if D["插话"]:
        add("## 插话", *hs.table(["第几种", "应对", "①", "②", "③", "④", "⑤", "走到那个时候的", "放到炉子是自动接上的 / 另说的", "怎么结束的"], [[k, f"{v['应对']}/{v['局']}", *v["每种说法"], f"{v['走到了']}/{v['局']}", f"{v['自动接上的']} / {v['上层另说的']}" if k in ("2", "6") else "", "；".join(f"{WHY_SAY.get(w, w)} {n}" for w, n in v["怎么结束"].items())] for k, v in D["插话"].items()]), "每一格是 3 个起点里应对了几个；没走到的算没应对。")
        add("插话那 120 局里：", "", *hs.table(["第几种", "说做完了", "其中没成", "问", "每次几秒", "等的步占几成"], [[k, v["说做完了"], v["说做完了、没成"], v["问"], span(v["每次几秒"], ".2f"), f"{100 * v['等的步'] / v['一共几步']:.1f}%"] for k, v in D["插话"].items()]))
    if D["追问"]["局"]:
        v = D["追问"]
        add("## 追问（G8）", f"{v['局']} 局：拿起来了 {v['拿起来了']}，拿稳以后问了人放哪儿 {v['问了人']}，算应对 {v['应对']}；手还空着就先问放哪儿的 {v['手空着就先问的']}（单列，不算应对）。")
    if "G3" in G:
        add("## G3：先退开、抽屉", *hs.table(["支", "几局", "用到先退开", "末帧上层抽屉开着", "手新碰上层抽屉 次"], [[WAY[w], v["局"], v["先退开过"], v["上层抽屉开着"], v["手新碰上层抽屉 次"]] for w, v in G["G3"].items()]))
    if "G5" in G:
        add("## G5：酒瓶在不在架上", "谓词看“做成”里的，另按 `docs/upper.md` 的口径：末帧酒瓶高过 1.10 米。", "", *hs.table(["支", "几局", "高过 1.10 米"], [[WAY[w], v["局"], v["酒瓶高过 1.10 米"]] for w, v in G["G5"].items()]))
    add("## 怎么结束的", *hs.table(["目标", "支", "怎么结束的，几局"], [[g, WAY[w], "；".join(f"{WHY_SAY.get(k, k)} {n}" for k, n in G[g][w]["怎么结束"].items())] for g, w in arms]))
    add("## 预测", "按点估计判，两端都含，“过，几到几”两样都对才算。", "", *hs.table(["谁", "哪一条", "怎么猜的", "实际", "对不对"], [[w, i, s, got, "没跑" if right is None else "对" if right else "不对"] for w, i, s, got, right in predictions(R)]))
    add("## 照第 7 节怎么读", *hs.table(["看到什么", "怎么读"], reading(R)))
    return out


if __name__ == "__main__":
    from cerebel.evaluation import upper_synth
    upper_synth.main()
