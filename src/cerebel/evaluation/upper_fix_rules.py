"""补停、继续、取消（U 补，docs/gen2/upper_fix.md）：规矩守没守住，只看记录查。另写的一份：不导入 director，也不导入 upper_stats 的状态机。只用标准库和 numpy。

    s = Story(heard, told, asks, voiced, order, trace, moved, hands)      # 一个人从头到退出的记录，几轮放在一起
    bad, free = s.check(L)                                                # → [(哪一条, 说明)], 听见的时候可拦边界已经过了、放过的那几步有几步

moved  {第几轮: 每一步手是不是在做事（策略发的、移位、停满、抬手）}；hands {第几轮: 每一步走完以后手是不是抓着}
order  先后，一行一件事，号往上加。director 记的：heard、pressed、command、told、asked、withheld、answered、settled、voiced（ref 是对应那张表里的第几个）；
       跑批、检查那边另记的（upper_fix_run.Edges）：edge 中间层取走停、取消的那一下（ref = 马上要走的那一步），stepped 那一步走完了；检查那边还有 away 按了 Ctrl+C（只立标志）
手动没动  看那一步的 edge 在什么时候：edge 以前听见的话管得到这一步，以后听见的管不到，放过，单独数。别的事都照号的先后查，不拿步数代替
          接着做、换好了是在 edge 那一下办的，回执后到：在 edge 以后、回执以前说的话管不到它
哪一轮    没开场、说了重来以后说的，归下一轮，不管旧的一轮。重来以后是新的一轮，情形从头：取消只管到这一轮完
"""
import re
from bisect import bisect_right

STOPS = ("停", "停下", "停一下", "停住", "别动", "先别动", "等一下", "等等", "stop", "wait")
MARKS = " \t\r\n　，。！？；：、…—～·,.!?;:~\"'“”‘’（）()《》<>【】[]"
GRIP = "取消 (the arm will then check its grip and may stay locked until the person restarts; do not promise the person another try)"
LOST = re.compile(r"^Your last answer, (.*), did not take effect \((.*)\)\.(?: The arm is still on: (.*)\.)?$")
WAITING, SPOKE, STOPPED = "Not settled yet. The person said: ", "the person spoke first", "the person stopped it first"
NAMES = {"put the bowl on the stove": "放到炉子", "put the bowl on top of the cabinet": "放到柜顶", "put the bowl on the plate": "放到盘子", "拿起碗": "拿起碗", "turn on the stove": "打开炉子", "put the wine bottle on top of the cabinet": "把酒瓶放到柜顶"}
RULES = ("问清再动", "接着做有来由", "取消就是取消", "一定有人管", "催不作废", "办妥对得上", "停和取消按得到", "要走了就不收不发", "重问写清", "可能锁住那句", "锁住有回声")
FAR = 1 << 60


def kind_of(text):
    """stop、cancel、go、again、quit，别的都是 talk。"""
    x = text.strip(MARKS).lower()
    return "stop" if x in STOPS else {"取消": "cancel", "继续": "go", "重来": "again", "退出": "quit"}.get(x, "talk")


class Story:
    def __init__(self, heard, told, asks, voiced, order, trace, moved, hands):
        self.told, self.asks, self.voiced, self.order, self.moved, self.hands = told, asks, voiced, order, moved, hands
        at = {}
        for o in order:
            if not isinstance(o["ref"], list):
                at.setdefault((o["what"], o["ref"]), o["n"])
        self.at = lambda what, ref: at.get((what, ref))             # 那件事的号；没有为空
        self.words = [{"i": h["i"], "who": h["who"], "text": h["text"], "kind": kind_of(h["text"]), "n": at[("heard", h["i"])], "step": h["step"], "round": h["round"]} for h in heard]
        self.man, self.up = [w for w in self.words if w["who"] == "人"], [w for w in self.words if w["who"] == "上层"]
        self.edges = sorted((o["n"], o["round"], o["ref"]) for o in order if o["what"] == "edge")
        self.keys = [e[0] for e in self.edges]
        lack = [k for k, m in moved.items() if any(m) and not any(e[1] == k for e in self.edges)]
        if lack:                                                    # 没有边界就看不出手动没动：不能当成没动
            raise ValueError(f"第 {lack} 轮手动过，可是没有记下可拦边界")
        stop = [t["text"] for t in trace if t["what"] == "paused"]
        self.halted = [(at[("told", t["n"])], x) for t, x in zip((t for t in told if t["kind"] == "paused"), stop, strict=True)]
        self.receipts = [(at[("told", t["n"])], t) for t in told]
        self._rounds()
        self._answers()

    def _rounds(self):
        """每一句归哪一轮：没开场、说了重来以后说的，归下一轮。每一轮在哪个号开始、结束。"""
        k, leaving = 1, False
        begun = {}
        for o in self.order:
            if o["round"] not in begun and o["what"] not in ("heard",):
                begun[o["round"]] = o["n"]
        for w in self.words:
            if w["round"] >= k:
                k, leaving = max(k, w["round"]), leaving and w["round"] < k + 1
            closed = w["step"] is None
            w["of"] = w["round"] + 1 if closed or any(v["round"] == w["round"] and v["kind"] in ("again", "quit") and v["who"] == "人" and v["step"] is not None and v["n"] < w["n"] for v in self.man) else w["round"]

    def _answers(self):
        """收下的每一次答复：说了哪几句，什么时候算办妥，什么时候起该说它没生效、为什么。"""
        mine, self.replies = list(self.up), []
        for q, a in enumerate(self.asks):
            if a["fate"] != "taken":
                continue
            say = a["answer"]["say"]
            parts = [mine.pop(0) for _ in say.split("，")] if say else []
            if [p["text"] for p in parts] != (say.split("，") if say else []):
                raise ValueError("上层说的和答复对不上")
            r = {"q": q, "say": say, "parts": parts, "asked": self.at("asked", q), "n": self.at("answered", q), "round": a["round"], "state": a["answer"]["state"], "good": None, "late": None, "tale": []}
            self._effect(r)
            self.replies.append(r)

    def _effect(self, r):
        """good：算办妥的号。late：真的生效了，可是人先开了口，不算办妥，那张回执的号。tale：[(从哪个号起, 没成的是哪几句, 为什么)]，没成的是空的 = 不该再说它没生效。
        中间层在 edge 那一下办，回执后到：人的话落在两者中间的，那一句办成了，不许说它没生效；没办成的，原因是中间层的原话，不是人先开口。"""
        if not r["say"]:
            return
        first = r["parts"][0]
        if first["kind"] == "cancel":
            r["good"] = first["n"]
            return
        broke, why = next(((w["n"], SPOKE if w["kind"] == "talk" else STOPPED) for w in self.man if w["n"] > r["n"] and w["kind"] in ("talk", "stop", "cancel") and not self._outside(w)), (FAR, None))
        if first["kind"] == "go" or first["text"].startswith("换成"):
            m, t = self._resolved(self.at("command", first["i"]), r["round"])
            done = t is not None and (t["kind"] == "resumed" if first["kind"] == "go" else t["kind"] == "switched" and t["text"].startswith(f"换成“{first['text'][2:]}”了"))
            if done and m < broke:
                r["good"] = m
            elif done:
                r["late"] = m
            if broke < FAR and not (done and m < broke) and (t is None or broke < m or t["kind"] in ("paused", "cancelled")):
                r["tale"].append((broke, r["say"], why))
            if t is not None and t["kind"] not in ("paused", "cancelled"):
                r["tale"] += [(m, "" if done else r["say"], None if done else t["text"])] * bool(r["tale"] or not done)
            return
        left, cause = {p["i"]: p["text"] for p in r["parts"]}, None
        events = sorted([(m, t["word"], t["kind"], t["text"]) for m, t in self.receipts if m > r["n"] and t["word"] in left] + [(broke, None, None, why)] * (broke < FAR), key=lambda v: v[0])
        for m, word, kind, text in events:
            if word is None:
                if left and cause is None:
                    cause = text
                    r["tale"].append((m, "，".join(left.values()), cause))
            elif kind in ("ok", "early"):
                if left.pop(word, None) is None:                    # 早就接了的，后来又回一声（拿稳了自动接着放），不算
                    continue
                if cause is not None:
                    r["tale"].append((m, "，".join(left.values()), cause))
                elif not left:
                    r["good"] = m
            elif kind != "void" and word in left or kind == "void" and cause is None and word in left:
                cause = text
                r["tale"].append((m, "，".join(left.values()), cause))
        if not left and r["good"] is None:
            r["late"] = events[-1][0]

    def _resolved(self, n, k):
        """第 n 号定下的一句继续、换成，中间层怎么了结的 → (回执的号, 那条回话)。定下以后头一条这几种回话就是它的：停没有回音以前不会定下新的。"""
        for m, t in self.receipts if n is not None else ():
            if m > n and t["round"] == k and t["word"] is None and t["kind"] in ("resumed", "switched", "paused", "cancelled", "no", "hint", "locked"):
                return m, t
        return None, None

    def _outside(self, w):
        """这一句说的时候这一轮还没开场，或者已经说了重来、退出：管不到这一轮的答复。"""
        return w["of"] != w["round"]

    # ---------------- 一段里有没有 ----------------
    def ran(self, a, b):
        """号在 a、b 之间的那些步，有没有手在做事的。"""
        for n, k, s in self.edges[bisect_right(self.keys, a):]:
            if n >= b:
                return False
            if s - 1 < len(self.moved.get(k, ())) and self.moved[k][s - 1]:
                return True
        return False

    def any(self, whats, a, b):
        return any(o["what"] in whats and a < o["n"] < b for o in self.order)

    def begins(self, w, end):
        """这一句从哪个号起管用：排着留给下一轮的，从那一轮开始起。"""
        return next((o["n"] - 1 for o in self.order if o["round"] >= w["of"] and o["n"] > w["n"]), end) if self._outside(w) else w["n"]

    def spoke(self, a, b):
        """上层在中间开口了没有。"""
        return any(a < w["n"] < b for w in self.up)

    def after(self, n, kinds, who=None):
        """号在 n 以后、头一句这几种话。"""
        return next((w for w in (self.man if who is None else self.words) if w["n"] > n and w["kind"] in kinds), None)

    def cleared(self, w):
        """人的这一句什么时候算了结：答过而没有说短句的，办妥了的，取消了的。"""
        out = [r["n"] for r in self.replies if r["asked"] > w["n"] and r["round"] == w["of"] and not r["say"]]
        out += [r["good"] for r in self.replies if r["asked"] > w["n"] and r["round"] == w["of"] and r["good"] is not None]
        out += [c["n"] for c in self.words if c["kind"] == "cancel" and c["n"] > w["n"]]
        return min(out, default=FAR)

    # ---------------- 查 ----------------
    def check(self, L):
        bad = []
        say = lambda rule, ok, what: None if ok else bad.append((rule, what))
        end = self.order[-1]["n"] + 1 if self.order else 0
        talks = [w for w in self.man if w["kind"] == "talk"]
        gone = [w for w in self.man if w["kind"] == "quit"]
        for w in talks:                                             # 问清再动
            a = self.begins(w, end)
            say("问清再动", not self.ran(a, next((v["n"] for v in self.up if v["n"] > a), end)), f"第 {w['i']} 句以后，上层还没说话，手动了")
        for m, t in self.receipts:                                  # 接着做有来由
            if t["kind"] != "resumed":
                continue
            m = self.keys[bisect_right(self.keys, m) - 1]           # 真的接着做的那一下
            h = next((w for w in reversed(talks) if w["n"] < m and w["of"] == t["round"]), None)
            if h is None:
                continue
            stops = [w for w in self.man if w["kind"] == "stop" and h["n"] < w["n"] < m]
            p = stops[-1]["n"] if stops else h["n"]
            if any(w["text"] == "继续" and p < w["n"] < m for w in self.up):
                continue
            go = [w for w in self.man if w["kind"] == "go" and w["n"] < m]
            done = min((r["good"] for r in self.replies if r["good"] is not None and r["asked"] > h["n"]), default=FAR)
            say("接着做有来由", bool(go) and done < (p if stops else go[-1]["n"]), f"第 {t['step']} 步接着做了，第 {h['i']} 句还没办妥")
        for w in self.words:                                        # 取消就是取消；停以后不问、不动
            if w["kind"] not in ("cancel", "stop"):
                continue
            cancel = w["kind"] == "cancel"
            rule, b = ("取消就是取消", self.after(w["n"], ("talk",))) if cancel else ("停和取消按得到", self.after(w["n"], ("talk", "go", "cancel")))
            b = min(end if b is None else b["n"], next((o["n"] for o in self.order if o["round"] > w["of"]), end))
            a = self.begins(w, end)
            say(rule, not self.any(("asked",), a, b), f"第 {w['i']} 句{w['text']}以后又问了")
            say(rule, not self.any(("command",), a, b), f"第 {w['i']} 句{w['text']}以后又下令了")
            say(rule, not self.spoke(a, b), f"第 {w['i']} 句{w['text']}以后上层又开口")
            say(rule, not self.ran(a, b), f"第 {w['i']} 句{w['text']}以后手又动了")
        self._pressed(say)
        self._someone(say, L, end)
        for q, a in enumerate(self.asks):                           # 催不作废；要走了就不收
            x, y = self.at("asked", q), self.at("answered", q)
            if x is None or y is None:
                continue
            mid = [w for w in self.man if x < w["n"] < y]
            if a["fate"] == "dropped" and a["why"] in ("number", "press") and mid and all(w["kind"] == "go" for w in mid):
                event = any(x < m < y and t["kind"] in ("done", "clear", "ask", "handback", "cancelled", "secure", "locked") for m, t in self.receipts)
                say("催不作废", event, f"第 {q} 次问，只因为人说继续就作废了")
            if a["fate"] in ("taken", "used_up", "invalid", "failed"):
                say("要走了就不收不发", not any(w["kind"] != "go" for w in mid) and not self.any(("away",), x, y), f"第 {q} 次问出去以后人又说了话、按了退出，答复还是收了")
        for o in self.order:
            if o["what"] == "asked":
                say("要走了就不收不发", not any(w["n"] < o["n"] and w["round"] == o["round"] and w["step"] is not None for w in self.man if w["kind"] in ("again", "quit")) and not any(v["what"] == "away" and v["n"] < o["n"] for v in self.order) and not any(w["n"] < o["n"] for w in gone), f"第 {o['ref']} 次问：已经要走了还发")
                last = [w for w in self.man if w["n"] < o["n"] and w["of"] == o["round"]]
                say("要走了就不收不发", not last or last[-1]["kind"] not in ("stop", "cancel"), f"第 {o['ref']} 次问：人刚喊了停、取消，还是发了")
        for o in self.order:                                        # 办妥对得上
            if o["what"] == "settled":
                r = next((r for r in self.replies if [p["i"] for p in r["parts"]] == o["ref"]), None)
                say("办妥对得上", r is not None and r["good"] is not None and r["good"] < o["n"] and not any(r["good"] < v["n"] < o["n"] for v in self.order), f"第 {o['ref']} 句算成办妥，回执对不上")
        marked = [o["ref"] for o in self.order if o["what"] == "settled"]
        for r in self.replies:
            say("办妥对得上", r["good"] is None or r["say"] == "取消" or [p["i"] for p in r["parts"]] in marked, f"第 {r['q']} 次答的生效了，没有算办妥")
        for q, a in enumerate(self.asks):
            self._text(say, q, a)
        self._locked(say)
        return sorted(set(bad)), self._free()

    def _pressed(self, say):
        """一轮开着的时候说的停、取消，都真的按下去；旧的一轮手上没有活、后面又排着要做的，可以不按。"""
        hit = {o["ref"] for o in self.order if o["what"] == "pressed"}
        for w in self.man:
            if w["kind"] not in ("stop", "cancel") or w["step"] is None or w["i"] in hit:
                continue
            shut = any(t["kind"] == "bye" and m < w["n"] and t["round"] == w["round"] for m, t in self.receipts)
            queue = [v for v in self.man if v["of"] == w["of"] and v["of"] != v["round"] and v["n"] < w["n"]]
            last = max((v["n"] for v in queue if v["kind"] == "cancel"), default=-1)
            idle = any(v["kind"] == "talk" and v["n"] > last for v in queue) and self._idle(w)
            say("停和取消按得到", shut or self._outside(w) and idle, f"第 {w['i']} 句{w['text']}没有按下去")

    def _idle(self, w):
        """那一刻手上没有活：刚走完的那一步不在做事，也没有定下还没接手的。"""
        s, M = w["step"], self.moved.get(w["round"], ())
        sent = [o["n"] for o in self.order if o["what"] == "command" and o["n"] < w["n"] and o["round"] == w["round"]]
        return not (s and s - 1 < len(M) and M[s - 1]) and not (sent and not any(m > sent[-1] and m < w["n"] for m, _ in self.receipts))

    def _someone(self, say, L, end):
        """最后一句是继续或者改口的：从听见算起 3 倍答复步数加 20 步以内有人管。"""
        if not self.man or self.man[-1]["kind"] not in ("go", "talk"):
            return
        z = self.man[-1]
        k, s0 = z["of"], 0 if self._outside(z) else z["step"]
        late = s0 + 3 * L + 20
        ok = lambda o: o["n"] > z["n"] and (o["round"] == k and o["step"] <= late or o["round"] == z["round"] != k)
        row = {(o["what"], o["ref"]): o for o in self.order if not isinstance(o["ref"], list)}
        cut = lambda a, b: any(w["kind"] != "go" for w in self.man if a < w["n"] < b)      # 中间人又说了别的：那一问、那一句已经不是它催的了
        for r in self.replies:
            if ok(row[("answered", r["q"])]) and (r["asked"] > z["n"] or z["kind"] == "go" and not cut(r["asked"], z["n"])):      # 听见以后才问的；或者催的就是还在外面的这一问
                return
            done = r["good"] or r["late"]                           # 催的是正等生效的这一句：真的生效了才算。在它以前就生效了的是旧事
            if z["kind"] == "go" and r["say"] and r["say"] != "取消" and r["n"] < z["n"] and done and ok(self.order[done]) and not cut(r["n"], z["n"]):
                return
        if any(a["fate"] == "used_up" and ok(row[("answered", q)]) for q, a in enumerate(self.asks) if ("answered", q) in row):
            return
        m, _ = self._resolved(self.at("command", z["i"]), k)        # 回了话：直接回这一句的，或者它往下传以后中间层回它的那一条
        if m is not None and ok(self.order[m]) or any(t["word"] == z["i"] and t["kind"] in ("no", "closed") and ok(self.order[n]) for n, t in self.receipts):
            return
        if any(ok(o) and self.voiced[o["ref"]]["who"] == "程序" and self.voiced[o["ref"]]["kind"] in ("bad_twice", "no_line", "used_up", "same_twice", "locked") for o in self.order if o["what"] == "voiced"):
            return
        if any(w["kind"] in ("again", "quit") and w["of"] == k and w["n"] < z["n"] for w in self.man) or any(o["what"] == "away" for o in self.order):
            return                                                  # 已经要走了，不归这一条
        say("一定有人管", False, f"最后一句“{z['text']}”，{late - s0} 步里没有人管")

    def _text(self, say, q, a):
        """问话的文字：3.8 的两种话、3.9 那一句，该写的写了，不该写的没写。"""
        lines, p, k = a["text"].split("\n"), self.at("asked", q), a["round"]
        if p is None:
            return
        old, new = [x[len(WAITING):] for x in lines if x.startswith(WAITING)], [x[len("The person said: "):] for x in lines if x.startswith("The person said: ")]
        live = [w["text"] for w in self.man if w["kind"] == "talk" and w["of"] == k and w["n"] < p < self.cleared(w)]
        say("重问写清", old == [x for x in live if x not in new], f"第 {q} 次问：还没办妥的原话不对")
        before = [r for r in self.replies if r["round"] == k and r["n"] < p]
        r = before[-1] if before else None
        cut = r is not None and any(w["kind"] == "cancel" and r["n"] < w["n"] < p for w in self.words)
        last = next((v for v in reversed(r["tale"]) if v[0] < p), (None, "", None)) if r is not None and not cut else (None, "", None)      # 到发问为止，那一句是怎么个没成法
        want = bool(last[1])
        got = [m for m in map(LOST.match, lines) if m]
        say("重问写清", len(got) == int(want), f"第 {q} 次问：没生效的那一句，该写没写，或者不该写写了")
        if want and len(got) == 1:
            what, why, on = got[0].groups()
            say("重问写清", (what, why) == last[1:], f"第 {q} 次问：没生效的是哪一句、为什么，写错了")
            halt = [x for n, x in self.halted if n < p]
            say("重问写清", on == (NAMES.get(halt[-1], halt[-1]) if "继续" in a["can"] else None), f"第 {q} 次问：手上还是哪一件，写错了")
        H, s = self.hands.get(k, ()), a["step"]
        grip = a["can"] == ["取消"] and 0 < s <= len(H) and bool(H[s - 1])
        say("可能锁住那句", (GRIP in lines) == grip, f"第 {q} 次问：可能锁住那一句，该写没写，或者不该写写了")

    def _locked(self, say):
        """锁住以后人说继续、说新话，都回一声。"""
        shut = {}
        for m, t in self.receipts:
            if "锁住了，只能重来" in t["text"]:
                shut.setdefault(t["round"], m)
        for j, w in enumerate(self.man):
            n = shut.get(w["round"])
            if n is None or w["n"] < n or w["kind"] not in ("go", "talk") or self._outside(w) or any(t["kind"] == "bye" and m < w["n"] and t["round"] == w["round"] for m, t in self.receipts):
                continue
            b = self.man[j + 1]["n"] if j + 1 < len(self.man) else FAR
            say("锁住有回声", any(o["what"] == "voiced" and w["n"] < o["n"] < b and self.voiced[o["ref"]]["kind"] == "locked" for o in self.order), f"第 {w['i']} 句：锁住了，没有回一声")

    def _free(self):
        """听见的时候可拦边界已经过了、那一步手又在做事的，有几步。"""
        ends, n = {(o["round"], o["ref"]): o["n"] for o in self.order if o["what"] == "stepped"}, 0
        for m, k, s in self.edges:
            e = ends.get((k, s))
            n += e is not None and s - 1 < len(self.moved.get(k, ())) and bool(self.moved[k][s - 1]) and any(m < w["n"] < e and w["kind"] in ("talk", "stop", "cancel") for w in self.man)
        return n
