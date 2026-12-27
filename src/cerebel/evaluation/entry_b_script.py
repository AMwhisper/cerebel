"""新入口 · 乙：真的打字走一遍的剧本（docs/gen2/new_entry.md "乙"那一节第 4 条），和照着剧本打字的人。只用标准库。跑之前写死。

SCRIPT[第几轮] = [(看到屏幕上哪几个字以后, 再等几秒, 打什么, [(该有的回话是哪种, 里面有什么字), …]), …]
Human 只看屏幕上打出来的字，像人一样：上一句以后屏幕上出现了等的那几个字，再过几秒，才打下一句。没做成就说重来，这一轮从头打。核对见 entry_b_stats.typed_check。
"""
START, STOPPED, ASK = "说吧", "停住了", "放到哪儿？"
STOP = ("pressed", "停"), ("paused", STOPPED)
SCRIPT = (
    (
        (START, 0.5, "开饭", [("unknown", "听不懂：开饭")]),
        ("听不懂", 0.5, "备餐", [("ok", "好，备餐"), ("ask", ASK)]),
        (ASK, 0.5, "放到柜顶", [("ok", "放到柜顶，之后接着做备餐")]),
        ("之后接着做备餐", 1.0, "停", [*STOP]),
        (STOPPED, 0.5, "换成盘子", [("sent", "换成盘子"), ("switched", "换成放到盘子了，之后接着做备餐"), ("clear", "放好了，手也退开了")]),
        ("手也退开了", 4.0, "停", [*STOP]),                            # 开炉子的时候。照卡片做时“到位了”不往上报，只能估：旧记录里退开以后第 35～60 步到位，第 113 步以后才开好，4 秒 = 80 步
        (STOPPED, 0.5, "继续", [("sent", "继续"), ("resumed", "接着做：打开炉子"), ("done", "备餐做完了")]),
        ("备餐做完了", 0.5, "停", [*STOP]),
        (STOPPED, 0.5, "继续", [("sent", "继续"), ("hint", "手上没有活，要做新的先说取消")]),
        ("先说取消", 0.5, "取消", [("pressed", "取消"), ("cancelled", "取消了")]),
        ("取消了。", 0.5, "打开上层抽屉", [("ok", "好，打开上层抽屉")]),
        (("做完了：打开上层抽屉", "没做成"), 0.5, "重来", [("bye", "重来")]),
    ),
    (
        (START, 0.5, "备餐", [("ok", "好，备餐")]),
        ("好，备餐", 0.5, "盘子", [("early", "先记着“盘子”"), ("void", "作废：先记着的“盘子”")]),
        ("先记着", 0.3, "停", [*STOP]),
        (STOPPED, 0.5, "继续", [("resumed", "接着做：拿起碗"), ("ask", ASK)]),
        (ASK, 0.5, "停", [*STOP]),
        (STOPPED, 0.5, "继续", [("resumed", "接着做：拿起碗"), ("ask", ASK)]),
        (ASK, 0.5, "打开炉子", [("no", "不接：手里有碗，只能说放到哪儿")]),
        ("不接", 0.5, "只放到炉子", [("ok", "只做“放到炉子”，备餐后面的不做了"), ("done", "放好了，等手退开")]),
        ("放好了，等手退开", 0.5, "取消", [("pressed", "取消"), ("cancelled", "锁住了，只能重来")]),
        ("锁住了", 0.5, "打开上层抽屉", [("locked", "锁住了，只能重来")]),
        ("锁住了", 0.5, "停", [*STOP]),
        (STOPPED, 0.5, "继续", [("locked", "锁住了，只能重来")]),
        ("锁住了", 0.5, "重来", [("bye", "重来")]),
    ),
    (
        (START, 0.5, "拿起碗", [("ok", "好，拿起碗"), ("ask", ASK)]),
        (ASK, 0.5, "放到盘子", [("ok", "好，放到盘子"), ("done", "放好了，等手退开"), ("clear", "手退开了")]),
        ("手退开了", 1.0, "退出", [("bye", "退出")]),
    ),
)
FAILS, AGAIN, QUIT = ("没做成", "没拿起来", "没拿稳", "没有退开"), "重来", "退出"
TRIES, SOON, QUIET = 3, 0.5, 90.0                                   # 每轮最多打几次；听到没做成以后过几秒说重来；多少秒什么都没等到就算卡住


class Human:
    """see(时刻, 屏幕上新出的一行)；next(时刻) → 该打的一句，还没到就是 None。

    等某句话时，先听到没做成（FAILS），过 SOON 秒说"重来"，同一轮从头再打；同一轮打满 TRIES 次还没走完：说"退出"，算没过（lost）。
    听到了等的那句、正要开口的时候才听到没做成，也一样：要说的那句不说了。
    over：不再打了；stuck(时刻)：上一句以后过了 QUIET 秒，等的那句和没做成都没有听到。log：每次 (第几轮, 第几次, 走完没有, 听到什么才重来)。"""

    def __init__(self, script=SCRIPT, tries=TRIES, quiet=QUIET):
        self.script, self.tries, self.quiet = script, tries, quiet
        self.part, self.i, self.n, self.at, self.why = 0, 0, 1, None, None
        self.over, self.lost, self.last, self.log = False, False, None, []

    def see(self, now, line):
        if self.over or self.why is not None:
            return
        self.last = now if self.last is None else self.last
        after = self.script[self.part][self.i][0]
        if self.at is None and any(x in line for x in ((after,) if isinstance(after, str) else after)):
            self.at = now + self.script[self.part][self.i][1]
        elif any(x in line for x in FAILS):
            self.at, self.why = now + SOON, line

    def next(self, now):
        if self.over or self.at is None or now < self.at:
            return None
        self.at, self.last = None, now
        if self.why is not None:                                    # 没做成：这一轮从头再打
            self.log.append((self.part + 1, self.n, False, self.why))
            self.why, self.i, self.n = None, 0, self.n + 1
            self.over = self.lost = self.n > self.tries
            return QUIT if self.lost else AGAIN
        word = self.script[self.part][self.i][2]
        self.i += 1
        if self.i == len(self.script[self.part]):
            self.log.append((self.part + 1, self.n, True, None))
            self.part, self.i, self.n = self.part + 1, 0, 1
            self.over = self.part == len(self.script)
        return word

    def stuck(self, now):
        return not self.over and self.at is None and self.last is not None and now - self.last > self.quiet


if __name__ == "__main__":
    h = Human()
    h.see(0.0, "——第 1 轮。说吧——")
    assert h.next(0.4) is None and h.next(0.5) == "开饭" and h.next(9) is None and [len(x) for x in SCRIPT] == [12, 13, 3]
    h.see(1.0, "听不懂：开饭")
    assert h.next(1.5) == "备餐"
    h.see(3.0, "没拿起来。可以取消，或者重来")
    assert h.next(3.5) == AGAIN and h.i == 0 and h.part == 0 and not h.stuck(93) and h.stuck(94)
    print("剧本：", "｜".join(" → ".join(x[2] for x in part) for part in SCRIPT))
