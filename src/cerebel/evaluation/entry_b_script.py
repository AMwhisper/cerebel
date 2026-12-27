"""新入口 · 乙：真的打字走一遍的剧本（docs/gen2/new_entry.md "乙"那一节第 4 条），和照着剧本打字的人。只用标准库。跑之前写死。

SCRIPT[第几轮] = [(看到屏幕上哪几个字以后, 再等几秒, 打什么, [(该有的回话是哪种, 里面有什么字), …]), …]
Human 只看屏幕上打出来的字，像人一样：上一句以后屏幕上出现了等的那几个字，再过几秒，才打下一句。核对见 entry_b_stats.typed_check。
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
WANT = [[(word, *due) for _, _, word, due in part] for part in SCRIPT]


class Human:
    """see(时刻, 屏幕上新出的一行)；next(时刻) → 该打的一句，还没到就是 None。over：都打完了。"""

    def __init__(self, script=SCRIPT):
        self.lines, self.i, self.at = [x for part in script for x in part], 0, None

    over = property(lambda self: self.i >= len(self.lines))

    def see(self, now, line):
        if not self.over and self.at is None:
            after = self.lines[self.i][0]
            if any(x in line for x in ((after,) if isinstance(after, str) else after)):
                self.at = now + self.lines[self.i][1]

    def next(self, now):
        if self.over or self.at is None or now < self.at:
            return None
        self.i, self.at = self.i + 1, None
        return self.lines[self.i - 1][2]


if __name__ == "__main__":
    h = Human()
    h.see(0.0, "——第 1 轮。说吧——")
    assert h.next(0.4) is None and h.next(0.5) == "开饭" and h.next(9) is None and [len(x) for x in SCRIPT] == [12, 13, 3]
    print("剧本：", "｜".join(" → ".join(x[2] for x in part) for part in SCRIPT))
