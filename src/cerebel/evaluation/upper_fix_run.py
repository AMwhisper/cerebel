"""补停、继续、取消（U 补）怎么跑一局：甲的重放，丁的 A、B、C。装配、记录、收尾都用 U 的（upper_run.py）。本模块不载入 LIBERO。"""
import json

from cerebel.evaluation import upper_fix_plan as fx
from cerebel.evaluation import upper_flow as uf
from cerebel.evaluation import upper_run as ur

WINE = "做完了：把酒瓶放到柜顶"
NEED = {p: no for p, no, _ in fx.SIXTEEN}


class Edges:
    """加在 Director 的子类前面：把中间层取走停、取消的那一下包一层，记进先后。每步 act 开头一次，收工的 drain 里还有一次。
    先拿传话那把锁，记一笔，再进中间层自己的锁，和人说话那条路的次序一样。只记，不改行为；正式的程序不包。"""
    walked = None                                                   # 刚走完的是第几步

    def start(self, task):
        mid, self.walked = self.mid, None
        take = type(mid)._boundary.__get__(mid)

        def boundary():
            with self._key:
                self._mark("edge", mid.step + 1)
                take()
        mid._boundary = boundary
        return super().start(task)

    def walk(self):
        n = self.mid.step
        if self.walked != n:
            self.walked = n
            with self._key:
                self._mark("stepped", n)

    def on_event(self, ev):
        self.walk()
        return super().on_event(ev)

    def on_tick(self, step):
        self.walk()
        return super().on_tick(step)


class Played(Edges, ur.Played):
    """上层指挥的一局，多记可拦边界。"""


class Keep(uf.Canned):
    """重放，另把指定的那一次问的整份请求存下来。"""

    def __init__(self, asks, no):
        super().__init__(asks)
        self.no, self.kept = no, None

    def send(self, q, step):
        if q.no == self.no:
            self.kept = {"no": q.no, "step": step, "system": q.system, "history": uf.as_history(q.history), "text": q.text, "images": [u for _, u in q.frames], "schema": q.schema, "can": list(q.can)}
        super().send(q, step)


class Talker(ur.Person):
    """照 t["cues"] 说话：[从那个时候起第几步, 说什么]。spoken 里另记说的时候上层是不是还在想。话没说完以前不收尾。"""

    def __init__(self, t):
        super().__init__({**t, "talk": None})
        self.lines, self.begun = t["cues"], False

    def reached(self, up, step):
        if self.t["group"] == "C":
            return any(x["kind"] == "done" and x["text"] == WINE and x["step"] == step for x in up.told)
        text, took = up.took(step)
        return text == ur.TEXT_OF[ur.plan.PUTTING] and took == fx.TOOK

    def tick(self, up, step):
        if not self.begun and self.reached(up, step):
            self.begun, self.at = True, {k: step + n for k, (n, _) in enumerate(self.lines)}
        for k, s in list(self.at.items()):
            if step >= s:
                del self.at[k]
                thinking = up.out_q is not None
                self.say(up, step, self.lines[k][1], self.lines[k][1])
                self.spoken[-1]["thinking"] = thinking

    def taken(self, up, a, step):
        return bool(self.at)


def replay(scene, kit, root, t, init, goals, asks):
    """甲的一局 → (结果, 数组, 逐步记录, 那一次问的整份请求或者空)。"""
    box = []

    def speak(t, rig, eye, sc, out, asks):
        up = Played(rig.words, Keep(asks, NEED.get(t["src"])), uf.Frames(sc), Talker(t) if "cues" in t else ur.Person(t), eye)
        uf.one_lock(rig, up)
        up.hear(t["words"][0])
        up.look = lambda: uf.look_of(rig)
        box.append(up)
        return up
    r, full, log = ur.play_new(scene, kit, root, t, init, goals, None, asks, speak=speak)
    return {**r, "order": ur.plain(box[0].order)}, full, log, box[0].desk.kept


def talk(scene, kit, root, t, init, goals, outlet):
    """丁的一局。"""
    box = []

    def speak(t, rig, eye, sc, out, asks):
        up = Played(rig.words, uf.Live(out, t["path"]), uf.Frames(sc), Talker(t), eye)
        uf.one_lock(rig, up)
        up.hear(t["words"][0])
        up.look = lambda: uf.look_of(rig)
        box.append(up)
        return up
    r, full, log = ur.play_new(scene, kit, root, t, init, goals, outlet, None, speak=speak)
    return {**r, "order": ur.plain(box[0].order)}, full, log


def reached(meta):
    """人说出第一句了没有：走没走到那个时候。"""
    return bool(meta["spoken"])


# ======================================================================
# 走一小遍用的假模型：真的出口、真的账，传输层是假的
# ======================================================================
def sensible(texts, can):
    """照人的意思答一句。texts：从头到现在的每一次问话；只看文字和能说的。"""
    lines = [x for t in texts for x in t.split("\n")]
    said, low = [x.split("said: ", 1)[1] for x in lines if "The person said: " in x], "\n".join(x for x in lines if x.startswith("The lower layer"))
    where, say = "盘子" if set(said) & set(fx.TURNS) else "炉子", lambda x: ur.Parrot.answer(x, "working")
    if ("酒" in said[0] or "wine" in said[0].lower()) and WINE not in low:
        first = ["把酒瓶放到柜顶", "继续"]
    elif "手退开了" in low:
        if "做完了：打开炉子" in low or "酒" in said[0] or "wine" in said[0].lower():
            return ur.Parrot.answer("", "done")
        first = ["打开炉子", "继续", "换成打开炉子"]
    else:
        first = [f"换成放到{where}", f"放到{where}", f"拿起碗，放到{where}", "继续", "换成拿起碗"]
    x = next((x for x in (*first, "取消") if x in can), None)
    return say(x) if x else ur.Parrot.answer("", "waiting", "other", "？")


def fake_outlet(till, kind="fix"):
    """每次算 1.8 秒。"""
    from cerebel.evaluation.upper_synth import served
    ticks = iter(range(10**9))

    def answer(sent):
        texts = [m["content"] if isinstance(m["content"], str) else m["content"][0]["text"] for m in sent["input"] if m["role"] == "user"]
        return sensible(texts, sent["text"]["format"]["schema"]["properties"]["say"]["enum"])
    return uf.Outlet(till, kind, http=served(answer=answer, model=uf.MODEL), clock=lambda: 1.8 * next(ticks))


if __name__ == "__main__":
    t = fx.one("C", 0, 0)
    print(json.dumps({k: t[k] for k in ("path", "seed", "start", "words", "cues")}, ensure_ascii=False))
