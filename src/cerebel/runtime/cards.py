"""中层记忆：技能卡片（设计见 docs/gen2/skill_memory.md 第 3 节）。一张卡片一个 JSON 文件，人能读、能改、能删；存、读、核、引用、念出来都在这里。

    store = CardStore(目录)
    store.save(from_form("rule-1", [("put the bowl on the stove", "把碗放到炉子上"), ("turn on the stove", "打开炉子")], order="must", if_done="skip"))
    print(store.say("rule-1"))                       # 教完当场念一遍
    plan = store.resolve("rule-1", atoms)             # 执行之前：查、核、把引用摊开 → Plan；不能执行就抛 CardError（kind 说明是哪一种）

卡片的每一项都带来源（SOURCES）：老师说的、通用规则、做过才知道、未知。没说的写"未知"，不替老师填。
  steps       [{do 原子指令 或 use 引用的卡片名（可带 @版本）, as 念出来的话, mode, source}]
              mode：achieve = 使它成立（已成立就跳过）；redo = 这次要做一遍
  order       must 必须按写的先后 / any 都行 / unknown 未知
  if_done     skip（其中一件已经做好：跳过，做另一件）
  on_lost     stop（做成的那件后来丢了：停下，告诉你）
  on_timeout  by_order（超时：按 order 处理，见 skills.py）
  hand        开始前、做完时手里有没有东西；现在没有可靠的判断办法，一律未知
  tried       试过的范围；连同当时自己和所引用卡片的内容摘要一起记，内容变了就作废
版本：改内容（回答问题写回）加一；记"试过的范围"不改版本。名字后面写 @版本 的，与文件里的版本不同就拒绝。
引用：卡片里可以引用别的卡片，用到时才去读，所以换掉被引用的卡片，外层跟着变。绕圈引用拒绝；有引用时，内外的顺序都必须是 must（别的组合没有定义，执行前报错）。

格式 2：带空位的卡片（设计见 docs/gen2/pick_wait.md 第 3 节），slot_form 写、resolve_slots 读，由 pickwait.SlotMiddle 执行。先后固定，不能引用，也不能被引用：
  steps       拿起并停住 {hold, as} → 问一句 {ask, options {人说的话: 原子指令}, as} → 放到你说的地方 {put: answer, as} → 之后要做的 {do, as} …，都带 source
  carrier     拿起时给策略的那句话（value）和它念出来的话（as）
  on_unsure   stop（没把握拿稳、超时：停下，告诉你）
  on_unknown  ask_again（说了不在里面的地方：不动，再问一次）
格式 1 的执行器拿到这种卡片，报 bad_card。
"""
import hashlib
import json
import os
import re
from dataclasses import dataclass, field
from pathlib import Path

FORMAT, SLOT_FORMAT = 1, 2
TEACHER, GENERAL, TRIED, UNKNOWN = SOURCES = ("老师说的", "通用规则", "做过才知道", "未知")
ACHIEVE, REDO = "achieve", "redo"
MUST, ANY, ASK = "must", "any", "unknown"
NAME = re.compile(r"[a-z][a-z0-9_-]*")
MODES = {ACHIEVE: "使它成立", REDO: "这次要做一遍"}
# 每一项允许的（取值, 来源）
ALLOWED = {
    "order": {(MUST, TEACHER), (ANY, TEACHER), (ASK, UNKNOWN)},
    "if_done": {("skip", TEACHER), ("skip", GENERAL)},
    "on_lost": {("stop", GENERAL), ("stop", TEACHER)},
    "on_timeout": {("by_order", GENERAL)},
    "hand": {(None, UNKNOWN)},
}
FIELDS = ("format", "name", "version", "steps", *ALLOWED, "tried")
SLOT_FIELDS = ("format", "name", "version", "steps", "carrier", "on_unsure", "on_unknown")
SLOT_RULES = {"on_unsure": ("stop", "没把握拿稳、超时：停下，告诉你"), "on_unknown": ("ask_again", "说了不在里面的地方：不动，再问一次")}


class CardError(Exception):
    """卡片不能用。kind：unknown_skill 没有这张卡片 / version_mismatch 版本对不上 / missing_skill 缺了要用的技能 / cycle 绕圈引用自己 / bad_card 内容不对。"""

    def __init__(self, kind, text):
        super().__init__(text)
        self.kind, self.text = kind, text


@dataclass(frozen=True)
class Step:
    do: str
    say: str
    mode: str


@dataclass(frozen=True)
class Plan:
    """可以直接执行的内容：引用已经摊开。cards：用到的每张卡片 {名字: (版本, 文件的 SHA-256)}，第一个是它自己。"""
    name: str
    version: int
    steps: tuple
    order: str
    cards: dict = field(default_factory=dict)


@dataclass(frozen=True)
class SlotPlan:
    """带空位的卡片，可以直接执行的内容。options：{人说的话: 原子指令}；then：放好之后依次做的原子指令。"""
    name: str
    version: int
    hold: str
    question: str
    options: dict
    then: tuple
    carrier: str
    cards: dict = field(default_factory=dict)


# ======================================================================
# 写和核
# ======================================================================
def from_form(name, steps, order=None, if_done=None, version=1):
    """填表教：没填的不替老师填。steps：[(原子指令, 念出来的话) 或 (…, mode)]；引用别的卡片写成 "@rule-1"。"""
    rows = []
    for s in steps:
        do, say, mode = (*s, ACHIEVE)[:3]
        rows.append({("use" if do.startswith("@") else "do"): do.lstrip("@"), "as": say, "mode": mode, "source": TEACHER})
    one = lambda v, s: {"value": v, "source": s}
    return {"format": FORMAT, "name": name, "version": version, "steps": rows,
            "order": one(ASK, UNKNOWN) if order is None else one(order, TEACHER),
            "if_done": one("skip", GENERAL if if_done is None else TEACHER),
            "on_lost": one("stop", GENERAL), "on_timeout": one("by_order", GENERAL), "hand": one(None, UNKNOWN),
            "tried": {"value": None, "source": TRIED, "with": {}}}


def slot_form(name, hold, ask, put, then, carrier, version=1):
    """填表教一张带空位的卡片。hold：(拿起的那句, 念出来的话)；ask：(问句, {人说的话: 原子指令})；put：念出来的话；then：[(原子指令, 念出来的话)]；carrier：(给策略的那句话, 念出来的话)。"""
    q, options = ask
    rows = [{"hold": hold[0], "as": hold[1]}, {"ask": q, "options": dict(options), "as": f"问：{q}（{'、'.join(options)}）"}, {"put": "answer", "as": put}, *({"do": d, "as": a} for d, a in then)]
    return {"format": SLOT_FORMAT, "name": name, "version": version, "steps": [{**r, "source": TEACHER} for r in rows], "carrier": {"value": carrier[0], "as": carrier[1], "source": GENERAL},
            **{k: {"value": v, "source": GENERAL} for k, (v, _) in SLOT_RULES.items()}}


def _validate_slots(card, name, bad):
    if set(card) != set(SLOT_FIELDS):
        bad(f"缺项 {[k for k in SLOT_FIELDS if k not in card]}，多出 {sorted(set(card) - set(SLOT_FIELDS))}")
    if not isinstance(card["name"], str) or not NAME.fullmatch(card["name"]) or (name is not None and card["name"] != name):
        bad(f"名字 {card['name']!r} 与文件名不同，或者写法不对")
    if type(card["version"]) is not int or card["version"] < 1:
        bad(f"版本 {card['version']!r}")
    word = lambda v: isinstance(v, str) and bool(v)
    steps = card["steps"]
    if not isinstance(steps, list) or len(steps) < 3 or not all(isinstance(s, dict) for s in steps):
        bad("要有拿起、问、放三件")
    for i, (s, keys) in enumerate(zip(steps, ({"hold"}, {"ask", "options"}, {"put"}, *[{"do"}] * (len(steps) - 3))), 1):
        if set(s) != keys | {"as", "source"} or not all(word(v) for k, v in s.items() if k != "options"):
            bad(f"第 {i} 件缺项、多项、有空项，或者先后不对")
        if s["source"] != TEACHER:
            bad(f"第 {i} 件的来源 {s['source']!r}，应为“{TEACHER}”")
    o = steps[1]["options"]
    if not isinstance(o, dict) or not o or not all(word(v) for kv in o.items() for v in kv) or len(set(o.values())) != len(o):
        bad("能选的地方写得不对")
    if steps[2]["put"] != "answer":
        bad(f"第 3 件要放到 {steps[2]['put']!r}，应为 'answer'")
    if len({s["do"] for s in steps[3:]} | set(o.values())) != len(o) + len(steps) - 3:
        bad("同一件事出现了两次")
    c = card["carrier"]
    if not isinstance(c, dict) or set(c) != {"value", "as", "source"} or not all(map(word, c.values())) or c["source"] not in (GENERAL, TEACHER):
        bad("拿起碗的办法写得不对")
    for k, (v, _) in SLOT_RULES.items():
        if not isinstance(card[k], dict) or card[k] not in ({"value": v, "source": GENERAL}, {"value": v, "source": TEACHER}):
            bad(f"{k} 的取值或来源不对")
    return card


def validate(card, name=None):
    """内容不对就抛 CardError("bad_card")，说清是哪一项。"""
    def bad(text):
        raise CardError("bad_card", f"卡片 {name or '?'}：{text}")
    if not isinstance(card, dict):
        bad("不是一张卡片")
    if type(card.get("format")) is int and card["format"] == SLOT_FORMAT:
        return _validate_slots(card, name, bad)
    miss, more = [k for k in FIELDS if k not in card], sorted(set(card) - set(FIELDS))
    if miss or more:
        bad(f"缺项 {miss}，多出 {more}")
    if card["format"] != FORMAT:
        bad(f"格式 {card['format']!r}，应为 {FORMAT}")
    if not isinstance(card["name"], str) or not NAME.fullmatch(card["name"]) or (name is not None and card["name"] != name):
        bad(f"名字 {card['name']!r} 与文件名不同，或者写法不对")
    if type(card["version"]) is not int or card["version"] < 1:
        bad(f"版本 {card['version']!r}")
    if not isinstance(card["steps"], list) or not card["steps"]:
        bad("没有要做的事")
    for i, s in enumerate(card["steps"], 1):
        if not isinstance(s, dict) or set(s) not in ({"do", "as", "mode", "source"}, {"use", "as", "mode", "source"}):
            bad(f"第 {i} 件缺项或多项")
        if not all(isinstance(v, str) and v for v in s.values()):
            bad(f"第 {i} 件有空项")
        if s["mode"] not in MODES or ("use" in s and s["mode"] != ACHIEVE):
            bad(f"第 {i} 件的做法 {s['mode']!r}")
        if s["source"] != TEACHER:
            bad(f"第 {i} 件的来源 {s['source']!r}，应为“{TEACHER}”")
    for k, ok in ALLOWED.items():
        v = card[k]
        if not isinstance(v, dict) or set(v) != {"value", "source"}:
            bad(f"{k} 缺项或多项")
        if not all(x is None or isinstance(x, str) for x in v.values()) or (v["value"], v["source"]) not in ok:
            bad(f"{k} 的取值 {v['value']!r} 或来源 {v['source']!r} 不对")
    t = card["tried"]
    if not isinstance(t, dict) or set(t) != {"value", "source", "with"} or t["source"] != TRIED or not isinstance(t["with"], dict) or (t["value"] is None) != (not t["with"]):
        bad("“试过的范围”写得不对")
    return card


def content_digest(card):
    """内容摘要：除"试过的范围"以外的全部。"""
    return hashlib.sha256(json.dumps({k: v for k, v in card.items() if k != "tried"}, ensure_ascii=False, sort_keys=True).encode()).hexdigest()


def split_ref(ref):
    """"rule-1" 或 "rule-1@2" → (名字, 版本或 None)；写法不对的当成没有这张卡片。"""
    name, at, v = ref.partition("@")
    if not NAME.fullmatch(name) or (at and not v.isdigit()):
        raise CardError("unknown_skill", f"不认识“{ref}”")
    return name, int(v) if at else None


class CardStore:
    """一个目录，每张卡片一个文件 <名字>.json。每次用到都重新读文件：磁盘上的就是全部的记忆。"""

    def __init__(self, root):
        self.root = Path(root)

    def path(self, name):
        return self.root / f"{split_ref(name)[0]}.json"

    def names(self):
        return sorted(p.stem for p in self.root.glob("*.json"))

    def get(self, ref):
        """→ (卡片, 文件的 SHA-256)。"""
        name, want = split_ref(ref)
        p = self.path(name)
        if not p.exists():
            raise CardError("unknown_skill", f"不认识“{name}”：没有这张卡片")
        raw = p.read_bytes()
        try:
            card = json.loads(raw)
        except ValueError:
            raise CardError("bad_card", f"卡片 {name}：不是合法的 JSON") from None
        validate(card, name)
        if want is not None and card["version"] != want:
            raise CardError("version_mismatch", f"要的是 {name} 第 {want} 版，手上是第 {card['version']} 版")
        return card, hashlib.sha256(raw).hexdigest()

    def save(self, card):
        validate(card, card.get("name"))
        self.root.mkdir(parents=True, exist_ok=True)
        p, tmp = self.path(card["name"]), self.root / f".{card['name']}.tmp"
        tmp.write_text(json.dumps(card, ensure_ascii=False, indent=1) + "\n")
        os.replace(tmp, p)                                          # 写完才改名：断电也不会留下半张卡片
        return p

    def delete(self, name):
        self.path(name).unlink()

    # ---------------- 引用 ----------------
    def _walk(self, ref, trail, cards, atoms):
        name, _ = split_ref(ref)
        if name in trail:
            raise CardError("cycle", "绕圈引用自己：" + " → ".join((*trail, name)))
        try:
            card, sha = self.get(ref)
        except CardError as e:
            if trail and e.kind == "unknown_skill":
                raise CardError("missing_skill", f"{trail[-1]} 要用的“{name}”没有") from None
            raise
        if card["format"] == SLOT_FORMAT:
            raise CardError("bad_card", f"卡片 {name} 带空位：不能这样执行，也不能被引用")
        cards[name] = (card["version"], sha)
        out = []
        for s in card["steps"]:
            if "use" in s:
                inner, sub = self._walk(s["use"], (*trail, name), cards, atoms)
                if card["order"]["value"] != MUST or inner["order"]["value"] != MUST:
                    raise CardError("bad_card", f"卡片 {name}：引用了别的卡片时，内外的顺序都要是“必须”")
                out += sub
            elif atoms is not None and s["do"] not in atoms:
                raise CardError("missing_skill", f"{name} 要用的“{s['do']}”不会做")
            else:
                out.append(Step(s["do"], s["as"], s["mode"]))
        return card, out

    def resolve(self, ref, atoms=None):
        """→ Plan。atoms：会做的原子指令；给了就核缺不缺。"""
        cards = {}
        card, steps = self._walk(ref, (), cards, atoms)
        if len({s.do for s in steps}) != len(steps):
            raise CardError("bad_card", f"卡片 {card['name']}：同一件事出现了两次")
        return Plan(card["name"], card["version"], tuple(steps), card["order"]["value"], cards)

    def resolve_slots(self, ref, atoms):
        """带空位的卡片 → SlotPlan。atoms：会做的原子指令。"""
        card, sha = self.get(ref)
        if card["format"] != SLOT_FORMAT:
            raise CardError("bad_card", f"卡片 {card['name']} 不带空位：不能这样执行")
        hold, ask, _, *then = card["steps"]
        lack = [d for d in (*ask["options"].values(), *(s["do"] for s in then)) if d not in atoms]
        if lack:
            raise CardError("missing_skill", f"{card['name']} 要用的“{lack[0]}”不会做")
        return SlotPlan(card["name"], card["version"], hold["hold"], ask["ask"], dict(ask["options"]), tuple(s["do"] for s in then), card["carrier"]["value"], {card["name"]: (card["version"], sha)})

    # ---------------- 写回 ----------------
    def answer(self, name, order):
        """老师回答了"先后有没有要求" → 写回，版本加一，来源记"老师说的"。"""
        card, _ = self.get(name)
        card.update(order={"value": order, "source": TEACHER}, version=card["version"] + 1)
        self.save(card)
        return card

    def _contents(self, name):
        cards = {}
        self._walk(name, (), cards, None)
        return {n: content_digest(self.get(n)[0]) for n in cards}

    def mark_tried(self, name, note):
        """做过之后记"试过的范围"，连同自己和所引用卡片此刻的内容摘要。不改版本。"""
        card, _ = self.get(name)
        card["tried"] = {"value": note, "source": TRIED, "with": self._contents(name)}
        self.save(card)

    def tried(self, name):
        """试过的范围；自己或引用的卡片内容变过就作废，返回 None。"""
        t = self.get(name)[0]["tried"]
        return t["value"] if t["value"] is not None and t["with"] == self._contents(name) else None

    # ---------------- 念出来 ----------------
    def _say_slots(self, card):
        rows = [(f"{i} {s['as']}", s["source"]) for i, s in enumerate(card["steps"], 1)]
        rows += [(f"{card['steps'][0]['hold']}的办法：借“{card['carrier']['as']}”那句的前半段", card["carrier"]["source"]), *((text, card[k]["source"]) for k, (_, text) in SLOT_RULES.items())]
        wide = lambda s: sum(2 if ord(c) > 0x2E80 else 1 for c in s)
        w = max(wide(a) for a, _ in rows) + 4
        return "\n".join([f"记下了：{card['name']}，第 {card['version']} 版", *(f"  {a}{' ' * (w - wide(a))}{b}" for a, b in rows)])

    def say(self, name):
        card, _ = self.get(name)
        if card["format"] == SLOT_FORMAT:
            return self._say_slots(card)
        n = range(1, len(card["steps"]) + 1)
        first = "两件都没做时" if len(card["steps"]) == 2 else "都没做时"
        order = {MUST: f"顺序：{first}，必须先 " + " 后 ".join(map(str, n)), ANY: "顺序：先做哪件都行", ASK: "顺序：未知"}[card["order"]["value"]]
        late = {MUST: "超时：停下，告诉你", ANY: "超时：手空了并且已经离开，就改做另一件；否则停下，告诉你", ASK: "超时：停下，问你能不能先做另一件"}[card["order"]["value"]]
        t = self.tried(name)
        rows = [(f"{i} {s['as']}（{MODES[s['mode']]}）", s["source"]) for i, s in zip(n, card["steps"])]
        rows += [(order, card["order"]["source"]), ("其中一件已经做好：跳过，做另一件", card["if_done"]["source"]), ("做成的那件后来丢了：停下，告诉你", card["on_lost"]["source"]),
                 (late, card["on_timeout"]["source"]), ("开始前、做完时手里有没有东西", "未知（还没有可靠的判断办法）"),
                 (f"试过的范围：{t or '还没试'}", TRIED)]
        wide = lambda s: sum(2 if ord(c) > 0x2E80 or c in "“”" else 1 for c in s)
        w = max(wide(a) for a, _ in rows) + 2
        unsure = ["手是否空闲", *(["执行可靠范围"] if t is None else []), *(["先后有没有要求"] if card["order"]["value"] == ASK else [])]
        return "\n".join([f"记下了：{card['name']}，第 {card['version']} 版", *(f"  {a}{' ' * (w - wide(a))}{b}" for a, b in rows), "尚未确定：" + "、".join(unsure)])


if __name__ == "__main__":
    import tempfile
    with tempfile.TemporaryDirectory() as d:
        s = CardStore(d)
        s.save(from_form("rule-1", [("a b", "甲事"), ("c d", "乙事")], order=MUST, if_done="skip"))
        print(s.say("rule-1"))
        assert [x.do for x in s.resolve("rule-1", {"a b", "c d"}).steps] == ["a b", "c d"]
    print("卡片自检通过")
