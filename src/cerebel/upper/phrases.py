"""上层记忆：口令 → 技能名（设计见 docs/gen2/skill_memory.md 第 3 节），和只说口令的上层 PhrasePlanner。只依赖 protocols。

    book = PhraseBook(文件)；book.teach("瓦帕", "rule-1")；book.save()
    planner = PhrasePlanner(book, {"任务": [("say", "瓦帕")]}, accept=验收)

上层只存这一层对应，不存技能里有什么；技能名后面可以写 @版本，写了就必须相同。
PhrasePlanner 只发一次技能名，中途不拆解；报完成之后自己验收（accept() → 真假），整件事成不成由上层说了算。
"""
import json
import os
from pathlib import Path

from cerebel.protocols import CONTINUE, Command

FORMAT = 1


class PhraseBook:
    def __init__(self, path):
        self.path = Path(path)
        self.phrases = {}
        if self.path.exists():
            d = json.loads(self.path.read_text())
            if d.get("format") != FORMAT or not all(isinstance(v, dict) and set(v) == {"skill"} and isinstance(v["skill"], str) for v in d["phrases"].values()):
                raise ValueError(f"口令文件写得不对：{self.path.name}")
            self.phrases = d["phrases"]

    def teach(self, phrase, skill):
        self.phrases[phrase] = {"skill": skill}

    def lookup(self, phrase):
        """→ 技能名；没教过为 None。"""
        return self.phrases[phrase]["skill"] if phrase in self.phrases else None

    def save(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_name(f".{self.path.name}.tmp")
        tmp.write_text(json.dumps({"format": FORMAT, "phrases": self.phrases}, ensure_ascii=False, indent=1) + "\n")
        os.replace(tmp, self.path)


class PhrasePlanner:
    """上层（满足 protocols.Planner）。计划的每一项：("say", 口令) 或 ("atom", 原子指令)。
      done → 下一项；没有了就验收，通过 finish("plan_complete")，不通过 finish("not_accepted")
      handback / refused / ask / timeout → finish("<事件>:<原因>")，不自己重试；其他事件只记录。口令没教过 → finish("unknown_phrase")，什么都不下达。"""

    def __init__(self, book, plans, accept=None):
        self.book, self.plans, self.accept = book, plans, accept

    def _next(self, step):
        if self.i == len(self.plan):
            ok = None if self.accept is None else bool(self.accept())
            self.trace.append({"step": step, "what": "accept", "ok": ok})
            return Command("finish", reason="plan_complete" if ok is not False else "not_accepted")
        kind, text = self.plan[self.i]
        self.i += 1
        name = text if kind == "atom" else self.book.lookup(text)
        self.trace.append({"step": step, "what": kind, "text": text, "sent": name})
        if name is None:
            return Command("finish", reason="unknown_phrase")
        return Command("instruct", name)

    def start(self, task):
        self.plan, self.i, self.trace = list(self.plans[task]), 0, []
        return self._next(0)

    def on_event(self, ev):
        self.trace.append({"step": ev.step, "what": ev.kind, "text": ev.instruction, "info": ev.info})
        if ev.kind == "done":
            return self._next(ev.step)
        if ev.kind in ("handback", "refused", "ask"):
            return Command("finish", reason=f"{ev.kind}:{ev.info['why']}")
        return Command("finish", reason="timeout") if ev.kind == "timeout" else CONTINUE

    def on_tick(self, step):
        return CONTINUE


if __name__ == "__main__":
    import tempfile
    with tempfile.TemporaryDirectory() as d:
        b = PhraseBook(Path(d) / "upper.json")
        b.teach("瓦帕", "rule-1")
        b.save()
        b2 = PhraseBook(b.path)
        assert b2.lookup("瓦帕") == "rule-1" and b2.lookup("别的") is None
        assert PhrasePlanner(b2, {"t": [("say", "瓦帕")]}).start("t").instruction == "rule-1"
        assert PhrasePlanner(b2, {"t": [("say", "别的")]}).start("t").reason == "unknown_phrase"
    print("口令自检通过")
