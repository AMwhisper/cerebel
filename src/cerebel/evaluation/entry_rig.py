"""新入口的装配（设计见 docs/gen2/new_entry.md 第 8 节和"乙"那一节）：拿起停住的执行器 + 卡片 + 停、继续、换、取消 + 放完一律退开 + 手里有碗不乱接话。以后的新入口都用它。

    teach(目录)                                         # 现造口令和卡片（备餐 → rule-2），内容和以前教的一样
    rig = assemble(kit, scene, 目录, is_done)           # 装起来；启动时查，不对就抛 WontStart，说清是哪一样
    relay = Relay(rig.words, out=...)；relay.mid = rig.mid
    out = drive(rig, relay, scene, state, seed, log=..., on_step=..., late=...)      # 从 reset 之后走一轮，直到说了"重来""退出"

两个开关和抬手的数只从 entry_flow.ENTRY 取。词表写死在这里（SAY、ONLY、PHRASES），中间层认的整句从任务常量取。
循环在空着的时候会以 idle 结束；这里要一直等人说话，所以外面那层换成 Waiting：永远不算空着，没有活就停在原地。规矩一条不改。
"""
import json
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from cerebel.control import ControlAdapter
from cerebel.evaluation.entry_design import OTHERS
from cerebel.evaluation.entry_flow import ENTRY
from cerebel.evaluation.pickwait_design import CARRIERS, PHRASE, PICK, SKILL, STOVE
from cerebel.evaluation.redirect_design import BOWL, DONE_HOLD, NAMES, SOURCES, TEXT
from cerebel.protocols import PolicyAction
from cerebel.runtime import Repositioner, StallDetector
from cerebel.runtime.cards import CardStore
from cerebel.runtime.pause import Pausable
from cerebel.runtime.pickwait import HoldMiddle, SlotMiddle
from cerebel.runtime.skills import run_skill_episode
from cerebel.upper.relay import Words

PLACES = {NAMES[k]: TEXT[k] for k in SOURCES}                       # 炉子、柜顶、盘子
SAY = {"拿起碗": PICK, **{f"放到{k}": v for k, v in PLACES.items()}, "打开炉子": STOVE, "打开中层抽屉": OTHERS[0], "打开上层抽屉": OTHERS[3], "把碗放进上层抽屉": OTHERS[4], "把酒瓶放到柜顶": OTHERS[2], "把酒瓶放到酒架": OTHERS[10], "把盘子推到炉子前": OTHERS[6], "把奶酪放进碗里": OTHERS[7]}
ONLY = {f"只放到{k}": v for k, v in PLACES.items()}
PHRASES = {PHRASE: SKILL}                                           # 备餐 → rule-2
UPPER, CARDS = "upper.json", "cards"


class WontStart(ValueError):
    """装的时候查出不对，不启动。"""


class Waiting(Pausable):
    """只多两样，规矩不变。一，永远不算空着：没有活的时候由外面这层停在原地（Pausable 本来就会），循环接着走，等人说话。二，看得到还没处理的停、取消（pressed）。"""
    idle = False

    def pressed(self):
        """收下了、还没处理的停、取消有哪几种（stop、cancel）。只看，不改；哪条线程都能叫。"""
        with self._key:
            return {{"pause": "stop", "cancel": "cancel"}[k] for k, _ in self._asked if k in ("pause", "cancel")}


@dataclass
class Rig:
    mid: Pausable                                                   # 给循环用的
    ex: SlotMiddle
    core: HoldMiddle
    words: Words
    kit: object


class Steps:
    """逐步的命令、哪种情形、是不是外面停住的、手的位姿：核对打字那一遍用，也留着以后查。位姿、在哪个阶段都是发动作之前的。"""

    def __init__(self, rig, state):
        self.rig, self.rows, self.was, self.phase = rig, {}, state, "none"

    def add(self, now):
        mid = self.rig.mid
        row = {"cmd": np.array(now["cmd"], dtype=np.float64), "mode": mid.now["mode"], "own": bool(mid.now["own"]), "held": int(mid.now["held"]), "phase": self.phase, "hand": self.rig.core.hand, "eef_pos": self.was["eef_pos"].copy(), "eef_quat": self.was["eef_quat"].copy(), "t": time.monotonic()}
        for k, v in row.items():
            self.rows.setdefault(k, []).append(v)
        self.was, self.phase = now["state"], mid.ex.where()["phase"]

    def save(self, path):
        np.savez_compressed(path, **{k: np.array(v) for k, v in self.rows.items()})


def teach(root):
    """现造口令和卡片，用以前那一套（pickwait_synth.teach）。→ 目录。"""
    from cerebel.evaluation.pickwait_synth import teach as old
    old(Path(root))
    return Path(root)


def quit_first(relay):
    """Ctrl+C 怎么办：第一次只立一个标志（relay.leave），循环走到自己的地方再退，这一轮存好再走；再按一次才硬断。→ 给 signal.signal 用的函数。
    处理函数随时会插进主线程，那时主线程可能正拿着锁，所以里面不能拿锁、不能打印、不能动队列。"""
    hit = []

    def handler(signum, frame):
        if hit:
            raise KeyboardInterrupt
        hit.append(signum)
        relay.leave()
    return handler


def check_flow(flow):
    """两条规矩都开着，三个去向都在"放完就退开"的名单里；少一样就不启动。"""
    x = flow.get("lift_off")
    if x is None or not x.always:
        raise WontStart("“放完一律退开”没有打开")
    if not flow.get("guard"):
        raise WontStart("“手里有碗不乱接话”没有打开")
    lack = [k for k, v in PLACES.items() if v not in x.after]
    if lack:
        raise WontStart(f"“放完就退开”的名单里缺：{'、'.join(lack)}")


def check_cards(store, phrases, atoms):
    """目录里每一张卡片都查：地方名不和整句同名，每个地方最后做的是那三句之一。→ {卡片名: {整句: 恰好对得上的那个地方名}}。"""
    names = {p.stem for p in store.root.glob("*.json")} | set(phrases.values())
    out = {}
    for name in sorted(names):
        try:
            options = store.resolve_slots(name, atoms).options
        except Exception as e:
            raise WontStart(f"卡片 {name} 用不了：{e}") from e
        for where, do in options.items():
            if where in atoms or where == PICK:
                raise WontStart(f"卡片 {name}：地方名“{where}”和整句同名")
            if do not in PLACES.values():
                raise WontStart(f"卡片 {name}：“{where}”填的是“{do}”，不是放到哪儿")
        out[name] = {whole: hit[0] for whole in PLACES.values() if len(hit := [k for k, v in options.items() if v == whole]) == 1}
    return out


def assemble(kit, scene, root, is_done, flow=ENTRY, middle=HoldMiddle, layer=Waiting):
    """kit：模型和它要的东西（handoff.Kit）。root：teach 过的目录。is_done(整句) → 完成谓词。middle：只多记东西的中间层，核对用。"""
    check_flow(flow)
    root, atoms = Path(root), frozenset(kit.goals)
    lack = sorted({v for v in (*SAY.values(), *ONLY.values()) if v != PICK} - atoms)
    if lack:
        raise WontStart(f"词表里有中间层不会做的：{lack}")
    store = CardStore(root / CARDS)
    book = json.loads((root / UPPER).read_text())["phrases"]
    if {k: v["skill"] for k, v in book.items()} != PHRASES:
        raise WontStart(f"口令和词表对不上：{book}")
    words = Words(places=PLACES, say=SAY, only=ONLY, phrases=PHRASES, pick=PICK, answers=check_cards(store, PHRASES, atoms))
    ctl, spec = scene.control_spec, scene.state_spec
    most = dict(max_pos=ctl.pos_scale * ctl.limit, max_rot=ctl.rot_scale * ctl.limit)
    core = middle(kit.policy, kit.cfg, kit.encode, is_done, name_emb=kit.name_emb, stall=StallDetector(), device=kit.device, start_regions=kit.regions, repositioner=Repositioner(), done_hold=DONE_HOLD,
                  pick=PICK, carrier=CARRIERS["stove"], i_obj=spec.objects.index(BOWL), places=PLACES.values(), **most, lift_off=flow["lift_off"])
    ex = SlotMiddle(core, store, atoms)
    return Rig(layer(ex, **most, spec=spec, atoms=atoms, guard=flow["guard"]), ex, core, words, kit)


def drive(rig, relay, scene, state, seed, log=None, on_step=None, late=None, max_steps=None):
    """走一轮 → run_skill_episode 的结果，另加中间层记下的几样。log：逐步记录（stopgo.SwapLog）。on_step(步, 事)：每步结清、记完以后叫一次。
    late：{第几步: [话]}，那一步结清以后才说的（重放旧记录里的停、取消用）。"""
    mid, core = rig.mid, rig.core
    relay.mid = mid
    adapter, now = ControlAdapter(rig.kit.action_spec, scene.control_spec), {}

    def adapt(cmd, s):
        now["action"] = np.array(cmd.vec) if isinstance(cmd, PolicyAction) else None
        return adapter(cmd, s)

    def env_step(cmd):
        mid.sent(cmd)
        if log is not None:
            log.before_layer(mid, core, now["action"], cmd)
        now["cmd"], now["state"] = cmd, scene.step(cmd)
        return now["state"]

    def after(ev, cmds):
        if log is not None:
            log.after_step(now["state"], 0 if mid.own or core.now["hold"] else core.done_count)
        for x in (late or {}).get(mid.step, ()):
            relay.say(x)
        if on_step is not None:
            on_step(mid.step, now)

    if log is not None:
        log.start(state)
    out = run_skill_episode(relay, mid, "新入口", state, seed, env_step, adapter=adapt, tick_every=1, on_step=after, max_total_steps=max_steps)
    more = {"marks": getattr(core, "marks", None), "samples": getattr(core, "samples", None), "start_checks": core.status().start_checks, "lifts": core.lifts, "lock": core.lock if core.locked else None, "control": adapter.pop_stats(), "layer": mid.log, "issued": rig.ex.issued, "card_log": rig.ex.log}
    return json.loads(json.dumps({**out, **more, "trace": relay.trace}, ensure_ascii=False, default=lambda v: v.item()))


if __name__ == "__main__":
    from dataclasses import replace

    check_flow(ENTRY)
    for bad in ({**ENTRY, "guard": False}, {**ENTRY, "lift_off": None}, {**ENTRY, "lift_off": replace(ENTRY["lift_off"], always=False)}, *({**ENTRY, "lift_off": replace(ENTRY["lift_off"], after=ENTRY["lift_off"].after - {v})} for v in PLACES.values())):
        try:
            check_flow(bad)
        except WontStart as e:
            print("不启动：", e)
        else:
            raise AssertionError(bad)
    print("词表：", "、".join((*PHRASES, *PLACES, *SAY, *ONLY)))
