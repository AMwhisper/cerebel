"""停、继续、换、取消 · 甲和补一的接线（设计见 docs/gen2/stop_go.md）：执行器外面套上 runtime/pause.py 的 Pausable。场景由调用方给，本模块不载入 LIBERO。

    run_flow(scene, kit, task, init, log, memory, lift_off)          # 「拿起、停住」的整串，照抄 evaluation/pickwait.py 的 run_pickwait，只多套一层；task 里有 to 的，放到一半停下来换成 to
    run_basic(scene, kit, task, text, goals, init, fixtures, log)    # 一条基本指令，照抄 evaluation/pause.py 的 run_pause；停点到了喊停，停满 80 步那一刻说继续。乙的 A、D 也走它：A 不喊停，D 只把里面剩下的动作清掉
    first_chunk(kit, rec, step, text, seed)                          # 从逐步记录重算：第 step 步做完以后，照 text 那句、用这个随机流，策略给的那一段动作
那两个原来的函数不改。套上以后，逐步记录里"发动作之前的样子"由这一层给（now_of）：这里自己发停住命令的那些步，里面的 act 没有被叫到，它留的 now 是旧的。
"""
import json

import numpy as np

from cerebel.control import ControlAdapter
from cerebel.evaluation.memory_run import sha
from cerebel.evaluation.pause_design import DONE_HOLD as TEN
from cerebel.evaluation.pause_design import HOLD, MAX_TASK
from cerebel.evaluation.pickwait import PickLog, Recorded, told
from cerebel.evaluation.pickwait_design import CARRIERS, PHRASE, PICK
from cerebel.evaluation.redirect import FRAME_KEYS, digest
from cerebel.evaluation.redirect_design import BOWL, DONE_HOLD, NAMES, TEXT
from cerebel.evaluation.stopgo_stats import HANDS
from cerebel.protocols import CONTINUE, Command, PolicyAction
from cerebel.runtime import Cerebel, Repositioner, StallDetector, run_episode
from cerebel.runtime.pause import PAUSED, Pausable
from cerebel.runtime.pickwait import SlotMiddle
from cerebel.runtime.skills import run_skill_episode
from cerebel.upper.waiting import WaitPlanner


def now_of(mid, inner):
    """发动作之前的样子（PickLog 要的几列）。这一层自己发命令的步：哪个阶段照旧，不算里面的停住，不移位，不在做哪句，没有采样。"""
    if not mid.own:
        return inner.now
    return {"stage": inner.n, "hold": 0, "phase": -1, "instr": -1, "sampled": False, **({} if inner.lift_off is None else {"lift": 0})}


class StopLog(PickLog):
    """PickLog 的全部，另加一列 pause：停的第几步，0 = 没停；取消以后的步记 −1。"""

    def before_layer(self, mid, inner, action, cmd):
        self.before_step(now_of(mid, inner), action, cmd)
        self._add(pause=np.int16(mid.now["held"] if mid.now["mode"] != "still" else -1))


class SwapLog(StopLog):
    """StopLog 的全部，另加一列 hand：这一步做完以后手的状态（HANDS 的下标）。"""

    def before_layer(self, mid, inner, action, cmd):
        self.inner = inner
        super().before_layer(mid, inner, action, cmd)

    def after_step(self, state, count):
        super().after_step(state, count)
        self._add(hand=np.int8(HANDS.index(self.inner.hand)))


def run_flow(scene, kit, task, init, log=None, memory=None, lift_off=None, upper=None, press=None, guard=False, middle=Recorded):
    """照抄 run_pickwait（evaluation/pickwait.py），执行器外面套 Pausable。结果另带 layer：这一层报过的事。
    task 里有 to：放的第 at 个动作做完喊停，停满 hold 步那一刻喊换成 to（明说的说整句，照卡片的说地方名），都是直接叫。
    guard：Pausable 的开关，没停的时候也看手里有什么。middle：换一个只多记东西的中间层（新入口的实验用，认得更多句）。
    upper：换一个上层（乙用，见 stopgo_b.py），每步告诉它这一步是不是停着（went）。press(mid)：每步结清、记完以后叫一次，从外面喊停、继续、取消。"""
    state = scene.reset(init, seed=task["seed"])
    spec, ctl, k = scene.state_spec, scene.control_spec, task["target"]
    most = dict(max_pos=ctl.pos_scale * ctl.limit, max_rot=ctl.rot_scale * ctl.limit)
    inner = middle(kit.policy, kit.cfg, kit.encode, lambda t: scene.check(kit.goals[t]), name_emb=kit.name_emb, stall=StallDetector(), device=kit.device, start_regions=kit.regions, repositioner=Repositioner(), done_hold=DONE_HOLD,
                     pick=PICK, carrier=CARRIERS[task["carrier"]], i_obj=spec.objects.index(BOWL), places=TEXT.values(), **most, lift_off=lift_off)
    if memory is None:
        ex, planner = inner, upper or WaitPlanner(PICK, [(task["wait"], TEXT[k])], then=task["then"], tail=task["tail"])
    else:
        from cerebel.runtime.cards import CardStore
        from cerebel.upper.phrases import PhraseBook
        files = lambda: {"upper": sha(memory[0]), **{p.stem: sha(p) for p in sorted(memory[1].glob("*.json"))}}
        before = files()
        ex, planner = SlotMiddle(inner, CardStore(memory[1]), kit.goals), WaitPlanner(PhraseBook(memory[0]).lookup(PHRASE), [(task["wait"], NAMES[k])], tail=task["tail"])
    mid = Pausable(ex, **most, spec=spec, atoms=kit.goals, guard=guard)
    adapter, now = ControlAdapter(kit.action_spec, ctl), {}

    def adapt(cmd, s):
        now["action"] = np.array(cmd.vec) if isinstance(cmd, PolicyAction) else None
        return adapter(cmd, s)

    def env_step(cmd):
        mid.sent(cmd)
        if upper is not None:
            upper.went(mid.now["mode"] == PAUSED)
        if log is not None:
            log.before_layer(mid, inner, now["action"], cmd)
        now["state"] = scene.step(cmd)
        return now["state"]

    def on_step(ev, cmds):
        if log is not None:
            log.after_step(now["state"], 0 if mid.own or inner.now["hold"] else inner.done_count)
        if left == ["stop", "swap"] and inner.n == 1 and inner.instr_step == task["at"]:
            left.remove("stop")
            mid.pause()
        elif left == ["swap"] and mid.mode == PAUSED and mid.held == task["hold"]:
            left.clear()
            mid.switch((TEXT if memory is None else NAMES)[task["to"]])
        if press is not None:
            press(mid)

    left = ["stop", "swap"] if "to" in task else []
    if log is not None:
        log.start(state)
    out = run_skill_episode(planner, mid, PHRASE, state, task["seed"], env_step, adapter=adapt, tick_every=1, on_step=on_step, max_total_steps=1000 - scene.settle_steps)
    res = {"steps": out["steps"], "finish": out["finish"], "events": out["events"], "commands": out["commands"], "trace": planner.trace, "marks": inner.marks, "f": inner.f, "z0": inner.z0, "samples": inner.samples,
           "start_checks": inner.status().start_checks, "control": adapter.pop_stats(), "limit": 1000 - scene.settle_steps, "n_obs_steps": kit.cfg.n_obs_steps, "n_action_steps": kit.cfg.n_action_steps, "carrier_text": inner.carrier, "layer": mid.log}
    if lift_off is not None:
        res.update(lifts=inner.lifts, lift_off=told(lift_off))
    if memory is not None:
        res.update(card_log=ex.log, issued=ex.issued, memory=before, memory_same=before == files())
    return json.loads(json.dumps(res, ensure_ascii=False, default=lambda v: v.item()))


def demo_starts(scene, cfg):
    """#4 的起点：示教切开那一刻的状态，连设施位姿一起 → [(扁平状态, 说明, 设施位姿)]。照抄 scripts/gen2_pause.py（脚本之间不互相导入）。"""
    import h5py

    from cerebel.config import ROOT
    from cerebel.envs.libero.specs import COMPOSITE_TASK
    out = []
    with h5py.File(cfg.states_path, "r") as ext, h5py.File(ROOT / "data/LIBERO-datasets/libero_goal" / f"{COMPOSITE_TASK}_demo.hdf5", "r") as raw:
        g = ext[COMPOSITE_TASK]
        for d in sorted(g.keys(), key=lambda s: int(s.split("_")[1])):
            if "split_frame" in g[d].attrs:                         # 抽屉从未打开的示教没有切分点
                f = int(g[d].attrs["split_frame"])
                out.append((raw["data"][d]["states"][f], f"{d}@split_frame={f}", scene.demo_fixture_placement(raw["data"][d].attrs["model_file"])))
    return out


class Sampled(Cerebel):
    """只多记东西：每次采样之前，输入历史和随机流的摘要（samples，口径同 pause.PauseMiddle）；这一步采没采样（fresh）。"""

    def reset(self, state, seed):
        super().reset(state, seed)
        self.samples, self.fresh = [], False

    def act(self):
        self.fresh = not self.repositioning and not self.queue
        if self.fresh:
            self.samples.append({"step": self.step + 1, "task": self.instr_step + 1, "hist": digest(*(f[k] for f in self.hist.frames for k in FRAME_KEYS)), "noise": digest(self.gen.get_state().numpy())})
        return super().act()


class UntilDone:
    """只下达一句；报完成或超时就结束。这一层报的事只记下来，不管。"""

    def __init__(self, text):
        self.text, self.trace = text, []

    def start(self, task):
        return Command("instruct", self.text)

    def on_event(self, ev):
        return Command("finish", reason=ev.kind) if ev.kind in ("done", "timeout") else CONTINUE

    def on_tick(self, step):
        return CONTINUE


def run_basic(scene, kit, task, text, goals, init, fixtures=None, log=None, wrap=Pausable):
    """照抄 run_pause（evaluation/pause.py）的"停后重算"，中间层换成原来的 Cerebel 外面套 Pausable：第 task["t"] 个任务步做完喊停，停满 HOLD 步那一刻说继续，都是直接叫。
    支 C 就是这样；支 A 从头到尾不喊；支 D 不喊停，第 t 个任务步做完只把里面剩下的动作清掉。
    结果和那边同名的项同一口径；事件和 layer 只有这边有。wrap：合成检查用来换成故意写错的。"""
    k, state = task["instr"], scene.reset(init, seed=task["seed"], fixtures=fixtures)
    ctl, seen, now, got = scene.control_spec, {}, {}, {"first": None, "end_pred": None, "left": None, "count": 0}
    before = [scene.try_check(g) for g in goals]
    inner = Sampled(kit.policy, kit.cfg, kit.encode, lambda s: scene.check(kit.goals[s]), name_emb=kit.name_emb, stall=StallDetector(), device=kit.device, done_hold=TEN, max_instr_steps=MAX_TASK)
    mid = wrap(inner, max_pos=ctl.pos_scale * ctl.limit, max_rot=ctl.rot_scale * ctl.limit, spec=getattr(scene, "state_spec", None), atoms=kit.goals)
    planner, adapter = UntilDone(text), ControlAdapter(kit.action_spec, ctl)
    pace = lambda: {"held": mid.now["held"], "sampled": not mid.own and inner.fresh}

    def look():
        after = [scene.try_check(g) for g in goals]
        seen.update(achieved=[j for j, (a, b) in enumerate(zip(before, after)) if a is False and b is True], unavailable=[j for j, (a, b) in enumerate(zip(before, after)) if a is None or b is None])

    def adapt(cmd, s):
        now["action"] = np.array(cmd.vec) if isinstance(cmd, PolicyAction) else None
        return adapter(cmd, s)

    def env_step(cmd):
        mid.sent(cmd)
        if log is not None:
            log.before_step(pace(), now["action"], cmd)
        now["state"] = scene.step(cmd)
        return now["state"]

    def on_step(ev, cmds):
        if inner.done_count and got["first"] is None:
            got["first"] = inner.instr_step
        if got["first"] is not None and not seen:
            look()
        if log is not None:
            log.after_step(now["state"], pace(), inner.instr_step, inner.done_count)
        if task["arm"] != "A" and mid.mode != PAUSED and got["left"] is None and inner.instr_step == task["t"]:
            if got["first"] is not None:
                raise RuntimeError(f"第 {task['t']} 步要停，可是第 {got['first']} 步已经成立过：停点或前缀不对")
            got["left"] = len(inner.queue)
            inner.queue.clear() if task["arm"] == "D" else mid.pause()
        elif mid.mode == PAUSED and mid.held == HOLD:
            got["end_pred"] = bool(inner.is_done(text))             # 停末只读一次，不进任何计数
            mid.unpause()

    if log is not None:
        log.start(state)
    out = run_episode(planner, mid, "pause", state, task["seed"], env_step, adapter=adapt, on_step=on_step, max_total_steps=1000 - scene.settle_steps)
    if not seen:                                                    # 到结束都没成立过
        look()
    first = got["first"]
    return {"arm": task["arm"], "instr": k, "seed": task["seed"], "t": task["t"], "text": text, "goal_own": goals[k], "first": first, "success": first is not None, "ten": out["finish"] == "done", "steps": out["steps"], "task_steps": inner.instr_step,
            "finish": out["finish"], "end_pred": got["end_pred"], "left": got["left"], **seen, "goal_true_at_start": bool(before[k]), "samples": inner.samples, "control": adapter.pop_stats(), "n_obs_steps": kit.cfg.n_obs_steps, "n_action_steps": kit.cfg.n_action_steps,
            "events": out["events"], "layer": mid.log}


def first_chunk(kit, rec, step, text, seed):
    """另起一个中间层，只喂记录里第 step−1、step 步做完以后的状态 → 下达 text、随机流设成 seed 以后的那一段动作（n_action_steps × 7）。"""
    at = lambda i: {k: rec[f"state_{k}"][i] for k in FRAME_KEYS}
    mid = Cerebel(kit.policy, kit.cfg, kit.encode, lambda s: False, name_emb=kit.name_emb, stall=StallDetector(), device=kit.device)
    mid.reset(at(step - 1), seed)
    mid.hist.push(at(step))
    mid.state = at(step)
    mid.set_instruction(text)
    mid.gen.manual_seed(seed)
    return np.array([mid.act().vec for _ in range(kit.cfg.n_action_steps)])


if __name__ == "__main__":
    from cerebel.evaluation import stopgo_synth
    stopgo_synth.main()
