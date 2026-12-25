"""在 LIBERO 环境中逐条指令评估 checkpoint（scripts/train_libero.py 训练的），EMA 权重。

    python -u scripts/eval_libero.py --ckpt runs/libero/base/ep0100.pt
    python -u scripts/eval_libero.py --ckpt runs/libero/base/ep0100.pt --episodes 2 --videos 1   # 快速跑通
    python -u scripts/eval_libero.py --ckpt ... --instr 3,4          # 只评估部分指令（编号见日志）
    python -u scripts/eval_libero.py --ckpt ... --compare_to <另一次的 results.json>   # 逐回合对照

每条指令：
  起始状态  9 条原子任务和"打开上层抽屉"：LIBERO 官方的 50 个初始状态（scene.init_states）；
           "把碗放进上层抽屉"：任务 3 的 50 条示教在 split_frame 时刻的状态（其中多数来自训练示教，结果里逐回合注明），
           并把柜子、炉灶、酒架放回该示教录制时的位置（从 model_file 读出）；否则手指与把手会错开、互相穿透。
           都经过 LiberoGoalScene.reset：env.reset() → 设置状态 → 10 步"不动"让物体落稳（LIBERO 官方评估的惯例）。
  设施位置 其余起始状态的设施位置由 env.reset() 随机放置（约 ±1 厘米，LIBERO 基准本身的设定）。
  回合     观测历史用第一帧填充到 To；每次预测一个动作块，执行前 Ta 步；
           每一步后检查当前指令的完成谓词，成立即判为成功并结束；上限 --max_steps 步。
  混淆矩阵 回合结束时检查全部 11 条指令的完成谓词，记录"开始时为假、结束时为真"的那些。
           行是下达的指令，列是实际达成的指令。谓词在当前场景里无法计算（物体/区域未定义）时记为不可用。
观测与训练数据走同一条路径（ObsHistory → build_obs → token_obs），tests/test_libero_eval_obs.py 验证逐位相同。
每个回合用自己的种子 seed + 1000 × 指令编号 + 回合号，同时决定设施的随机位置和扩散采样的噪声：
回合结果不依赖之前跑过什么，只评估部分指令时结果不变。
诊断（默认关）：--obs_noise offset / jitter / bias / yawflip 只改策略看到的物体 / 标记点位姿（evaluation.diagnostics.ObsPerturbation，
           扰动的随机数另用 (NOISE_SALT, 回合种子)）；完成判断与混淆矩阵仍用真实状态。每个回合的结果里记下扰动的说明（obs_noise）。
           --displace obs / real --displace_object 物体：被操作物体挪一个固定的水平偏移（--displace_scale，方向每回合随机，
           两种模式同一回合方向相同）：obs 只改观测位置，real 真实挪动并落稳、观测如实（evaluation.diagnostics.choose_displacement）；
           obs_demo：观测里的水平位置换成训练示教里该物体的另一个初始位置（离真实位置 2~3 厘米，DemoPointOffset）。
           有扰动时每个回合另记第一次下"闭合夹爪"命令时的末端位置与物体的真实 / 观测位置（first_close）。
           --displace obs_ref --displace_from <主测 results.json>：0.5 毫米参照（示教生成 v2 的 E1）。逐回合读入主测同一回合种子的
           实际观测偏移（全精度 offset_full），取它的水平单位方向、乘 --displace_scale，只改观测；不重新抽方向。
           主测没有这个回合（挪动无效、未跑）或偏移为零时，该回合记为缺失（skipped_episodes），不跑。
评估用的记录与核对（默认关；关着时输出与以前逐字节相同，results.json 的 eval_args 也不出现这些键）：
           --record_full：挪动的全精度记录（obs / obs_demo：实际观测偏移 offset_full；real：挪动前与落稳后的位置
           start_pos_full、settled_pos_full）。
           --expect_sha256 / --expect_ema：载入前核 checkpoint 文件的 SHA-256，载入后核 EMA 权重的摘要
           （cerebel.policies.loading.weights_digest，与 train_libero.py 的摘要同一算法），不符就拒绝运行。

输出：每条指令的成功率 ± 标准误 √(p(1-p)/n)、成功回合的平均步数、混淆矩阵；
     挪动类条件下一条指令的每个计划回合都跳过了（各有原因）时 n = 0：照常写出跳过记录，成功率、标准误记 null（平均时不计）；
     没有原因的 n = 0 报错。
补录（二代 V2.1，默认关；与 --displace、--obs_noise 不能同时用）：
           --episode_list 3,6,12   只跑这些回合编号（代替 --episodes）；编号、种子、起点的定义不变，results.json 里写原编号。
           --extend N   谓词首次成立（steps，记 τ）后让策略照常再执行 N 步：不清空观测历史、不丢当前动作块余下的动作、不重置随机数。
                        success、steps、achieved、unavailable、control、target_check、events 都是 τ 那一刻的快照；延续段的统计在 extension。
                        超时失败的回合不延续（extension 为 null）。
           --record_steps   每回合存一个逐步记录 steps/<指令>_ep<编号>.npz（内容与行的约定见 envs/libero/steplog.py），results.json 只写相对路径。
结果存成 JSON（默认在 checkpoint 旁边的 eval_<名字>_n<回合数>_s<种子>/results.json），视频在同一目录的 videos/ 下。
"""
import argparse, json, os, re, time                                 # 标准库
import h5py                                                         # 原始示教（split_frame 起始状态）
import numpy as np                                                  # 数值计算
import torch                                                        # 策略推理
from cerebel.config import ROOT                                     # 路径
from cerebel.data.libero_goal import load_segments, split_by_demo
from cerebel.envs.libero.specs import COMPOSITE_TASK, SPLIT_INSTRUCTIONS
from cerebel.policies.loading import load_policy, policy_action_spec, weights_digest   # 重建策略、载入 EMA 权重；动作空间；权重摘要
from cerebel.provenance import collect, sha256_file                 # --record_steps 的运行版本；--expect_sha256
from cerebel.envs.libero import OBJECTS, LiberoGoalScene, instruction_specs  # 场景、物体顺序、指令表
from cerebel.envs.libero.steplog import StepLog                     # 逐步记录（默认关）
from cerebel.evaluation.diagnostics import (DEMO_DIST, DISPLACE_TRIES, NOISE_KINDS, NOISE_SALT,  # 诊断（默认关）
                                            DemoPointOffset, ObsPerturbation, choose_displacement,
                                            demo_start_positions, ref_offset)
from cerebel.obs.libero_goal import ObsHistory                      # 观测历史（与训练数据同一条路径）
from cerebel.control import LIBERO_OSC_ACTIONS, ControlAdapter      # 策略动作 → 环境控制命令
from cerebel.actions import exp_so3, rot_angle                     # 绝对模式下核对目标（TargetCheck）
from cerebel.protocols import PolicyAction
from cerebel.envs.render import VideoRecorder                       # 录视频

RAW_DIR = ROOT / "data/LIBERO-datasets/libero_goal"                 # 原始示教（含 states）


def split_frame_starts(cfg, a, scene):
    """任务 3 的示教在 split_frame 时刻 → [(flat_state, 来源说明, 设施位姿)]，并注明示教属于训练集还是验证集。"""
    segments, _, _ = load_segments(cfg)
    _, val = split_by_demo(segments, a.n_val_demos, a.split_seed)   # 与训练时相同的划分
    val_demos = {s["demo"] for s in val if s["task"] == COMPOSITE_TASK}
    starts = []
    with h5py.File(cfg.states_path, "r") as ext, h5py.File(RAW_DIR / f"{COMPOSITE_TASK}_demo.hdf5", "r") as raw:
        g = ext[COMPOSITE_TASK]
        for d in sorted(g.keys(), key=lambda s: int(s.split("_")[1])):
            if "split_frame" not in g[d].attrs:                     # 抽屉从未打开的示教没有切分点
                continue
            f = int(g[d].attrs["split_frame"])
            split = "val" if d in val_demos else "train"
            fixtures = scene.demo_fixture_placement(raw["data"][d].attrs["model_file"])  # 录制时的设施位姿
            starts.append((raw["data"][d]["states"][f], f"{d}@split_frame={f} ({split})", fixtures))
    return starts


EPISODE_KEYS = ("success", "steps", "achieved", "unavailable", "goal_true_at_start", "seed", "start", "fixtures")


def compare_runs(results, ref_path):
    """与另一次运行逐回合对照：同一条指令、同一个回合号，比较 EPISODE_KEYS。只比两边都有的回合。"""
    ref = {r["index"]: {e["episode"]: e for e in r["episodes"]} for r in json.load(open(ref_path))["per_instruction"]}
    out = {"path": ref_path, "n": 0, "same": 0, "differs": []}
    for res in results:
        for e in res["episodes"]:
            r = ref.get(res["index"], {}).get(e["episode"])
            if r is None:
                continue
            out["n"] += 1
            if all(e[k] == r[k] for k in EPISODE_KEYS):
                out["same"] += 1
            else:
                out["differs"].append([res["index"], e["episode"]])
    return out


NEW_DEFAULTS = {"record_full": False, "displace_from": None, "expect_sha256": None, "expect_ema": None,   # 评估用的新选项与默认值
                "episode_list": None, "extend": 0, "record_steps": False}


def eval_args_record(args):
    """results.json 里的 eval_args：新选项只在改过默认值时记下，默认路径的输出与以前逐字节相同。"""
    return {k: v for k, v in vars(args).items() if not (k in NEW_DEFAULTS and v == NEW_DEFAULTS[k])}


def load_ref_main(path, args, todo):
    """--displace obs_ref 的主测：{指令编号: {回合种子: 实际观测偏移（全精度，3 维）或缺失原因}}。
    主测必须是同一个 checkpoint、同一个 --seed、同一种控制模式、同一个被挪物体，且是只改观测的条件（obs / obs_demo / obs_ref），
    并带 --record_full 的 offset_full。同一条指令里回合种子重复就拒绝。"""
    rep = json.load(open(path))
    ea = rep["eval_args"]
    want = {"ckpt": os.path.abspath(args.ckpt), "seed": args.seed, "control": args.control, "displace_object": args.displace_object}
    got = {"ckpt": rep["ckpt"], "seed": ea["seed"], "control": ea["control"], "displace_object": ea["displace_object"]}
    if want != got or ea.get("displace") not in ("obs", "obs_demo", "obs_ref"):
        raise SystemExit(f"--displace_from 的主测与本次不配：主测 {got}、displace={ea.get('displace')}；本次 {want}")
    out = {}
    for res in rep["per_instruction"]:
        if res["index"] not in todo:
            continue
        m = {}
        for e in res["episodes"]:
            if e["seed"] in m:
                raise SystemExit(f"--displace_from：指令 #{res['index']} 的回合种子 {e['seed']} 重复")
            off = e["displace"].get("offset_full")
            if off is None:
                raise SystemExit(f"--displace_from：回合 {e['seed']} 没有全精度偏移 offset_full（主测要加 --record_full）")
            m[e["seed"]] = off
        for e in res.get("skipped_episodes", []):
            if e["seed"] in m:
                raise SystemExit(f"--displace_from：指令 #{res['index']} 的回合种子 {e['seed']} 既跑了又记为未跑")
            m[e["seed"]] = "main_skipped"
        out[res["index"]] = m
    missing = [k for k in todo if k not in out]
    if missing:
        raise SystemExit(f"--displace_from 里没有指令 {missing}")
    return out


def skip_reason(s):
    """跳过记录的原因（没有原因时返回 None）：real / obs 是每次尝试的无效原因（"moved:…"、"dz=…"、"goal_true" 等），
    obs_ref 是拿不到主测方向的原因（main_skipped / main_zero_offset / main_missing）。"""
    d = s.get("displace") or {}
    if d.get("mode") == "obs_ref":
        return d.get("why")
    att = d.get("attempts") or []
    if d.get("ok") is False and att and len(att) == d.get("tries") and all(a.get("invalid") for a in att):
        return ";".join(a["invalid"] for a in att)
    return None


def parse_episodes(args):
    """要跑的回合编号：--episode_list 给定时按它（原编号，不许重复），否则 0 ~ episodes − 1。"""
    if args.episode_list is None:
        return list(range(args.episodes))
    eps = [int(x) for x in args.episode_list.split(",")]
    if len(set(eps)) != len(eps) or min(eps) < 0:
        raise SystemExit(f"--episode_list 里有重复或负的编号：{args.episode_list}")
    return eps


def fmt_goal(goal):                                                 # [['in', 'a', 'b']] → "in(a, b)"
    return " & ".join(f"{p[0]}({', '.join(p[1:])})" for p in goal)


@torch.no_grad()
def run_episode(scene, policy, start, fixtures, k, specs, instr_vec, name_emb, cfg, max_steps, seed, dev,
                rec=None, title="", perturb=None, start_state=None, policy_spec=LIBERO_OSC_ACTIONS, event_object=None,
                extend=0, log=None):
    """一个回合。seed 同时决定设施的随机位置（fixtures 为 None 时）和扩散采样噪声。
    perturb（诊断用，默认 None）：state → 策略看到的 state，每帧进入观测历史时调用一次；完成判断与谓词仍用真实状态。
    start_state（诊断用，默认 None）：场景已经准备好（如 --displace real 挪过物体），不再 reset，从这个状态开始。
    event_object（诊断用，默认 None）：给定时逐回合记录第一次闭合夹爪那一步的末端、动作、控制器目标与夹爪第一次接触它的步数（EventRecorder）。
    extend（补录用，默认 0）：谓词首次成立后再执行的步数；返回值里原有的字段都是首次成立那一刻的快照，延续段另放 extension。
    log（补录用，默认 None）：StepLog，逐步记录（延续段也记）。
    返回 {success, steps, achieved, unavailable, goal_true_at_start}。"""
    see = perturb if perturb is not None else (lambda s: s)
    goal = specs[k]["goal"]
    state = (scene.reset(start, seed=seed, fixtures=fixtures)      # env.reset → [示教的设施位姿] → 起始状态 → 10 步不动
             if start_state is None else start_state)
    adapter = ControlAdapter(policy_spec, scene.control_spec, scene.state_spec)  # 与环境相同时原样透传
    check = TargetCheck(scene) if (scene.control == "absolute" and policy_spec.kind == "eef_delta") else None
    events = EventRecorder(scene, policy_spec, event_object) if event_object else None
    grip = policy_spec.dim - 1                                      # 夹爪命令在动作里的下标（增量 6，目标位姿 9）
    gen = torch.Generator(device=dev).manual_seed(seed)             # 扩散采样的随机数
    before = [scene.try_check(s["goal"]) for s in specs]            # 11 条指令的谓词：True / False / None（不可用）
    hist = ObsHistory(see(state), cfg.n_obs_steps)                  # 第一帧填满历史
    steps, success = 0, False                                       # success：完成谓词此刻是否成立（没有延续时就是是否成功）
    end, out = max_steps, None                                      # end：跑到第几步为止；out：回合结果（首次成立或超时时取）
    first_close = None                                              # 诊断：第一次下"闭合夹爪"命令时的末端与物体位置

    def capture(extra=None, highlight=False):                       # 画面叠加：指令、步数、谓词状态、结果
        if rec is None:
            return
        lines = [title, f"step {steps}/{max_steps}", f"{fmt_goal(goal)} = {success}"]
        rec.capture(lines + ([extra] if extra else []), highlight=highlight)

    def outcome():                                                  # 此刻的回合结果（首次成立或超时时取一次）
        after = [scene.try_check(s["goal"]) for s in specs]
        r = {"success": bool(success), "steps": steps,
             "achieved": [j for j in range(len(specs)) if before[j] is False and after[j] is True],
             "unavailable": [j for j in range(len(specs)) if before[j] is None or after[j] is None],
             "goal_true_at_start": bool(before[k]), "control": adapter.pop_stats()}
        if perturb is not None:
            r["first_close"] = first_close
        if check is not None:
            r["target_check"] = check.pop()
        if events is not None:
            r["events"] = events.summary()
        return r

    if log is not None:
        log.start(state)
    capture()
    while steps < end:
        obs = {m: v[None].to(dev) for m, v in hist.obs(instr_vec, name_emb, cfg).items()}  # 加 batch 维
        actions = policy.predict_action(obs, generator=gen)["action"][0].cpu().numpy()      # (Ta, 7)
        for act in actions:                                         # 执行前 Ta 步
            cmd = adapter(PolicyAction(act), state)
            if check is not None:
                check(act, cmd)
            if events is not None and out is None:
                events.before(steps + 1, act, state)
            if log is not None:
                log.before(act, cmd)
            state = scene.step(cmd)                                 # 从这里到判谓词之间不能多调 sim.forward（事件那一步除外，E1 就是这样）
            if events is not None and out is None:
                events.after(steps + 1, state)
            seen = see(state)
            hist.push(seen)
            if perturb is not None and first_close is None and act[grip] > 0:   # 夹爪命令 > 0 = 闭合
                first_close = {"step": steps + 1, "eef_pos": np.round(state["eef_pos"], 5).tolist(),
                               "obj_pos_true": np.round(state["obj_pos"], 5).tolist(),
                               "obj_pos_seen": np.round(seen["obj_pos"], 5).tolist()}
            steps += 1
            success = scene.check(goal)                             # 每一步后检查完成谓词
            if log is not None:
                log.after(state, success)
            capture()
            if out is None and (success or steps >= max_steps):
                out = outcome()
                end = steps + (extend if success else 0)            # 首次成立：不延续时到此结束；超时失败的回合不延续
            if steps >= end:
                break
    if out is None:                                                 # max_steps = 0：一步都没有执行
        out = outcome()
    result = f"SUCCESS at step {out['steps']}" if out["success"] else f"FAIL (timeout {max_steps})"
    for _ in range(rec.fps if rec is not None else 0):              # 结尾停留 1 秒，加红框显示结果
        capture(result, highlight=True)
    if extend:
        out["extension"] = None
        if out["success"]:
            out["extension"] = {"steps": steps - out["steps"], "goal_true_at_end": bool(success), "control": adapter.pop_stats()}
            if check is not None:
                out["extension"]["target_check"] = check.pop()
    return out


class EventRecorder:
    """实验 3c 的逐回合记录（--record_events，只读，不改变轨迹）：事件 = 第一次下"闭合夹爪"命令的那一步（夹爪维 > 0）。
      t_c                  事件的步数（从 1 数；没有闭合过为 None）
      action               事件那一步的动作（策略输出，原样）
      eef_obs / eef_ctrl   事件那一步执行前的末端位置：State 的观测 / 控制器 set_goal 读到的位姿（先 forward，比观测新约 4 毫秒）
      goal_pos             事件那一步 set_goal 之后控制器内部的目标位置（世界系，grip site）
      eef_ctrl_next / eef_obs_next  事件那一步执行之后的末端位置（控制器下一步会读到的 / 观测）
      t_contact            夹爪第一次接触被操作物体的步数（physics.gripper_touches；没有接触为 None）
    位置都是世界系、米。sim.forward() 不改状态（robosuite 每个子步开始时也先 forward），所以记录不改变轨迹（摘要核对过）。"""

    def __init__(self, scene, policy_spec, obj):
        self.scene, self.obj, self.grip = scene, obj, policy_spec.dim - 1
        self.t_c, self.t_contact, self.rec, self._event = None, None, {}, False

    def before(self, t, act, state):
        self._event = self.t_c is None and act[self.grip] > 0
        if self._event:
            p, _ = self.scene.physics.controller_eef_pose()
            self.t_c = t
            self.rec = {"action": np.asarray(act, dtype=np.float64).tolist(), "eef_obs": np.asarray(state["eef_pos"]).tolist(),
                        "eef_ctrl": p.tolist()}

    def after(self, t, state):
        ph = self.scene.physics
        if self._event:
            p, _ = ph.controller_eef_pose()
            self.rec.update(goal_pos=np.array(ph.arm_controller().goal_pos).tolist(), eef_ctrl_next=p.tolist(),
                            eef_obs_next=np.asarray(state["eef_pos"]).tolist())
            self._event = False
        if self.t_contact is None and ph.gripper_touches(self.obj):
            self.t_contact = t

    def summary(self):
        return dict(self.rec, t_c=self.t_c, t_contact=self.t_contact, object=self.obj)


class TargetCheck:
    """绝对模式下跑增量动作的策略时，逐步比较：适配层给出的目标（scene.target_to_world，控制器实际跟踪的 grip site 目标）
    与增量模式的控制器会算出的目标（控制器读到的位姿 + 0.05·a、Exp(0.5·a)·R；旋转全零时沿用上一步）。
    两者的差来自 State 的末端位姿比控制器读到的晚约 2 个子步（见 physics.controller_eef_pose），以及 robosuite 的 float32 换算。"""

    def __init__(self, scene):
        self.scene = scene
        self.prev = np.array(scene.physics.arm_controller().goal_ori)   # 落稳之后控制器的目标朝向
        self.pos, self.ori, self.n = 0.0, 0.0, 0

    def __call__(self, act, cmd):
        p0, R0 = self.scene.physics.controller_eef_pose()
        a = np.clip(np.asarray(act, dtype=np.float64), -1, 1)
        ref_p = p0 + 0.05 * a[:3]
        ref_R = self.prev if np.all(a[3:6] == 0) else exp_so3(0.5 * a[3:6]) @ R0
        tp, tR = self.scene.target_to_world(cmd)
        self.pos, self.ori = max(self.pos, float(np.abs(tp - ref_p).max())), max(self.ori, rot_angle(tR, ref_R))
        self.prev, self.n = ref_R, self.n + 1

    def summary(self):
        return {"max_pos": round(self.pos, 8), "max_ori": round(self.ori, 8), "steps": self.n}

    def pop(self):
        """取走并清零统计（沿用的目标朝向 prev 不清，延续段接着用）。"""
        s = self.summary()
        self.pos, self.ori, self.n = 0.0, 0.0, 0
        return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)                        # train_libero.py 保存的 checkpoint
    ap.add_argument("--episodes", type=int, default=50)             # 每条指令的回合数
    ap.add_argument("--seed", type=int, default=0)                  # 扩散采样的随机种子
    ap.add_argument("--videos", type=int, default=2)                # 每条指令录前几个回合
    ap.add_argument("--max_steps", type=int, default=300)           # 每回合上限
    ap.add_argument("--instr", default=None)                        # 只评估这些指令编号，逗号分隔（默认全部）
    ap.add_argument("--out", default=None)                          # 结果目录（默认在 checkpoint 旁边）
    ap.add_argument("--compare_to", default=None)                   # 另一次运行的 results.json，逐回合对照
    ap.add_argument("--control", default="delta", choices=("delta", "absolute"))   # 环境的控制模式（LiberoGoalScene(control=...)）
    ap.add_argument("--record_events", default=None)                # 诊断（默认关）：被操作物体名，逐回合记录第一次闭合的事件（EventRecorder）
    # 诊断（默认关）：感知扰动，只改策略看到的物体 / 标记点位姿（cerebel.evaluation.diagnostics.ObsPerturbation）
    ap.add_argument("--obs_noise", default=None, choices=NOISE_KINDS)  # offset / jitter / bias / yawflip
    ap.add_argument("--noise_scale", type=float, default=0.0)       # 米（offset、bias：偏移大小；jitter：σ）
    ap.add_argument("--noise_objects", default=",".join(OBJECTS))   # offset / bias / yawflip 作用的物体，逗号分隔
    ap.add_argument("--noise_prob", type=float, default=0.1)        # yawflip：每帧跳变的概率
    # 诊断（默认关）：被操作物体挪一个固定的水平偏移（每回合方向随机），obs = 只改观测位置，real = 真实挪动、观测如实
    ap.add_argument("--displace", default=None, choices=("obs", "real", "obs_demo", "obs_ref"))   # obs_demo：观测换成示教里的另一个初始位置
    ap.add_argument("--displace_object", default=None)              # 被挪的物体（OBJECTS 里的名字）
    ap.add_argument("--displace_scale", type=float, default=0.05)   # 偏移大小（米）
    ap.add_argument("--displace_from", default=None)                # obs_ref：主测的 results.json（逐回合取实际观测偏移的单位方向）
    # 评估用的记录与核对（默认关）
    ap.add_argument("--record_full", action="store_true")           # 挪动的全精度记录（offset_full；real：start_pos_full、settled_pos_full）
    ap.add_argument("--expect_sha256", default=None)                # 载入前核 checkpoint 文件的 SHA-256
    ap.add_argument("--expect_ema", default=None)                   # 载入后核 EMA 权重的摘要（weights_digest，16 位）
    # 补录（默认关，二代 V2.1）：见文件开头
    ap.add_argument("--episode_list", default=None)                 # 只跑这些回合编号，逗号分隔（代替 --episodes）
    ap.add_argument("--extend", type=int, default=0)                # 谓词首次成立后再执行的步数
    ap.add_argument("--record_steps", action="store_true")          # 每回合一个逐步记录 npz
    args = ap.parse_args()
    if (args.episode_list is not None or args.extend or args.record_steps) and (args.displace or args.obs_noise):
        raise SystemExit("--episode_list、--extend、--record_steps 不能与 --displace 或 --obs_noise 同时用")
    if args.extend < 0:
        raise SystemExit("--extend 不能是负数")
    todo_eps = parse_episodes(args)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    identity = None
    if args.expect_sha256:                                          # 身份核对：载入前核文件哈希
        sha = sha256_file(args.ckpt)
        if sha != args.expect_sha256:
            raise SystemExit(f"checkpoint 文件的 SHA-256 不符：{sha}，应为 {args.expect_sha256}")
        identity = {"sha256": sha}
    assert (args.displace == "obs_ref") == bool(args.displace_from), "--displace obs_ref 与 --displace_from 要一起用"
    policy, a, cfg, ck = load_policy(args.ckpt, dev)
    if args.expect_ema:                                             # 身份核对：载入后的 EMA 权重摘要
        ema = weights_digest(policy.state_dict())
        if ema != args.expect_ema:
            raise SystemExit(f"载入后的 EMA 摘要不符：{ema}，应为 {args.expect_ema}")
        identity = dict(identity or {}, ema=ema)
    policy_spec = policy_action_spec(a)                             # 旧 checkpoint 没有记录：OSC_POSE 的增量动作
    if policy_spec.kind == "eef_target" and args.control != "absolute":
        raise SystemExit("这个 checkpoint 输出末端目标位姿，要在绝对模式下评估：--control absolute")
    name = os.path.splitext(os.path.basename(args.ckpt))[0]
    noise_tag = f"_noise-{args.obs_noise}{args.noise_scale:g}" if args.obs_noise else ""
    if args.displace:
        assert not args.obs_noise, "--displace 与 --obs_noise 不能同时用"
        assert args.displace_object in OBJECTS, f"--displace_object 只能是 {OBJECTS}"
        noise_tag = f"_displace-{args.displace}{args.displace_scale:g}"
    noise_tag += "_abs" if args.control == "absolute" else ""
    noise_tag += ("_list" if args.episode_list is not None else "") + (f"_ext{args.extend}" if args.extend else "") + ("_rec" if args.record_steps else "")
    out = args.out or os.path.join(os.path.dirname(args.ckpt), f"eval_{name}_n{len(todo_eps)}_s{args.seed}{noise_tag}")
    noise_objects = [o for o in args.noise_objects.split(",") if o]
    assert all(o in OBJECTS for o in noise_objects), f"--noise_objects 只能是 {OBJECTS}"
    if os.path.exists(os.path.join(out, "results.json")):           # 不覆盖已有结果
        raise SystemExit(f"{out} 里已有 results.json，请换一个 --out")
    os.makedirs(os.path.join(out, "videos"), exist_ok=True)
    if args.record_steps:                                           # 逐步记录每个文件都带的运行信息
        os.makedirs(os.path.join(out, "steps"), exist_ok=True)
        prov = collect()
        run_info = {"git_commit": prov["git_commit"], "git_dirty": prov["git_dirty"], "git_diff_sha256": prov["git_diff_sha256"],
                    "ckpt": args.ckpt, "ckpt_sha256": sha256_file(args.ckpt), "ema": weights_digest(policy.state_dict()),
                    "control": args.control, "eval_args": eval_args_record(args)}

    specs = instruction_specs()                                     # 11 条指令：来源任务、完成谓词
    texts = [s["text"] for s in specs]
    missing = [t for t in texts if t not in ck["instructions"]]
    assert not missing, f"checkpoint 的指令表里没有：{missing}"
    instr_vecs = [ck["instruction_embeddings"][ck["instructions"].index(t)] for t in texts]  # 按文本查，不按位置
    name_emb = ck.get("name_embeddings")                            # 开了 --object_names 才有
    assert bool(getattr(a, "object_names", False)) == (name_emb is not None)
    todo = [int(x) for x in args.instr.split(",")] if args.instr else list(range(len(specs)))
    print(f"checkpoint {args.ckpt}（epoch {ck['epoch'] + 1}），object_names={name_emb is not None}，"
          f"每条指令 {len(todo_eps)} 回合，上限 {args.max_steps} 步，种子 {args.seed}", flush=True)

    demo_points = {}                                                # obs_demo：每条指令训练示教里被操作物体的初始位置
    if args.displace == "obs_demo":
        demo_points = {k: demo_start_positions(cfg, a.n_val_demos, a.split_seed, texts[k], args.displace_object) for k in todo}
    ref_main = load_ref_main(args.displace_from, args, todo) if args.displace == "obs_ref" else {}
    results, scene, scene_tid = [], None, None
    for k in todo:
        spec, t0 = specs[k], time.time()
        if spec["task_id"] != scene_tid:                            # 同一个任务的指令（3、4）共用场景
            if scene is not None:
                scene.close()
            scene, scene_tid = LiberoGoalScene(spec["task_id"], control=args.control, substeps=args.record_steps), spec["task_id"]
        if spec["text"] == SPLIT_INSTRUCTIONS[1]:                   # "把碗放进上层抽屉"：示教的切分时刻
            starts = split_frame_starts(cfg, a, scene)
            source = (f"任务 3 示教在 split_frame 时刻的状态（{len(starts)} 条，循环使用），"
                      f"设施放在示教录制时的位置")
        else:
            starts = [(s, f"init_states[{i}]", None) for i, s in enumerate(scene.init_states)]
            source = (f"LIBERO 官方初始状态 scene.init_states（{len(starts)} 个，循环使用），"
                      f"设施位置由 env.reset() 按回合种子随机放置")
        slug = re.sub(r"[^a-z0-9]+", "_", spec["text"].lower()).strip("_")
        episodes, skipped = [], []
        log = StepLog(scene, spec["goal"]) if args.record_steps else None
        for i_ep, ep in enumerate(todo_eps):                        # 默认 i_ep = ep
            start, start_desc, fixtures = starts[ep % len(starts)]
            seed = args.seed + 1000 * k + ep                        # 本回合的种子
            rec = VideoRecorder(scene, cameras=("agentview", "robot0_eye_in_hand")) if i_ep < args.videos else None
            perturb = (ObsPerturbation(args.obs_noise, args.noise_scale, noise_objects,
                                       np.random.default_rng([NOISE_SALT, seed]), prob=args.noise_prob)
                       if args.obs_noise else None)
            start_state, moved = None, None
            if args.displace == "obs_demo":                        # 示教范围内只改观测：第一帧时选点（见 DemoPointOffset）
                perturb = DemoPointOffset(args.displace_object, demo_points[k], np.random.default_rng([NOISE_SALT, seed]))
            elif args.displace == "obs_ref":                        # 0.5 毫米参照：主测同一回合的方向，只改观测
                main = ref_main[k].get(seed, "main_missing")
                off, unit = (None, None) if isinstance(main, str) else ref_offset(main, args.displace_scale)
                if off is None:                                     # 拿不到同方向：记为缺失，不跑
                    why = main if isinstance(main, str) else "main_zero_offset"
                    skipped.append({"episode": ep, "seed": seed, "start": start_desc,
                                    "displace": {"ok": False, "why": why, "mode": "obs_ref", "object": args.displace_object}})
                    continue
                moved = {"ok": True, "offset": off, "offset_full": off, "unit": unit, "main_offset_full": main,
                         "scale": args.displace_scale}
                perturb = ObsPerturbation("offset", args.displace_scale, [args.displace_object], None, offset=[off])
            elif args.displace:                                     # 选方向（与真实挪动同一个随机数种子 → 同一个方向）
                moved, start_state = choose_displacement(scene, start, seed, fixtures, args.displace_object,
                                                         args.displace_scale, spec["goal"],
                                                         np.random.default_rng([NOISE_SALT, seed]),
                                                         full=args.record_full and args.displace == "real")
                if not moved["ok"]:                                 # 几个方向都无效：不跑这个回合，单独记下
                    skipped.append({"episode": ep, "seed": seed, "start": start_desc, "displace": moved})
                    continue
                if args.displace == "obs":                          # 只改观测：重新 reset（与不挪时相同的起点），观测里挪
                    start_state = None
                    perturb = ObsPerturbation("offset", args.displace_scale, [args.displace_object], None,
                                              offset=[moved["offset"]])
            r = run_episode(scene, policy, start, fixtures, k, specs, instr_vecs[k], name_emb, cfg, args.max_steps,
                            seed, dev, rec=rec, title=f"#{k} {spec['text']}", perturb=perturb, start_state=start_state,
                            policy_spec=policy_spec, event_object=args.record_events, extend=args.extend, log=log)
            r.update(episode=ep, start=start_desc, seed=seed, fixtures="demo" if fixtures else "random")
            if log is not None:                                     # tau：谓词首次成立的步；超时失败为 None
                r["steps_file"] = os.path.join("steps", f"{k:02d}_ep{ep:03d}.npz")
                log.save(os.path.join(out, r["steps_file"]),
                         dict(run_info, instr=k, text=spec["text"], episode=ep, seed=seed, start=start_desc, fixtures=r["fixtures"],
                              tau=r["steps"] if r["success"] else None))
            if perturb is not None:
                r["obs_noise"] = perturb.summary()
            if args.displace == "obs_demo":
                r["displace"] = dict(perturb.summary(), mode=args.displace)
                if args.record_full:                                # 实际观测偏移的全精度值（summary 按 0.01 毫米舍入）
                    r["displace"]["offset_full"] = perturb.offset.tolist()
            if moved is not None:
                r["displace"] = dict(moved, mode=args.displace, object=args.displace_object)
                if args.record_full and args.displace == "obs":
                    r["displace"]["offset_full"] = list(moved["offset"])
            if rec is not None:
                r["video"] = str(rec.save(os.path.join(out, "videos", f"{k:02d}_{slug}_ep{ep:02d}_"
                                                                     f"{'succ' if r['success'] else 'fail'}.mp4")))
            episodes.append(r)
        n = len(episodes)
        if n == 0 and not (args.displace and len(skipped) == len(todo_eps) > 0 and all(map(skip_reason, skipped))):
            raise SystemExit(f"#{k}：没有跑任何回合，而且不是每个计划回合都有带原因的跳过记录")
        succ = [e for e in episodes if e["success"]]
        p = len(succ) / n if n else None                            # n = 0：每个计划回合都跳过了（各有原因），成功率记 null
        res = {"index": k, "text": spec["text"], "task_id": spec["task_id"], "goal": spec["goal"],
               "start_source": source, "n": n, "successes": len(succ), "success_rate": p,
               "stderr": float(np.sqrt(p * (1 - p) / n)) if n else None,
               "mean_steps_success": float(np.mean([e["steps"] for e in succ])) if succ else None,
               "goal_true_at_start": sum(e["goal_true_at_start"] for e in episodes),
               "episodes": episodes}
        if args.displace:                                           # 挪动无效、没有跑的回合（不计入 n）
            res["skipped_episodes"] = skipped
        results.append(res)
        steps = f"{res['mean_steps_success']:.1f}" if succ else "-"
        warn = f"  ⚠ 开始时目标已成立 {res['goal_true_at_start']} 回合" if res["goal_true_at_start"] else ""
        if args.displace == "obs_demo":
            far = [e["displace"]["dist"] for e in episodes if not e["displace"]["in_range"]]
            warn += f"  示教点：{len(episodes) - len(far)} 回合在 {DEMO_DIST} 米内，{len(far)} 回合用最远的点（{far}）"
        elif args.displace == "obs_ref":
            warn += f"  参照：{len(skipped)} 回合拿不到主测方向（未跑）"
        elif args.displace:
            retried = sum(e["displace"]["tries"] > 1 for e in episodes)
            warn += f"  挪动：{len(skipped)} 回合 {DISPLACE_TRIES} 次都无效（未跑），{retried} 回合重抽过方向"
        rate = f"{p:6.1%} ± {res['stderr']:5.1%}" if n else f"{'—':>6} ± {'—':>5}"
        print(f"#{k:<2d} {len(succ):3d}/{n:<3d} {rate}  成功平均 {steps:>5} 步  "
              f"{time.time() - t0:4.0f}s  {spec['text']}{warn}", flush=True)
    if scene is not None:
        scene.close()

    # ---------------- 混淆矩阵：行 = 下达的指令，列 = 实际达成的指令 ----------------
    N = len(specs)
    counts = np.zeros((N, N), int)                                  # 达成（开始时假、结束时真）的回合数
    available = np.zeros((N, N), int)                               # 该格谓词可计算的回合数
    for res in results:
        for e in res["episodes"]:
            for j in range(N):
                if j not in e["unavailable"]:
                    available[res["index"], j] += 1
                    counts[res["index"], j] += j in e["achieved"]
    print("\n混淆矩阵（行：下达的指令，列：实际达成的指令；数值为回合数；- 不可用，* 部分回合不可用）")
    print("      " + "".join(f"{f'#{j}':>5}" for j in range(N)))
    for res in results:
        i = res["index"]
        cells = []
        for j in range(N):
            if available[i, j] == 0:
                cells.append(f"{'-':>5}")
            else:
                cells.append(f"{counts[i, j]:>4}" + ("*" if available[i, j] < res["n"] else " "))
        print(f"  #{i:<2d} " + "".join(cells))
    rates = [r["success_rate"] for r in results if r["success_rate"] is not None]   # n = 0 的指令不参与平均
    mean_rate = float(np.mean(rates)) if rates else None
    print(f"\n{len(results)} 条指令的平均成功率 {mean_rate:.1%}" if mean_rate is not None else f"\n{len(results)} 条指令都没有跑任何回合，平均成功率记 null")
    for k, t in enumerate(texts):
        print(f"  #{k:<2d} {t}")
    compare = compare_runs(results, args.compare_to) if args.compare_to else None
    if compare:
        print(f"与 {args.compare_to} 逐回合对照（{'、'.join(EPISODE_KEYS)}）：{compare['same']}/{compare['n']} 相同；"
              f"不同（指令, 回合）{compare['differs']}")

    report = {"ckpt": os.path.abspath(args.ckpt), "epoch": ck["epoch"] + 1, "train_args": ck["args"],
              "eval_args": eval_args_record(args), "instructions": texts, "mean_success_rate": mean_rate,
              "per_instruction": results,
              "confusion": {"rows": "下达的指令", "cols": "实际达成的指令（开始时为假、结束时为真）",
                            "counts": counts.tolist(), "available": available.tolist()}}
    if compare:
        report["compare"] = compare
    if identity is not None:
        report["identity"] = identity
    with open(os.path.join(out, "results.json"), "w") as f:
        json.dump(report, f, ensure_ascii=False, indent=1)
    print(f"结果已保存到 {os.path.join(out, 'results.json')}")


if __name__ == "__main__":
    main()
