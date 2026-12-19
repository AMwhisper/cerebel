"""任务链评估：写死的上层给出两条原子指令，中间层依次执行（cerebel.runtime 的事件接口）。

    python -u scripts/run_chain.py                                   # 任务 3，stalled 只报告（默认），50 回合
    python -u scripts/run_chain.py --preconditions                   # 任务 3 + 上层每 20 步检查前置条件
    python -u scripts/run_chain.py --on_stall retry                  # 最早的一版：stalled 后重新下达一次
    python -u scripts/run_chain.py --chain C3 --reposition --on_timeout reissue   # 超时后以 new 模式重下一次（"聪明的脚本"）
    python -u scripts/run_chain.py --chain C1 [--reposition]         # 组合任务 C1 / C2 / C3 / C4，可开起始区域移位
    python -u scripts/run_chain.py --episodes 5                      # 快速跑通
    python -u scripts/run_chain.py ... --compare_to <另一次的 results.json>   # 逐回合对照
    python -u scripts/run_chain.py --chain C3 --reposition --done_hold 1    # 关掉消抖（旧行为：谓词一成立就交接）
    python -u scripts/run_chain.py --chain C2 --reposition --zero_knob      # 诊断：放碗时策略看到的旋钮置 0
    python -u scripts/run_chain.py --chain C1 --reposition --reset_unmoved  # 诊断：每条指令没动过的关节，策略看到训练值

计划（--chain）：
  task3  "open the top drawer of the cabinet" → "put the bowl in the top drawer of the cabinet"（前置条件：上层抽屉 open）
         最终成功 = 任务 3 的完整 BDDL 目标（只有 in(碗, 上层抽屉区域)，没有 open）
  C1     "open the middle drawer of the cabinet" → "turn on the stove"
  C2     "turn on the stove" → "put the bowl on the stove"
  C3     "put the wine bottle on the rack" → "open the middle drawer of the cabinet"
  C4     "turn on the stove" → "open the middle drawer of the cabinet"（反向的 C1）
         C1~C4 的最终成功 = 两条指令的完成谓词在回合结束时同时成立
  起点     第一条指令所属任务的官方 50 个初始状态（scene.init_states），设施按回合种子随机摆放（与 eval_libero.py 相同）。
  种子     回合种子 = --seed + 1000 × 第一条指令的编号 + 回合号，与 eval_libero.py 里第一条指令的回合种子相同：
           同一回合的起始状态、设施摆放、扩散采样噪声都相同，阶段 1 在上层不干预时应与单独评估逐步相同（结果里核对）。
  事件     done（当前指令的完成谓词成立，谓词来自 instruction_specs）、stalled（StallDetector，默认值见
           scripts/calibrate_stall.py 的校准）、timeout（单条指令满 --max_steps 步；重新下达、被打断后回来都不重置）、
           reposition（移到起始区域完成）。
  stalled  --on_stall report（默认）：只记录并通知上层，上层不采取行动，阶段失败只由 timeout 判定；
           --on_stall retry：重新下达同一条指令一次，再次 stalled 判失败。
  timeout  --on_timeout finish（默认）：阶段失败，回合结束；--on_timeout reissue：以 new 模式重新下达同一条指令一次
           （新的 --max_steps 预算，切换时照常检查起始区域、可能移位），再次 timeout 才判失败；
           与大模型上层"timeout 后重选同一条"的映射相同，作为 run_upper.py 的对照。回合总步数仍受 LIBERO 的 1000 步上限限制。
  前置条件 --preconditions：上层每 --tick_every 步检查一次当前计划步骤的前置条件（v0 用仿真谓词，即真值；以后换成视觉判断），
           不成立就插入恢复它的指令，完成后回到原指令；每个回合最多插入 --max_inserts 次。
  消抖     --done_hold N：完成谓词连续成立 N 步才报告 done（本脚本默认 10，见 C3/任务 3 的对照；
           runtime 库本身默认 1）。上层和评估方都不受影响。
  诊断     --zero_knob：执行"put the bowl on the stove"时，策略看到的炉灶旋钮置 0（训练数据里这条指令的旋钮全是 0）。
           只改策略输入，完成判断、停滞检测、评估都用真实状态。这是检验 C2 失败原因的诊断，不是修复。
           --reset_unmoved：--zero_knob 的推广，不针对具体关节。启动时从训练片段（与训练相同的划分）算出每条指令
           "从来没动过的关节"——每个训练片段里变化范围都小于 5 毫米（滑动关节）/ 0.05 弧度（转动关节，类型从 MuJoCo 模型读）——
           以及它们在训练数据里的取值（所有帧的均值）。执行某条指令时，策略看到的这些关节换成训练值；同样只改策略输入。
           两个诊断不能同时开。
  起始区域 切换到下一条指令时，总是记录末端离该指令起始区域（data/cerebel/start_regions.json，
           scripts/compute_start_regions.py）的距离；--reposition 时超过阈值就先用固定的 OSC 动作移过去（runtime.Repositioner）。
评估方另外记录（上层和中间层都看不到，不影响它们的行为）：移位前后第一条指令的完成谓词；任务 3 里阶段 2 上层抽屉
open 谓词由真变假（"抽屉被推回"）的时刻、拉开量、夹爪里有没有碗（robosuite 的 _check_grasp：两侧指垫都接触到碗）；
每一步的末端位置与朝向、所在阶段、这一步是移位器（r）还是策略（p）在动（在执行动作之前判断）；
每一步机械臂（含夹爪）与各设施 geom 的接触。geom 标签 = "刚体名:geom 名"，抽屉把手另标"(把手)"：带滑动关节的设施刚体里，
geom 中心沿拉开方向（关节轴 × 关节范围均值的符号，刚体坐标系）距最外侧 geom 不到 2.5 厘米的那些（把手横杆与两根支柱；
前面板在横杆后 2.7 厘米）。每一步的设施关节、夹爪两指、4 个物体的位置与朝向（world）。汇总按"移位后第一条指令的谓词是否仍成立 × 阶段 2 成败"分组统计接触。
阶段 2 的策略开始时还记下目标抽屉所在设施的几何（route_geom），供 scripts/route_metrics.py 做路线统计。
诊断 --reset_unmoved_objects：启动时从训练片段算出每条指令"从来没被移动过的物体"（每个训练片段里相对片段第一帧的最大位移
都小于 1 厘米；被碰到的物体会动 1.5 厘米以上，没碰到的最多 0.7 厘米）；执行该指令时策略看到的这些物体的位姿换成本回合第一帧的位姿。
只改策略输入；可以与 --reset_unmoved 或 --zero_knob 同时用（先换关节，再换物体）。
--reset_unmoved_objects 可带一个值：both（默认，不带值时也是它）= 位置和朝向都换；pos = 只换位置、朝向保持真实值；
rot = 只换朝向、位置保持真实值。输出目录后缀 _resetobjs（both）、_resetobjs_pos、_resetobjs_rot。
输出：整条链与各阶段的成功率，与单独评估成功率之积对比；失败的阶段、事件、步数；第二阶段开始时离起始区域的距离；
移位的步数与结果。结果存成 JSON，视频每 --video_every 个回合录 1 个，失败的全部录下来。
"""
import argparse, collections, json, os, time                         # 标准库

import numpy as np                                                  # 数值计算
import torch                                                        # 策略推理
from eval_libero import load_policy                                 # 同目录：按 checkpoint 重建策略、载入 EMA 权重
from cerebel.config import ROOT
from cerebel.data.libero_goal import SPLIT_INSTRUCTIONS, load_segments, split_by_demo
from cerebel.obs.libero_goal import split_obs
from cerebel.envs.libero_goal import JOINTS, OBJECTS, OPEN_TOP_DRAWER, LiberoGoalScene, instruction_specs
from cerebel.envs.render import VideoRecorder
from route_metrics import (contact_tables, first_contacts, route_geometry,   # 同目录：接触与路线几何（评估方记录）
                           target_drawer_joint, touched_labels)
from cerebel.runtime import (MAX_INSTR_STEPS, REGION_K, REGION_MIN, STALL_DIST, STALL_WINDOW, TICK_EVERY, Cerebel,
                             Repositioner, ScriptedPlanner, StallDetector, run_episode)

OPEN, PUT = SPLIT_INSTRUCTIONS
MID, STOVE = "open the middle drawer of the cabinet", "turn on the stove"
CHAINS = {                                                          # 上层的计划：（指令, 前置条件）
    "task3": [(OPEN, None), (PUT, OPEN_TOP_DRAWER)],
    "C1": [(MID, None), (STOVE, None)],
    "C2": [(STOVE, None), ("put the bowl on the stove", None)],
    "C3": [("put the wine bottle on the rack", None), (MID, None)],
    "C4": [(STOVE, None), (MID, None)],
}
RESTORE = [(OPEN_TOP_DRAWER, OPEN)]                                 # 前置条件不成立时插入的指令
REGIONS_PATH = ROOT / "data/cerebel/start_regions.json"
HOLD = 10                                                           # 事件或上层命令发生时画面停留的帧数（0.5 秒）
KNOB = JOINTS.index("flat_stove_1_button")                          # fixture_qpos 里炉灶旋钮的下标
KNOB_ZERO_FOR = "put the bowl on the stove"                         # --zero_knob 只在执行这条指令时生效
UNMOVED_TOL = {"slide": 0.005, "hinge": 0.05}                       # --reset_unmoved：变化小于它算"没动过"（米 / 弧度）
OBJ_UNMOVED_TOL = 0.01                                              # --reset_unmoved_objects：片段内位移小于它算"没被移动过"（米）


def zero_knob(state, instruction):
    """诊断用的观测变换：执行 KNOB_ZERO_FOR 时，把策略看到的旋钮置 0。返回新字典，不改真实状态。"""
    if instruction != KNOB_ZERO_FOR:
        return state
    state = dict(state)
    state["fixture_qpos"] = state["fixture_qpos"].copy()
    state["fixture_qpos"][KNOB] = 0.0
    return state


def joint_kinds(scene):
    """JOINTS 里每个关节的类型，从 MuJoCo 模型读出：'slide'（滑动，米）/ 'hinge'（转动，弧度）。"""
    m = scene.env.env.sim.model
    kinds = {2: "slide", 3: "hinge"}                                # mjJNT_SLIDE、mjJNT_HINGE
    return [kinds[int(m.jnt_type[m.joint_name2id(j)])] for j in JOINTS]


def unmoved_joints(cfg, n_val_demos, split_seed, kinds):
    """训练片段里每条指令"从来没动过的关节"和它们的训练取值。

    没动过 = 这条指令的每个训练片段里，该关节的变化范围 max − min 都小于 UNMOVED_TOL[关节类型]。
    训练取值 = 这些片段所有帧里该关节的均值（另记最小值、最大值和片段内最大变化范围）。
    划分与 train_libero.py 相同，只用训练集。返回 {指令: {关节下标: {"joint", "value", "min", "max", "max_range"}}}。
    """
    segments, instructions, _ = load_segments(cfg)
    train, _ = split_by_demo(segments, n_val_demos, split_seed)
    out = {}
    for k, text in enumerate(instructions):
        q = [split_obs(s["obs"], cfg)["fixture"] for s in train if s["instr"] == k]   # 每段 [T, 关节数]
        rng = np.max([x.max(0) - x.min(0) for x in q], axis=0)
        allq = np.concatenate(q)
        out[text] = {j: {"joint": JOINTS[j], "value": float(allq[:, j].mean()), "min": float(allq[:, j].min()),
                         "max": float(allq[:, j].max()), "max_range": float(rng[j])}
                     for j in range(len(JOINTS)) if rng[j] < UNMOVED_TOL[kinds[j]]}
    return out


def unmoved_objects(cfg, n_val_demos, split_seed):
    """训练片段里每条指令"从来没被移动过的物体"：这条指令的每个训练片段里，物体相对片段第一帧的最大位移都小于
    OBJ_UNMOVED_TOL。划分与 train_libero.py 相同。返回 {指令: {物体下标: {"object", "max_disp"}}}。"""
    segments, instructions, _ = load_segments(cfg)
    train, _ = split_by_demo(segments, n_val_demos, split_seed)
    out = {}
    for k, text in enumerate(instructions):
        pos = [split_obs(s["obs"], cfg)["objects"][:, :, :3] for s in train if s["instr"] == k]   # 每段 [T, 物体数, 3]
        mx = np.max([np.linalg.norm(p - p[:1], axis=-1).max(0) for p in pos], axis=0)
        out[text] = {i: {"object": OBJECTS[i], "max_disp": float(mx[i])} for i in range(len(OBJECTS)) if mx[i] < OBJ_UNMOVED_TOL}
    return out


def reset_objects(table, first, mode="both"):
    """观测变换：执行某条指令时，把它"从来没被移动过的物体"的位姿换成本回合第一帧（first）的位姿。只改策略输入。

    mode：both = 位置和朝向都换；pos = 只换位置；rot = 只换朝向（obj_quat，xyzw）。
    """
    assert mode in ("both", "pos", "rot"), mode
    def transform(state, instruction):
        fixed = table.get(instruction)
        if not fixed:
            return state
        state = dict(state)
        state["obj_pos"], state["obj_quat"] = state["obj_pos"].copy(), state["obj_quat"].copy()
        for i in fixed:
            if mode in ("both", "pos"):
                state["obj_pos"][i] = first["obj_pos"][i]
            if mode in ("both", "rot"):
                state["obj_quat"][i] = first["obj_quat"][i]
        return state
    return transform


def compose(f, g):
    """先 f 后 g 的观测变换（任一为 None 时返回另一个）。"""
    if f is None or g is None:
        return f or g
    return lambda state, instruction: g(f(state, instruction), instruction)


def reset_unmoved(table):
    """观测变换：执行某条指令时，把它"从来没动过的关节"换成训练取值。只改策略输入，返回新字典、不改真实状态。"""
    def transform(state, instruction):
        fixed = table.get(instruction)
        if not fixed:
            return state
        state = dict(state)
        state["fixture_qpos"] = state["fixture_qpos"].copy()
        for j, v in fixed.items():
            state["fixture_qpos"][j] = v["value"]
        return state
    return transform


def intervened(e):
    """这个回合上层或中间层是否改变过执行（重新下达、插入、回到原指令、移位）。stalled 只报告不算。"""
    if "commands" in e:
        return (any(c["mode"] != "new" or c["reason"] == "precondition" for c in e["commands"])
                or any(x["kind"] == "reposition" for x in e["events"]))
    return any(x["kind"] == "stalled" for x in e["events"])        # 旧格式（只有 retry 模式）：stalled 即重新下达


def episode_key(e):
    """逐回合对照用：结果、总步数、全部事件。"""
    return (e["success"], e["steps"], [(x["kind"], x["instruction"], x["step"], x["instr_step"]) for x in e["events"]])


def stage_stats(e, n_stages):
    """上层的记录 → 每个阶段 {reached, done, steps（从阶段开始到完成，含插入的指令与移位）}。"""
    start = {t["stage"]: t["step"] for t in e["trace"] if t["what"] == "stage_start"}
    done = {t["stage"]: t["step"] for t in e["trace"] if t["what"] == "stage_done"}
    return [{"reached": i in start, "done": i in done, "steps": done[i] - start[i] if i in done else None}
            for i in range(n_stages)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="runs/libero/names/ep0100.pt")
    ap.add_argument("--chain", choices=tuple(CHAINS), default="task3")
    ap.add_argument("--episodes", type=int, default=50)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max_steps", type=int, default=MAX_INSTR_STEPS)     # 单条指令的步数上限
    ap.add_argument("--stall_window", type=int, default=STALL_WINDOW)     # W（步）
    ap.add_argument("--stall_dist", type=float, default=STALL_DIST)       # D（米）
    ap.add_argument("--on_stall", choices=("report", "retry"), default="report")
    ap.add_argument("--max_retries", type=int, default=1)                 # retry 模式下重新下达的次数
    ap.add_argument("--on_timeout", choices=("finish", "reissue"), default="finish")   # timeout 后：结束 / 以 new 模式重下一次
    ap.add_argument("--preconditions", action="store_true")               # 上层检查前置条件（默认关闭）
    ap.add_argument("--tick_every", type=int, default=TICK_EVERY)         # 上层慢环的周期（步）
    ap.add_argument("--max_inserts", type=int, default=2)                 # 每个回合最多插入几次
    ap.add_argument("--reposition", action="store_true")                  # 切换指令时不在起始区域就先移位（默认关闭）
    ap.add_argument("--regions", default=str(REGIONS_PATH))               # scripts/compute_start_regions.py 的输出
    ap.add_argument("--done_hold", type=int, default=10)                 # 完成谓词连续成立几步才报告 done（1 = 不消抖）
    ap.add_argument("--zero_knob", action="store_true")                   # 诊断：放碗时策略看到的旋钮置 0
    ap.add_argument("--reset_unmoved", action="store_true")               # 诊断：没动过的关节，策略看到训练值
    ap.add_argument("--reset_unmoved_objects", nargs="?", const="both", default=None,   # 诊断：没被移动过的物体，策略看到
                    choices=("both", "pos", "rot"))                       # 本回合第一帧的位姿（both / 只换位置 / 只换朝向）
    ap.add_argument("--video_every", type=int, default=10)                # 每 N 个回合录 1 个（失败的全部录）
    ap.add_argument("--focus", default="")                                # 单独列出这些回合的结局，如 0,41
    ap.add_argument("--compare_to", default=None)                         # 另一次运行的 results.json，逐回合对照
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    policy, a, cfg, ck = load_policy(args.ckpt, dev)
    plan = CHAINS[args.chain]
    name = os.path.splitext(os.path.basename(args.ckpt))[0]
    tag = (args.on_stall + ("_reissue" if args.on_timeout == "reissue" else "") + ("_precond" if args.preconditions else "")
           + ("_repo" if args.reposition else "")
           + (f"_hold{args.done_hold}" if args.done_hold != 1 else "") + ("_zeroknob" if args.zero_knob else "")
           + ("_resetunmoved" if args.reset_unmoved else "") + (("_resetobjs" + ("" if args.reset_unmoved_objects == "both" else "_" + args.reset_unmoved_objects))
              if args.reset_unmoved_objects else ""))
    assert not (args.zero_knob and args.reset_unmoved), "--zero_knob 与 --reset_unmoved 不能同时开"
    prefix = "chain" if args.chain == "task3" else f"chain_{args.chain}"
    out = args.out or os.path.join(os.path.dirname(args.ckpt), f"{prefix}_{name}_n{args.episodes}_s{args.seed}_{tag}")
    if os.path.exists(os.path.join(out, "results.json")):           # 不覆盖已有结果
        raise SystemExit(f"{out} 里已有 results.json，请换一个 --out")
    os.makedirs(os.path.join(out, "videos"), exist_ok=True)

    specs = instruction_specs()
    texts = [s["text"] for s in specs]
    goal_of = {s["text"]: s["goal"] for s in specs}                  # 每条原子指令的完成谓词
    table = dict(zip(ck["instructions"], ck["instruction_embeddings"]))
    encode = lambda t: table[t]                                     # v0：查 checkpoint 里的 CLIP 向量表（按文本）
    name_emb = ck.get("name_embeddings")
    assert bool(getattr(a, "object_names", False)) == (name_emb is not None)
    assert all(t in table for t, _ in plan), "checkpoint 的指令表里缺少计划里的指令"
    regions = json.load(open(args.regions))["instructions"]
    assert all(t in regions for t, _ in plan), "起始区域文件里缺少计划里的指令"

    k_first = texts.index(plan[0][0])                               # 第一条指令在 eval_libero.py 里的编号
    scene = LiberoGoalScene(specs[k_first]["task_id"])              # 第一条指令所属任务的场景与官方初始状态
    if args.chain == "task3":
        task, final_goals = scene.task.language, [scene.goal_predicates]   # 任务 3 的完整 BDDL 目标
        assert goal_of[OPEN] == OPEN_TOP_DRAWER                     # 插入的指令确实能恢复这个前置条件
    else:
        task, final_goals = f"{args.chain}: " + " -> ".join(t for t, _ in plan), [goal_of[t] for t, _ in plan]
    monitor = plan[1][1]                                            # 阶段 2 的前置条件（只有任务 3 有）：逐步记录它何时变假
    ctrl = scene.env.env.robots[0].controller
    assert np.allclose(ctrl.input_max, 1) and np.allclose(ctrl.input_min, -1) and np.allclose(ctrl.output_min, -ctrl.output_max)
    repositioner = Repositioner(pos_scale=float(ctrl.output_max[0]), rot_scale=float(ctrl.output_max[3])) if args.reposition else None
    max_total = 1000 - scene.settle_steps                           # LIBERO 环境 1000 步上限（含落稳的 10 步）
    assert len(plan) * args.max_steps + (4 * repositioner.max_phase_steps if repositioner else 0) <= max_total

    unmoved = None                                                  # --reset_unmoved：每条指令没动过的关节与训练值
    if args.reset_unmoved:
        unmoved = unmoved_joints(cfg, a.n_val_demos, a.split_seed, joint_kinds(scene))
        for t, _ in plan:
            print(f"  没动过的关节（{t}）：" + ("、".join(f"{v['joint']}={v['value']:.4g}（训练 {v['min']:.3g}~{v['max']:.3g}，"
                                                         f"片段内最大变化 {v['max_range']:.3g}）" for v in unmoved[t].values()) or "无"))
    transform = zero_knob if args.zero_knob else reset_unmoved(unmoved) if args.reset_unmoved else None
    unmoved_objs = None                                             # --reset_unmoved_objects：每条指令没被移动过的物体
    if args.reset_unmoved_objects:
        unmoved_objs = unmoved_objects(cfg, a.n_val_demos, a.split_seed)
        for t, _ in plan:
            print(f"  没被移动过的物体（{t}）：" + ("、".join(f"{v['object']}（训练片段内最大位移 {v['max_disp'] * 100:.2f} 厘米）"
                                                         for v in unmoved_objs[t].values()) or "无"))
    route_joint = target_drawer_joint(scene.env.env.sim.model, goal_of[plan[1][0]])   # 阶段 2 的目标抽屉（路线统计用）

    robot_bodies, fixture_of, geom_label = contact_tables(scene)     # 评估方的接触记录用（定义见 route_metrics.py）
    label_fixture = {l: fixture_of[int(scene.env.env.sim.model.geom_bodyid[g])] for g, l in geom_label.items()}

    def grasped():                                                  # 评估方的记录：夹爪两侧指垫是否都接触到碗
        e = scene.env.env
        return bool(e._check_grasp(gripper=e.robots[0].gripper, object_geoms=e.objects_dict["akita_black_bowl_1"]))

    print(f"checkpoint {args.ckpt}（epoch {ck['epoch'] + 1}），object_names={name_emb is not None}")
    print(f"任务：{task}；场景 {scene.task.name}；计划 {plan}；最终目标 {final_goals}")
    print(f"stalled：{args.on_stall}；timeout：{args.on_timeout}；前置条件：{'每 %d 步检查，最多插入 %d 次' % (args.tick_every, args.max_inserts) if args.preconditions else '不检查'}；"
          f"起始区域：阈值 max({REGION_K:g} × rms 半径, {REGION_MIN * 100:g} 厘米)，"
          f"{'移位 ' + json.dumps(repositioner.params()) if repositioner else '只记录、不移位'}；"
          f"停滞检测 W={args.stall_window} 步、D={args.stall_dist * 100:g} 厘米；单条指令上限 {args.max_steps} 步；"
          f"done 消抖 {args.done_hold} 步；{'诊断：放碗时旋钮置 0；' if args.zero_knob else ''}"
          f"{'诊断：没动过的关节换成训练值；' if args.reset_unmoved else ''}"
          f"{'诊断：没被移动过的物体换成本回合第一帧的%s（阈值 %g 厘米）；' % ({'both': '位姿', 'pos': '位置（朝向保持真实值）', 'rot': '朝向（位置保持真实值）'}[args.reset_unmoved_objects], OBJ_UNMOVED_TOL * 100) if args.reset_unmoved_objects else ''}"
          f"{args.episodes} 回合，种子 {args.seed}；输出 {out}", flush=True)

    episodes, t_all = [], time.time()
    for ep in range(args.episodes):
        t0 = time.time()
        seed = args.seed + 1000 * k_first + ep
        init = scene.init_states[ep % len(scene.init_states)]
        state = scene.reset(init, seed=seed)                        # env.reset（设施按种子随机）→ 初始状态 → 10 步落稳
        mid = Cerebel(policy, cfg, encode=encode, is_done=lambda t: scene.check(goal_of[t]), name_emb=name_emb,
                      stall=StallDetector(window=args.stall_window, dist=args.stall_dist),
                      max_instr_steps=args.max_steps, device=dev, start_regions=regions, repositioner=repositioner,
                      done_hold=args.done_hold,
                      obs_transform=compose(transform, reset_objects(unmoved_objs, state, args.reset_unmoved_objects)
                                            if unmoved_objs else None))
        planner = ScriptedPlanner({task: plan}, on_stall=args.on_stall, max_retries=args.max_retries, on_timeout=args.on_timeout,
                                  check=scene.check if args.preconditions else None,   # 上层的感知：v0 用仿真谓词
                                  restore=RESTORE, max_inserts=args.max_inserts)
        rec = VideoRecorder(scene, cameras=("agentview", "robot0_eye_in_hand"))
        mon = {"event": "-", "upper": "-", "drawer_at_switch": None, "open": True, "pushbacks": [],
               "min_drawer": None, "checks": [], "first_after_repo": None, "first_true1": None,
               "actor": None, "traj": [], "contacts": [], "world": [], "policy2_start": None, "route_geom": None}

        def env_step(action):                                       # 执行之前记下这一步是移位器还是策略在动
            mon["actor"] = "r" if mid.repositioning else "p"
            return scene.step(action)

        def on_step(ev, cmds):
            drawer = -100 * float(mid.state["fixture_qpos"][0])      # 上层抽屉拉开量（厘米）
            # 评估方：逐步记录末端轨迹、执行者、机械臂与设施的接触（只读仿真，不影响行为）
            stage = min(planner.stage, len(plan) - 1)
            mon["traj"].append([mid.step, stage, mon["actor"], *np.round(mid.state["eef_pos"], 4).tolist(),
                                *np.round(mid.state["eef_quat"], 4).tolist()])
            touched = touched_labels(scene, robot_bodies, fixture_of, geom_label)
            if touched:
                mon["contacts"].append([mid.step, stage, mon["actor"], sorted(touched)])
            st = mid.state                                          # 评估方：设施关节、夹爪、物体位姿（只读）
            mon["world"].append([mid.step, *np.round(st["fixture_qpos"], 4).tolist(), *np.round(st["gripper_qpos"], 4).tolist(),
                                 *np.round(st["obj_pos"], 4).ravel().tolist(), *np.round(st["obj_quat"], 4).ravel().tolist()])
            if ev is not None and ev.kind == "reposition" and planner.stage >= 1:   # 阶段 2 的策略从下一步开始
                mon["policy2_start"] = mid.step                     # （阶段 1 超时重下时的移位不算）
            elif mon["policy2_start"] is None and cmds and any(c.kind == "instruct" and c.instruction == plan[1][0]
                                                                and c.mode == "new" for c in cmds) and not mid.repositioning:
                mon["policy2_start"] = mid.step                     # 没有移位：切换的那一步之后就是策略
            if mon["policy2_start"] == mid.step and route_joint:    # 阶段 2 策略开始时的柜子几何（路线统计用）
                mon["route_geom"] = route_geometry(scene, route_joint)
            # 评估方：阶段 1 谓词第一次成立的步数（= 单独评估判成功的那一步）。本步有事件时上层可能已经切到下一条指令，
            # 所以"这一步执行的是不是第一条指令"按事件所属的指令判断；没有事件时按当前阶段判断
            ran_first = (ev.instruction == plan[0][0] if ev is not None
                         else planner.stage == 0 and not mid.repositioning and mid.instruction == plan[0][0])
            if mon["first_true1"] is None and ran_first and scene.check(goal_of[plan[0][0]]):
                mon["first_true1"] = mid.step
            if ev is not None:
                mon["event"] = f"{ev.kind} @ {ev.step} ({ev.instruction[:24]}..., instr step {ev.instr_step})"
                if ev.kind == "reposition":                         # 移位后第一条指令的完成谓词是否仍成立
                    mon["event"] += f" {ev.info['dist'] * 100:.1f}->{ev.info['dist_after'] * 100:.1f} cm"
                    mon["first_after_repo"] = bool(scene.check(goal_of[plan[0][0]]))
            new = [t for t in planner.trace if t["step"] == mid.step and t["what"] in ("stage_done", "precondition_false")]
            for t in new:
                if t["what"] == "stage_done" and t["stage"] == 0:
                    mon["drawer_at_switch"] = drawer
                if t["what"] == "precondition_false":               # 上层在慢环里发现前置条件不成立
                    mon["checks"].append({"step": mid.step, "drawer_cm": round(drawer, 2), "grasped": grasped(),
                                          "inserted": t["inserted"] is not None})
            if cmds:
                c = cmds[-1]
                mon["upper"] = (f"{c.kind} {c.mode} '{c.instruction[:24]}...' @ {mid.step}" if c.kind == "instruct"
                                else f"{c.kind} ({c.reason}) @ {mid.step}") + (f" [{c.reason}]" if c.reason == "precondition" else "")
            if monitor is not None and 1 <= planner.stage < len(plan):   # 阶段 2（含插入的指令）：逐步监控前置条件
                is_open = scene.check(monitor)
                if mon["open"] and not is_open:                     # 由真变假：抽屉被推回
                    mon["pushbacks"].append({"step": mid.step, "drawer_cm": round(drawer, 2), "grasped": grasped(),
                                             "instruction": mid.instruction})
                mon["open"] = is_open
                if mon["min_drawer"] is None or drawer < mon["min_drawer"][0]:
                    mon["min_drawer"] = (round(drawer, 2), mid.step)
            tag_ = (f" [reposition: {mid.repositioner.phase_name}]" if mid.repositioning else
                    " [inserted]" if planner.inserted else (f" (retry {mid.retries})" if mid.retries else ""))
            step_line = f"step {mid.step}   instr step {mid.instr_step}/{args.max_steps}"
            lines = [f"task: {task}",
                     f"stage {min(planner.stage, len(plan) - 1) + 1}/{len(plan)}: {mid.instruction}{tag_}",
                     step_line + (f"   top drawer {drawer:.1f} cm" if args.chain == "task3" else ""),
                     f"last event: {mon['event']}",
                     f"upper: {mon['upper']}"]
            hold = ev is not None or bool(cmds)
            for _ in range(HOLD if hold else 1):                    # 事件或上层命令：停留 0.5 秒并加红框
                rec.capture(lines, highlight=hold)

        r = run_episode(planner, mid, task, state, seed, env_step, tick_every=args.tick_every,
                        max_total_steps=max_total, on_step=on_step)
        success = all(scene.check(g) for g in final_goals)
        for _ in range(rec.fps):                                    # 结尾停留 1 秒
            rec.capture([f"task: {task}", f"{'SUCCESS' if success else 'FAIL'}: finish = {r['finish']}, {r['steps']} steps",
                         f"last event: {mon['event']}", f"upper: {mon['upper']}"], highlight=True)
        e = {"episode": ep, "seed": seed, "start": f"init_states[{ep % len(scene.init_states)}]",
             "success": bool(success), "finish": r["finish"], "steps": r["steps"], "events": r["events"],
             "commands": r["commands"], "trace": planner.trace, "start_checks": mid.start_checks,
             "first_goal_after_reposition": mon["first_after_repo"], "stage1_first_true": mon["first_true1"],
             "end": {"predicates": {t: bool(scene.check(goal_of[t])) for t, _ in plan},
                     "eef_pos": np.round(mid.state["eef_pos"], 4).tolist()}}
        if args.chain == "task3":
            e.update(drawer_at_switch_cm=None if mon["drawer_at_switch"] is None else round(mon["drawer_at_switch"], 2),
                     pushbacks=mon["pushbacks"], precondition_checks_false=mon["checks"],
                     min_drawer_stage2=mon["min_drawer"])
            e["end"].update(top_drawer_cm=round(-100 * float(mid.state["fixture_qpos"][0]), 2),
                            bowl_rel_top_region_cm=np.round(100 * (mid.state["obj_pos"][0] - mid.state["site_pos"][1]), 1).tolist(),
                            bowl_grasped=grasped())
        e["stages"] = stage_stats(e, len(plan))
        e["traj"] = mon["traj"]                                     # [步, 阶段, 执行者 r/p, 末端位置 3, 末端四元数 xyzw 4]
        e["contacts"] = mon["contacts"]                             # [步, 阶段, 执行者, [设施 geom 标签...]]（只记有接触的步）
        e["world"] = mon["world"]                                   # [步, 设施关节 4, 夹爪 2, 物体位置 4×3, 物体四元数 xyzw 4×4]（OBJECTS 顺序）
        e["policy2_start"] = mon["policy2_start"]                   # 阶段 2 的策略从这一步之后开始动（移位结束的那一步）
        e["route_geom"] = mon["route_geom"]                         # 阶段 2 策略开始时目标抽屉所在设施的几何（route_metrics.py）
        e["first_contact"] = first_contacts(mon["contacts"], label_fixture.get)
        e["first_contact_stage2_policy"] = (first_contacts(mon["contacts"], label_fixture.get, since=mon["policy2_start"],
                                                           actor="p") if mon["policy2_start"] is not None else {})
        if ep % args.video_every == 0 or not success:
            e["video"] = str(rec.save(os.path.join(out, "videos", f"chain_ep{ep:02d}_{'succ' if success else 'fail'}.mp4")))
        del rec
        episodes.append(e)
        ev_str = ", ".join(f"{x['kind']}@{x['step']}" for x in r["events"])
        ins = [c["step"] for c in r["commands"] if c["reason"] == "precondition"]
        sc = mid.start_checks[0] if mid.start_checks else None
        sc_str = (f"  切换时离起始区域 {sc['dist'] * 100:.1f} 厘米" + (f"→{sc['dist_after'] * 100:.1f}" if sc["repositioned"] else "")
                  if sc else "")
        print(f"ep {ep:2d}  {'成功' if success else '失败'}  {r['finish']:<13s} {r['steps']:3d} 步  [{ev_str}]"
              f"{'  插入@' + ','.join(map(str, ins)) if ins else ''}{sc_str}  {time.time() - t0:4.0f}s", flush=True)
    scene.close()

    # ---------------- 汇总 ----------------
    n = len(episodes)
    k = sum(e["success"] for e in episodes)
    p = k / n
    print(f"\n整条链成功率 {k}/{n} = {p:.1%} ± {np.sqrt(p * (1 - p) / n):.1%}（{'任务 3 完整 BDDL 目标' if args.chain == 'task3' else '两条指令的完成谓词在结束时同时成立'}）")
    stage_res = []
    for i, (t, pre) in enumerate(plan):
        reached = [e for e in episodes if e["stages"][i]["reached"]]
        done = [e for e in reached if e["stages"][i]["done"]]
        steps = [e["stages"][i]["steps"] for e in done]
        st = {"stage": i + 1, "instruction": t, "precondition": pre, "reached": len(reached), "done": len(done),
              "success_rate": len(done) / len(reached) if reached else None,
              "mean_steps": float(np.mean(steps)) if steps else None}
        stage_res.append(st)
        print(f"  阶段 {i + 1}  {len(done):2d}/{len(reached):<2d} = {st['success_rate'] or 0:6.1%}"
              f"  成功平均 {st['mean_steps'] or 0:5.1f} 步（从阶段开始到完成，含移位与插入的指令）  {t}")
    lost1 = [e["episode"] for e in episodes if e["stages"][1]["done"] and not e["end"]["predicates"][plan[0][0]]]
    if args.chain != "task3":
        print(f"  两个阶段都完成、但结束时第一条指令的谓词已不成立（被第二阶段破坏）：{len(lost1)} 回合 {lost1}")

    fails = [e for e in episodes if not e["success"]]
    print(f"失败 {len(fails)} 回合：")
    for e in fails:
        last = e["events"][-1] if e["events"] else None
        where = f"阶段 {min(len([s for s in e['stages'] if s['done']]) + 1, len(plan))}"
        what = f"{last['kind']} 第 {last['step']} 步（{last['instruction'][:30]}…，该指令第 {last['instr_step']} 步）" if last else "-"
        extra = (f"上层抽屉 {e['end']['top_drawer_cm']:.1f} 厘米，碗 − 抽屉区域 {e['end']['bowl_rel_top_region_cm']} 厘米，"
                 f"碗在夹爪里 {e['end']['bowl_grasped']}" if args.chain == "task3" else f"谓词 {list(e['end']['predicates'].values())}")
        sc = e["start_checks"][0] if e["start_checks"] else None
        dist = (f"；阶段 2 开始时离起始区域 {sc['dist'] * 100:.1f} 厘米（阈值 {sc['threshold'] * 100:.1f}）"
                + (f"，移位后 {sc['dist_after'] * 100:.1f}" if sc["repositioned"] else "") if sc else "")
        print(f"  ep {e['episode']:2d}  {where}  {e['finish']:<15s} {what}  结束时：{extra}{dist}")

    n_stalls = sum(x["kind"] == "stalled" for e in episodes for x in e["events"])
    stall_eps = [e["episode"] for e in episodes if any(x["kind"] == "stalled" for x in e["events"])]
    print(f"stalled 事件 {n_stalls} 次（{len(stall_eps)} 个回合：{stall_eps}），上层处理：{args.on_stall}")
    reissued = [(e["episode"], t["stage"] + 1) for e in episodes for t in e["trace"]
                if t["what"] == "timeout" and t.get("action") == "reissue"]
    if args.on_timeout == "reissue":
        print(f"超时后重下 {len(reissued)} 次（回合, 阶段）：{reissued}")

    # 第二阶段开始时离起始区域的距离（每次切换都记录，不论是否移位）
    checks = [e["start_checks"][0] for e in episodes if e["start_checks"]]
    repo_summary = None
    if checks:
        d = np.array([c["dist"] for c in checks]) * 100
        thr = checks[0]["threshold"] * 100
        print(f"\n阶段 2 开始时离起始区域：{len(checks)} 回合，平均 {d.mean():.1f} 厘米（{d.min():.1f} ~ {d.max():.1f}），"
              f"阈值 {thr:.1f} 厘米，超出 {int(np.sum(d > thr))} 回合")
        for label, grp in (("阶段 2 成功", [e for e in episodes if e["stages"][1]["done"]]),
                           ("阶段 2 失败", [e for e in episodes if e["stages"][1]["reached"] and not e["stages"][1]["done"]])):
            dd = [e["start_checks"][0]["dist"] * 100 for e in grp if e["start_checks"]]
            if dd:
                print(f"  {label} {len(dd)} 回合：平均 {np.mean(dd):.1f} 厘米（{min(dd):.1f} ~ {max(dd):.1f}）")
        rp = [c for c in checks if c["repositioned"]]
        if rp:
            ok = [c for c in rp if c["dist_after"] <= c["threshold"]]
            steps = np.array([c["steps"] for c in rp])
            phases = {ph: float(np.mean([c["phase_steps"][ph] for c in rp])) for ph in rp[0]["phase_steps"]}
            undone = [e["episode"] for e in episodes if e["first_goal_after_reposition"] is False]
            repo_summary = {"triggered": len(rp), "reached_region": len(ok), "steps_mean": float(steps.mean()),
                            "steps_min": int(steps.min()), "steps_max": int(steps.max()), "phase_steps_mean": phases,
                            "first_goal_undone": undone}
            print(f"移位 {len(rp)} 次：到达起始区域 {len(ok)} 次；步数平均 {steps.mean():.0f}（{steps.min()} ~ {steps.max()}），"
                  f"各相平均 {', '.join(f'{k_} {v:.0f}' for k_, v in phases.items())}；"
                  f"距离 {np.mean([c['dist'] for c in rp]) * 100:.1f} → {np.mean([c['dist_after'] for c in rp]) * 100:.1f} 厘米，"
                  f"朝向 {np.mean([c['ang_deg'] for c in rp]):.0f}° → {np.mean([c['ang_after_deg'] for c in rp]):.1f}°；"
                  f"移位后第一条指令的谓词不再成立 {len(undone)} 回合 {undone}")
            stuck = [(e["episode"], round(e["start_checks"][0]["dist_after"] * 100, 1)) for e in episodes
                     if e["start_checks"] and e["start_checks"][0]["repositioned"]
                     and e["start_checks"][0]["dist_after"] > e["start_checks"][0]["threshold"]]
            if stuck:
                print(f"  没到达起始区域的回合（回合, 移位后距离厘米）：{stuck}")

    # 机械臂与设施的接触（评估方记录）：进入阶段 2 的回合，按"移位后第一条指令的谓词是否仍成立 × 阶段 2 成败"分组
    s2 = [e for e in episodes if e["stages"][1]["reached"] and e["policy2_start"] is not None]
    if s2:
        fixtures = sorted({fx for e in s2 for fx in e["first_contact_stage2_policy"]} |
                          {fx for e in s2 for fx in e["first_contact"]})
        print(f"\n机械臂与设施的接触（阶段 2 策略阶段 = 移位结束之后；r = 移位器，p = 策略）：进入阶段 2 的 {len(s2)} 回合")
        for fx in fixtures:
            print(f"  {fx}：")
            for key in (True, False, None):
                for ok in (True, False):
                    grp = [e for e in s2 if e["first_goal_after_reposition"] is key and e["stages"][1]["done"] is ok]
                    if not grp:
                        continue
                    hit = [e["first_contact_stage2_policy"][fx] | {"rel": e["first_contact_stage2_policy"][fx]["step"] - e["policy2_start"]}
                           for e in grp if fx in e["first_contact_stage2_policy"]]
                    repo = sum(any(c[2] == "r" and any(label_fixture.get(l) == fx for l in c[3]) for c in e["contacts"]) for e in grp)
                    parts = collections.Counter(p_ for h in hit for p_ in h["parts"])
                    head = {True: "移位后第一条指令仍成立", False: "移位后第一条指令已不成立", None: "没有移位"}[key]
                    line = (f"    {head}、阶段 2 {'成功' if ok else '失败'}：{len(grp)} 回合，策略阶段碰到 {len(hit)}"
                            f"，移位时碰到 {repo}")
                    if hit:
                        rel = np.array([h["rel"] for h in hit])
                        dur = np.array([h["steps"] for h in hit])
                        line += (f"；第一次接触在策略开始后第 {np.median(rel):.0f} 步（中位数，{rel.min()}~{rel.max()}），"
                                 f"连续 {np.median(dur):.0f} 步（{dur.min()}~{dur.max()}）；第一次接触的部件 {dict(parts)}")
                    print(line)

    if monitor is not None:                                         # 任务 3：阶段 2 里抽屉被推回
        pb = [e for e in episodes if e["pushbacks"]]
        print(f"\n阶段 2 里抽屉被推回（open 由真变假）：{len(pb)} 回合")
        for e in pb:
            f0 = e["pushbacks"][0]
            s2 = next(t["step"] for t in e["trace"] if t["what"] == "stage_start" and t["stage"] == 1)
            ins_desc = ""
            for c in [c for c in e["commands"] if c["reason"] == "precondition"]:
                ev = next((x for x in e["events"] if x["step"] > c["step"] and x["kind"] not in ("stalled", "reposition")), None)
                ins_desc += f"  插入@{c['step']}→{ev['kind'] + '@' + str(ev['step']) if ev else '?'}"
            print(f"  ep {e['episode']:2d}  首次第 {f0['step']} 步（阶段 2 第 {f0['step'] - s2} 步），拉开 {f0['drawer_cm']:.1f} 厘米，"
                  f"碗在夹爪里 {'是' if f0['grasped'] else '否'}；共 {len(e['pushbacks'])} 次，阶段 2 最小 {e['min_drawer_stage2'][0]:.1f} 厘米"
                  f"（第 {e['min_drawer_stage2'][1]} 步）{ins_desc}  → {'成功' if e['success'] else '失败（' + e['finish'] + '）'}")
        if args.preconditions:
            pc = [c for e in episodes for c in e["precondition_checks_false"]]
            print(f"上层发现前置条件不成立 {len(pc)} 次，插入 {sum(c['inserted'] for c in pc)} 次；"
                  f"其中碗在夹爪里 {sum(c['grasped'] for c in pc if c['inserted'])} 次")
    focus = [int(x) for x in args.focus.split(",")] if args.focus else []
    for e in episodes:
        if e["episode"] in focus:
            print(f"关注 ep {e['episode']}：{'成功' if e['success'] else '失败'}（{e['finish']}，{e['steps']} 步），"
                  f"事件 {[(x['kind'], x['step']) for x in e['events']]}，上层命令 "
                  f"{[(c['step'], c['kind'], c['mode'], c['reason']) for c in e['commands']]}")

    # ---------------- 对照 ----------------
    compare = {}
    single = os.path.join(os.path.dirname(args.ckpt), f"eval_{name}_n50_s{args.seed}", "results.json")
    if os.path.exists(single):
        R = json.load(open(single))
        per = {x["text"]: x for x in R["per_instruction"]}
        rates = [per[t]["success_rate"] for t, _ in plan]
        # 阶段 1 上层没有干预（retry）的回合，应与单独评估同一种子的回合逐步相同。单独评估在谓词第一次成立时判成功，
        # 所以比的是"谓词第一次成立的那一步"，不是 done 的那一步（消抖会让 done 晚 done_hold-1 步或更多）
        single1 = {x["seed"]: x for x in per[plan[0][0]]["episodes"]}
        same = diff = 0
        for e in episodes:
            end1 = e["stages"][0]["steps"] if e["stages"][0]["done"] else e["steps"]
            if any(c["mode"] == "retry" and c["step"] <= end1 for c in e["commands"]) or e["seed"] not in single1:
                continue
            s1, ft = single1[e["seed"]], e["stage1_first_true"]
            key = (ft is not None, ft if ft is not None else end1)
            same += key == (s1["success"], s1["steps"])
            diff += key != (s1["success"], s1["steps"])
        compare["single"] = {"path": single, "rates": rates, "product": float(np.prod(rates)),
                             "stage1_matches": same, "stage1_differs": diff}
        print(f"\n单独评估：{' × '.join(f'#{texts.index(t)} {q:.0%}' for (t, _), q in zip(plan, rates))} = {np.prod(rates):.1%}；整条链 {p:.1%}")
        print(f"核对：阶段 1 上层未干预的回合与单独评估 #{k_first} 同种子回合一致 {same}，不一致 {diff}（比的是谓词第一次成立的那一步）")
    # 消抖的效果：阶段 1 谓词第一次成立后，是否连续成立 done_hold 步（不连续 = 闪烁，被消抖挡下）
    ft_eps = [e for e in episodes if e["stage1_first_true"] is not None]
    flicker = [e["episode"] for e in ft_eps if not e["stages"][0]["done"]
               or e["stages"][0]["steps"] != e["stage1_first_true"] + args.done_hold - 1]
    never = [e["episode"] for e in ft_eps if not e["stages"][0]["done"]]
    print(f"阶段 1 谓词成立过 {len(ft_eps)} 回合；成立后没有一口气连续 {args.done_hold} 步（闪烁）{len(flicker)} 回合 {flicker}；"
          f"其中最终没报 done {len(never)} 回合 {never}")
    if args.compare_to:
        ref = {e["episode"]: e for e in json.load(open(args.compare_to))["episodes"]}
        both = [e for e in episodes if e["episode"] in ref]
        eligible = [e for e in both if not intervened(e) and not intervened(ref[e["episode"]])]
        same_all = [e["episode"] for e in both if episode_key(e) == episode_key(ref[e["episode"]])]
        same_el = [e["episode"] for e in eligible if episode_key(e) == episode_key(ref[e["episode"]])]
        changed = [(e["episode"], ref[e["episode"]]["success"], e["success"]) for e in both if e["success"] != ref[e["episode"]]["success"]]
        compare["run"] = {"path": args.compare_to, "same_all": len(same_all), "n": len(both),
                          "eligible": len(eligible), "same_eligible": len(same_el),
                          "differs_eligible": [e["episode"] for e in eligible if e["episode"] not in same_el],
                          "success_changed": changed}
        print(f"与 {args.compare_to} 逐回合对照：全部 {len(same_all)}/{len(both)} 回合完全相同；"
              f"两边都未干预（含移位）的 {len(eligible)} 回合中相同 {len(same_el)}，不同 {compare['run']['differs_eligible']}")
        print(f"  结局改变的回合（回合, 之前, 现在）：{changed}")
    print(f"总耗时 {time.time() - t_all:.0f}s")

    report = {"ckpt": os.path.abspath(args.ckpt), "epoch": ck["epoch"] + 1, "args": vars(args), "chain": args.chain,
              "task": task, "scene_task": scene.task.name, "plan": plan, "restore": RESTORE, "final_goals": final_goals,
              "start_region": {"path": args.regions, "k": REGION_K, "min": REGION_MIN,
                               "thresholds": {t: max(REGION_K * regions[t]["rms_radius"], REGION_MIN) for t, _ in plan}},
              "repositioner": repositioner.params() if repositioner else None, "reposition_summary": repo_summary,
              "success_rate": p, "successes": k, "n": n, "stderr": float(np.sqrt(p * (1 - p) / n)), "stages": stage_res,
              "first_goal_lost_after_stage2": lost1, "stalls": {"events": n_stalls, "episodes": stall_eps},
              "reset_unmoved": unmoved, "reset_unmoved_objects": unmoved_objs, "compare": compare, "episodes": episodes}
    with open(os.path.join(out, "results.json"), "w") as f:
        json.dump(report, f, ensure_ascii=False, indent=1)
    print(f"结果已保存到 {os.path.join(out, 'results.json')}")


if __name__ == "__main__":
    main()