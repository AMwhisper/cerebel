"""诊断用的观测变换：只改策略看到的观测，不改真实状态（--zero_knob、--reset_unmoved、--reset_unmoved_objects）。
规则完全来自训练数据（与 train_libero.py 相同的划分）。由 scripts/run_chain.py 移来；scripts/augment_objects.py 也用同一条规则。
"""
import numpy as np

from cerebel.data.libero_goal import load_segments, split_by_demo
from cerebel.envs.libero.specs import JOINTS, OBJECTS
from cerebel.obs.libero_goal import split_obs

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
