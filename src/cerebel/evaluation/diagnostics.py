"""诊断用的观测变换：只改策略看到的观测，不改真实状态。

  run_chain.py：--zero_knob、--reset_unmoved、--reset_unmoved_objects。规则完全来自训练数据（与 train_libero.py 相同的划分）；
                scripts/augment_objects.py 也用同一条规则。
  eval_libero.py：--obs_noise（ObsPerturbation：感知扰动，物体 / 标记点位姿的偏移、抖动、朝向跳变）；
                  --displace（choose_displacement：被操作物体的观测位置或真实位置挪一个固定的水平偏移；
                  obs_demo：DemoPointOffset，观测位置换成示教范围内的另一个初始位置）。
完成判断与评估一律用真实状态；这些变换只用于诊断，不进入系统。
"""
import numpy as np
from scipy.spatial.transform import Rotation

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


# ======================================================================
# 感知扰动（eval_libero.py --obs_noise）
# ======================================================================
NOISE_KINDS = ("offset", "jitter", "bias", "yawflip")
NOISE_SALT = 20261219                                               # 扰动随机数的种子 = (NOISE_SALT, 回合种子)，与其他随机数无关


class ObsPerturbation:
    """一个回合的感知扰动：__call__(state) → 策略看到的 state（新字典，不改真实状态）。

    每一帧只调用一次（进入观测历史时），所以同一帧在历史里前后两次被看到时扰动相同，像感知模块报告了一次有误差的位姿。
    rng 是本回合专用的 numpy Generator（种子 (NOISE_SALT, 回合种子)），不碰全局随机数，也不碰扩散采样的 torch 随机数。
      offset   objects 里的每个物体：一个固定的水平偏移，方向在水平面上均匀、大小 scale（米），整个回合不变
      jitter   全部物体位置（obj_pos）与全部标记点位置（site_pos）：每帧、每个坐标独立的高斯噪声，σ = scale（米）
      bias     objects 里的每个物体：一个固定的三维偏移，方向在球面上均匀、大小 scale（米），整个回合不变
      yawflip  objects 里的每个物体：每帧以 prob 的概率，报告的朝向绕世界竖直轴转一个随机角度（0~360° 均匀）；
               只影响那一帧，不累积（模拟对称物体朝向估计的跳变）
    末端、夹爪、设施关节一律不动；jitter 以外的种类不动标记点。
    """

    def __init__(self, kind, scale, objects, rng, prob=0.1, offset=None):
        """offset（只用于 offset 种类）：直接给定每个物体的偏移 [物体数, 3]（米），不再随机抽方向。"""
        assert kind in NOISE_KINDS, kind
        self.kind, self.scale, self.prob, self.rng = kind, float(scale), float(prob), rng
        self.objects = list(objects)
        self.idx = [OBJECTS.index(o) for o in self.objects]
        self.offset = None
        if kind == "offset" and offset is not None:
            self.offset = np.asarray(offset, dtype=np.float64).reshape(len(self.idx), 3)
        elif kind == "offset":
            th = rng.uniform(0, 2 * np.pi, len(self.idx))
            self.offset = self.scale * np.stack([np.cos(th), np.sin(th), np.zeros_like(th)], axis=1)
        elif kind == "bias":
            v = rng.normal(size=(len(self.idx), 3))
            self.offset = self.scale * v / np.linalg.norm(v, axis=1, keepdims=True)
        self.frames, self.flips = 0, 0

    def __call__(self, state):
        self.frames += 1
        s = dict(state)
        if self.kind in ("offset", "bias"):
            pos = s["obj_pos"].copy()
            pos[self.idx] += self.offset
            s["obj_pos"] = pos
        elif self.kind == "jitter":
            s["obj_pos"] = s["obj_pos"] + self.rng.normal(0.0, self.scale, s["obj_pos"].shape)
            s["site_pos"] = s["site_pos"] + self.rng.normal(0.0, self.scale, s["site_pos"].shape)
        else:                                                       # yawflip
            quat = s["obj_quat"].copy()
            for i in self.idx:
                if self.rng.random() < self.prob:
                    yaw = Rotation.from_euler("z", self.rng.uniform(0, 2 * np.pi))
                    quat[i] = (yaw * Rotation.from_quat(quat[i])).as_quat()   # xyzw，世界系左乘
                    self.flips += 1
            s["obj_quat"] = quat
        return s

    def summary(self):
        """记进每个回合结果的说明：种类、大小、物体、固定偏移（米）、扰动过的帧数与朝向跳变次数。"""
        return {"kind": self.kind, "scale": self.scale, "objects": self.objects,
                "offset": None if self.offset is None else np.round(self.offset, 5).tolist(),
                "frames": self.frames, "flips": self.flips if self.kind == "yawflip" else None,
                "prob": self.prob if self.kind == "yawflip" else None}


# ======================================================================
# 挪动被操作物体（eval_libero.py --displace：观测位置 obs 或真实位置 real）
# ======================================================================
DISPLACE_TRIES = 5                                                  # 每回合最多试几个方向
DISPLACE_SETTLE = 10                                                # 真实挪动后"不动"落稳的步数
DISPLACE_Z_TOL = 0.01                                               # 落稳前后物体高度变化超过它（米）算没放稳


def choose_displacement(scene, start, seed, fixtures, obj, scale, goal, rng, tries=DISPLACE_TRIES, settle=DISPLACE_SETTLE,
                        reset_settle=None, full=False):
    """为一个回合选一个有效的水平偏移，并把物体真实挪过去。

    每次尝试：scene.reset(start, seed, fixtures, settle=reset_settle)（与不挪时完全相同的起点；None = 场景的 settle_steps）
    → 方向在水平面上均匀、大小 scale 的偏移 → 把 obj 真实平移过去（速度清零）→ 检查 → settle 步"保持"落稳
    （scene.hold：按控制模式执行，两种模式步数相同）→ 再检查。有效 = 两次检查都满足：
      只与桌面接触（不碰别的物体、设施、机械臂，也没有悬空）；落稳前后高度变化 < DISPLACE_Z_TOL；指令谓词 goal 为假。
    无效就换一个方向重来（重新 reset），最多 tries 次。rng 只用来抽方向：同一回合的观测挪动（obs）与真实挪动（real）
    用同一个 rng 种子，选出的方向相同。
    返回 (说明, 状态)：有效时状态是挪动并落稳之后的真实状态（场景停在这里），无效时为 None。
    说明 {"ok", "offset"（选中的偏移，米）, "tries"（用了几次）, "attempts"（每次的偏移与无效原因）,
          "actual"（落稳后物体相对挪动前的实际位移，米）}。
    full（默认关）：有效时另记挪动前与落稳后物体的位置（世界系，全精度）start_pos_full、settled_pos_full。
    """
    i = OBJECTS.index(obj)
    attempts = []
    for _ in range(tries):
        th = rng.uniform(0, 2 * np.pi)
        off = scale * np.array([np.cos(th), np.sin(th), 0.0])
        state = scene.reset(start, seed=seed, fixtures=fixtures, settle=reset_settle)
        p0 = np.array(state["obj_pos"][i])
        ph = scene.physics
        ph.translate_object(obj, off)
        why = None
        c = ph.contacts_of(obj)
        if c != {"table"}:
            why = "moved:" + (",".join(sorted(c)) or "no_contact")
        else:
            state = scene.hold(settle)
            c = ph.contacts_of(obj)
            dz = float(state["obj_pos"][i][2] - p0[2])
            if c != {"table"}:
                why = "settled:" + (",".join(sorted(c)) or "no_contact")
            elif abs(dz) >= DISPLACE_Z_TOL:
                why = f"dz={dz:.4f}"
            elif scene.check(goal):
                why = "goal_true"
        attempts.append({"offset": np.round(off, 5).tolist(), "invalid": why})
        if why is None:
            out = {"ok": True, "offset": off.tolist(), "tries": len(attempts), "attempts": attempts,
                   "actual": np.round(np.array(state["obj_pos"][i]) - p0, 5).tolist()}
            if full:
                out.update(start_pos_full=p0.tolist(), settled_pos_full=np.array(state["obj_pos"][i], dtype=np.float64).tolist())
            return out, state
    return {"ok": False, "offset": None, "tries": len(attempts), "attempts": attempts, "actual": None}, None


def ref_offset(main_offset, scale):
    """0.5 毫米参照（eval_libero.py --displace obs_ref）：主测实际观测偏移的水平单位方向 × scale → (偏移 [x, y, 0], 单位方向 [x, y])。
    主测偏移的水平长度为 0 时返回 (None, None)（拿不到方向，记为缺失）。全精度 float64，不舍入。"""
    v = np.asarray(main_offset, dtype=np.float64)[:2]
    n = float(np.hypot(v[0], v[1]))
    if not n > 0:
        return None, None
    u = v / n
    return [float(scale * u[0]), float(scale * u[1]), 0.0], [float(u[0]), float(u[1])]


# ======================================================================
# 示教范围内只改观测（eval_libero.py --displace obs_demo）
# ======================================================================
DEMO_DIST = (0.02, 0.03)                                            # 选点：与本回合真实位置的水平距离区间（米）


def demo_start_positions(cfg, n_val_demos, split_seed, instruction, obj):
    """训练片段里这条指令第一帧 obj 的位置 [N, 3]（划分与训练相同，只用训练集）。"""
    segments, instructions, _ = load_segments(cfg)
    train, _ = split_by_demo(segments, n_val_demos, split_seed)
    k, i = instructions.index(instruction), OBJECTS.index(obj)
    return np.array([split_obs(s["obs"][:1], cfg)["objects"][0, i, :3] for s in train if s["instr"] == k])


class DemoPointOffset:
    """观测里把 obj 的水平位置挪到示教里的另一个初始位置（只改观测；真实位置、朝向、高度都不动）。

    第一次调用（回合开始、reset 之后的真实状态）时选点：candidates（示教初始位置）里与真实位置水平距离在 DEMO_DIST 区间的，
    用 rng 均匀选一个；没有落在区间里的就选最远的。之后每一帧都加同一个水平偏移（选中的点 − 第一帧真实位置），
    与 ObsPerturbation 的 offset 一样在帧进入观测历史时调用一次。
    """

    def __init__(self, obj, candidates, rng, dist=DEMO_DIST):
        self.obj, self.i = obj, OBJECTS.index(obj)
        self.cands, self.rng, self.dist = np.asarray(candidates, dtype=np.float64), rng, dist
        self.offset, self.info, self.frames = None, None, 0

    def __call__(self, state):
        self.frames += 1
        if self.offset is None:
            p0 = np.asarray(state["obj_pos"][self.i], dtype=np.float64)
            d = np.linalg.norm(self.cands[:, :2] - p0[:2], axis=1)
            ok = np.where((d >= self.dist[0]) & (d <= self.dist[1]))[0]
            j = int(self.rng.choice(ok)) if len(ok) else int(np.argmax(d))
            self.offset = np.array([*(self.cands[j, :2] - p0[:2]), 0.0])
            self.info = {"true_start": np.round(p0, 5).tolist(), "demo_point": np.round(self.cands[j], 5).tolist(),
                         "dist": round(float(d[j]), 5), "in_range": bool(len(ok)), "n_in_range": int(len(ok))}
        s = dict(state)
        pos = s["obj_pos"].copy()
        pos[self.i] += self.offset
        s["obj_pos"] = pos
        return s

    def summary(self):
        return dict(self.info or {}, kind="demo_point", objects=[self.obj], frames=self.frames,
                    offset=None if self.offset is None else np.round(self.offset, 5).tolist())
