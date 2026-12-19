"""LIBERO-Goal 的观测定义：中间层运行时与训练数据共用的同一条路径（不依赖 h5py 和训练数据集）。

    原始状态（envs/libero/scene.py 的 read_state，或提取文件里的一条示教）
      → build_obs：[T, 72] 扁平观测（布局见 CLAUDE.md"72 维观测布局"）
      → token_obs：策略输入的模态字典（objects / sites / fixture / proprio / instruction）
运行时用 ObsHistory 保存最近 To 帧原始状态；训练数据（cerebel.data.libero_goal）在读取示教和取样本时调用同样的函数。
tests/test_libero_eval_obs.py 逐帧验证两条路径逐位相同。
"""
import collections

import numpy as np
import torch

from cerebel.config import Config
from cerebel.interface import ModalitySpec

# set 元素的名字（--object_names 时把名字的 CLIP 向量拼进元素）。顺序必须与 build_obs 的布局
# （即 extract_states.py / envs/libero/specs.py 的 OBJECTS、SITES）一致。
OBJECT_NAMES = ("black bowl",       # akita_black_bowl_1
                "cream cheese",     # cream_cheese_1
                "wine bottle",      # wine_bottle_1
                "plate")            # plate_1
SITE_NAMES = ("cabinet top",        # wooden_cabinet_1_top_side
              "top drawer",         # wooden_cabinet_1_top_region
              "middle drawer",      # wooden_cabinet_1_middle_region
              "bottom drawer",      # wooden_cabinet_1_bottom_region
              "stove burner",       # flat_stove_1_cook_region
              "stove",              # flat_stove_1_default_site
              "wine rack")          # wine_rack_1_top_region
MIN_RANGE = 0.01        # 归一化最小范围：小于 1 厘米（或 6D 分量 0.01）的变化不被放大到整个 [-1, 1]


# ======================================================================
# 表示转换
# ======================================================================
def quat_to_rot6d(q):
    """xyzw 四元数 → 6D 朝向（旋转矩阵的前两列）。

    q: [..., 4] → 返回 [..., 6]
    R[:,1] = (1-2(y²+z²), 2(xy+zw), 2(xz-yw))
    R[:,2] = (2(xy-zw), 1-2(x²+z²), 2(yz+xw))
    """
    q = q / np.linalg.norm(q, axis=-1, keepdims=True)      # 防止数值误差导致不是单位四元数
    x, y, z, w = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    col1 = np.stack([1 - 2 * (y * y + z * z), 2 * (x * y + z * w), 2 * (x * z - y * w)], axis=-1)
    col2 = np.stack([2 * (x * y - z * w), 1 - 2 * (x * x + z * z), 2 * (y * z + x * w)], axis=-1)
    return np.concatenate([col1, col2], axis=-1)


RAW_KEYS = ("obj_pos", "obj_quat", "site_pos", "fixture_qpos", "eef_pos", "eef_quat", "gripper_qpos")


def mean_quat(q):
    """[N, 4] 单位四元数（xyzw 或 wxyz 都可以，结果顺序相同） → 平均四元数（Σ q qᵀ 最大特征值的特征向量），并让它与多数样本同号。"""
    w, v = np.linalg.eigh(q.T @ q)
    m = v[:, np.argmax(w)]
    return m if np.sum(q @ m) >= 0 else -m


def build_obs(d):
    """把原始状态拼成 [T, 72] 的观测。顺序：物体、标记点、设施关节、末端、夹爪。

    d 可以是一条示教的 hdf5 组（extract_states.py 的输出），也可以是 {键: [T, ...] 数组} 的字典
    （评估时由 LiberoGoalScene.read_state() 逐帧读取再堆叠，见 stack_states）。两条路径用同一个函数。
    """
    T = d["obj_pos"].shape[0]
    obj = np.concatenate([d["obj_pos"][()], quat_to_rot6d(d["obj_quat"][()])], axis=-1)  # [T, 4, 9]
    return np.concatenate([
        obj.reshape(T, -1),                                  # 36：4 个物体 × (位置 3 + 6D 6)
        d["site_pos"][()].reshape(T, -1),                    # 21：7 个标记点 × 位置 3
        d["fixture_qpos"][()],                               # 4：3 个抽屉 + 旋钮
        d["eef_pos"][()],                                    # 3：末端位置
        quat_to_rot6d(d["eef_quat"][()]),                    # 6：末端朝向
        d["gripper_qpos"][()],                               # 2：夹爪
    ], axis=-1).astype(np.float32)


# ======================================================================
# token 接口：按模态组织（与 PushTDataset 的样本格式一致）
# ======================================================================
def token_specs(cfg: Config, object_names=False, instr_dim=512, name_dim=512, min_range=MIN_RANGE):
    """LIBERO-Goal 的模态定义。物体和标记点是 set：同一个 MLP 处理每个元素，没有位置编码，置换不变。

    object_names=True：每个 objects / sites 元素在位姿后面拼上名字的 CLIP 向量（name_dim 维），
    名字与位姿在同一个元素里，打乱元素顺序时一起移动；只有前 norm_dims 维（位姿）归一化。
    不开时元素没有身份，策略只能靠位姿区分物体。
    """
    n = name_dim if object_names else 0
    return [
        ModalitySpec("objects", "set", (cfg.n_objects, 9 + n), min_range=min_range, norm_dims=9),  # 位置 3 + 6D 6 [+ 名字]
        ModalitySpec("sites", "set", (cfg.n_sites, 3 + n), min_range=min_range, norm_dims=3),      # 位置 3 [+ 名字]
        ModalitySpec("fixture", "lowdim", (cfg.n_fixture_joints,), min_range=min_range),  # 上/中/下抽屉 + 旋钮
        ModalitySpec("proprio", "lowdim", (11,), min_range=min_range),  # 末端位置 3 + 末端 6D 6 + 夹爪 2
        ModalitySpec("instruction", "lowdim", (instr_dim,), normalize=False),  # 冻结的 CLIP 向量，不归一化
    ]


def split_obs(obs, cfg: Config):
    """[N, 72] 扁平观测 → 按模态名组织的字典（布局见 build_obs），不复制 72 维的定义。"""
    N = len(obs)
    a = cfg.n_objects * 9
    b = a + cfg.n_sites * 3
    c = b + cfg.n_fixture_joints
    out = {"objects": obs[:, :a].reshape(N, cfg.n_objects, 9),
           "sites": obs[:, a:b].reshape(N, cfg.n_sites, 3),
           "fixture": obs[:, b:c],
           "proprio": obs[:, c:]}
    assert out["proprio"].shape[1] == 11, out["proprio"].shape
    return out


def token_obs(obs72, instr_vec, name_emb, cfg: Config):
    """[To, 72] 扁平观测 → 策略输入的模态字典（每项 [To, ...]，torch.float32，未归一化）。

    训练（LiberoGoalTokenDataset.__getitem__）和评估（scripts/eval_libero.py）调用的是这同一个函数：
      objects [To, 4, 9 (+D)]、sites [To, 7, 3 (+D)]、fixture [To, 4]、proprio [To, 11]、instruction [To, D_instr]
    name_emb = {"objects": [4, D], "sites": [7, D]} 时，每个元素的位姿后面拼上它名字的向量；None 表示不拼。
    返回的张量不与输入共享内存，调用方可以就地修改（如加噪声）。
    """
    To = len(obs72)
    obs = {k: torch.from_numpy(np.array(v, dtype=np.float32)) for k, v in split_obs(obs72, cfg).items()}  # 复制
    if name_emb is not None:                                    # 名字拼在同一个元素里，打乱元素顺序时跟着位姿走
        for k in ("objects", "sites"):
            obs[k] = torch.cat([obs[k], name_emb[k].float().expand(To, -1, -1)], -1)
    obs["instruction"] = torch.as_tensor(instr_vec).float().expand(To, -1).clone()
    return obs


def stack_states(frames):
    """read_state() 返回的若干帧原始状态（字典的列表）→ {键: [T, ...]}，可直接交给 build_obs。"""
    return {k: np.stack([f[k] for f in frames]) for k in RAW_KEYS}


class ObsHistory:
    """评估时的观测历史：最近 To 帧 read_state() 的原始状态。

    开始时用第一帧填满，与数据集在片段开头"重复首帧"的填充方式一致。
    obs() 走的是训练数据同一条路径：stack_states → build_obs（72 维）→ token_obs（模态字典），
    tests/test_libero_eval_obs.py 验证两者逐位相同。
    """

    def __init__(self, first, n_obs_steps):
        self.frames = collections.deque([first] * n_obs_steps, maxlen=n_obs_steps)

    def push(self, state):
        self.frames.append(state)

    def obs(self, instr_vec, name_emb, cfg):
        """→ {模态名: [To, ...]}，与 LiberoGoalTokenDataset 的样本格式相同（未加 batch 维）。"""
        return token_obs(build_obs(stack_states(self.frames)), instr_vec, name_emb, cfg)
