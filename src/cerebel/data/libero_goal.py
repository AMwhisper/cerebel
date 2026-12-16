"""Cerebel 的数据：把回放提取的原始状态转换成中间层的输入，按原子指令组织成训练样本。

三件事：
  1. 表示转换：四元数 → 6D 朝向，拼成每帧 72 维的通用观测（所有物体用同一种格式）
  2. 任务切分：任务 3 "打开上层抽屉并把碗放进去" 是复合任务，在抽屉打开的那一刻切成两条原子指令
  3. 窗口切分：和 mini_dp 一样，切成（2 帧观测，16 步动作）的窗口，每个样本附带指令编号

两种数据集：
  - CerebelDataset：72 维扁平观测 + 指令编号（早期版本，配合 U-Net 用）
  - LiberoGoalTokenDataset：按模态组织的 token 接口格式，与 PushTDataset 一致，配合 TransformerDiffusionPolicy 用

运行 `python -m cerebel.data.libero_goal` 会打印统计信息并做几项检查。
"""
import collections
import os

import h5py
import numpy as np
import torch
from torch.utils.data import Dataset

from cerebel.config import ROOT, Config
from cerebel.interface import ModalitySpec

COMPOSITE_TASK = "open_the_top_drawer_and_put_the_bowl_inside"
SPLIT_INSTRUCTIONS = ("open the top drawer of the cabinet",
                      "put the bowl in the top drawer of the cabinet")
TOP_DRAWER = 0          # fixture_qpos 的第 0 维是上层抽屉（顺序见 extract_states.py 的 JOINTS）
EMBEDDINGS_PATH = ROOT / "data/cerebel/instruction_embeddings.pt"   # scripts/encode_instructions.py 的输出
AUG_PATH = ROOT / "data/cerebel/libero_goal_states_aug.hdf5"          # scripts/augment_fixtures.py 的输出（A′ 反事实变体）

# set 元素的名字（--object_names 时把名字的 CLIP 向量拼进元素）。顺序必须与 build_obs 的布局
# （即 extract_states.py / envs/libero_goal.py 的 OBJECTS、SITES）一致。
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
# 任务切分
# ======================================================================
def find_split(drawer_q, ratio):
    """上层抽屉第一次达到"最终拉开量 × ratio"的时刻。抽屉拉开时关节值为负，所以比较用 <=。"""
    target = drawer_q[-1] * ratio
    return int(np.argmax(drawer_q <= target))


# ======================================================================
# 归一化
# ======================================================================
class MinMaxNormalizer:
    """逐维缩放到 [-1, 1]。

    和 mini_dp 版本的区别：处理"几乎不变"的维度。比如柜子顶部的标记点在 LIBERO-Goal 里是常数，
    如果按真实范围（接近 0）去缩放，浮点数的微小抖动会被放大成 ±1 的剧烈变化。
    所以范围小于 1e-4 的维度，把范围人为扩到 ±1：归一化后约等于 0，变化量保持原样。
    将来换到设施位置会变化的场景，这些维度会自动按真实范围缩放。
    """

    def __init__(self, data: np.ndarray):
        lo, hi = data.min(axis=0), data.max(axis=0)
        const = (hi - lo) < 1e-4
        lo, hi = np.where(const, lo - 1, lo), np.where(const, hi + 1, hi)
        self.min = torch.tensor(lo, dtype=torch.float32)
        self.max = torch.tensor(hi, dtype=torch.float32)
        self.n_const = int(const.sum())

    def normalize(self, x):
        return 2 * (x - self.min.to(x.device)) / (self.max - self.min).to(x.device) - 1

    def unnormalize(self, x):
        return (x + 1) / 2 * (self.max - self.min).to(x.device) + self.min.to(x.device)

    def state_dict(self):
        return {"min": self.min, "max": self.max}

    @classmethod
    def from_state_dict(cls, d):
        obj = cls.__new__(cls)
        obj.min, obj.max, obj.n_const = d["min"], d["max"], 0
        return obj


# ======================================================================
# 加载与组织
# ======================================================================
def load_segments(cfg: Config):
    """读取全部示教，返回原子片段列表和指令表。

    每个片段：{"obs": [T,72], "action": [T,7], "instr": 指令编号, "task": 来源任务名, "demo": 示教名,
              "start": 片段第一帧在示教中的帧号（任务 3 的第二段 = split_frame，其余为 0）}
    """
    instructions, segments, split_info = [], [], []

    def instr_id(text):
        if text not in instructions:
            instructions.append(text)
        return instructions.index(text)

    with h5py.File(cfg.states_path, "r") as f:
        tasks = sorted(f.keys(), key=lambda k: f[k].attrs["task_id"])
        for task in tasks:
            g = f[task]
            for dname in sorted(g.keys(), key=lambda s: int(s.split("_")[1])):
                d = g[dname]
                obs, act = build_obs(d), d["actions"][()].astype(np.float32)

                if task != COMPOSITE_TASK:
                    segments.append(dict(obs=obs, action=act, instr=instr_id(g.attrs["language"]),
                                         task=task, demo=dname, start=0))
                    continue

                # 复合任务：在上层抽屉打开的时刻切成两段
                q = d["fixture_qpos"][()][:, TOP_DRAWER]
                if q[-1] > -cfg.min_drawer_open:
                    print(f"  跳过 {task}/{dname}：上层抽屉最终只拉开 {-q[-1] * 100:.1f} 厘米")
                    continue
                cut = int(d.attrs["split_frame"]) if "split_frame" in d.attrs else find_split(q, cfg.split_ratio)  # 优先用 open 谓词算出的切分点
                split_info.append((cut, len(q), q[cut], d["gripper_qpos"][()][cut, 0]))
                for text, sl in zip(SPLIT_INSTRUCTIONS, (slice(0, cut), slice(cut, None))):
                    segments.append(dict(obs=obs[sl], action=act[sl], instr=instr_id(text),
                                         task=task, demo=dname, start=sl.start or 0))
    return segments, instructions, split_info


def window_indices(lengths, cfg: Config):
    """把首尾相接存放的若干片段切成训练窗口（与 mini_dp 相同的逻辑），每个片段当作一个独立的"回合"。

    片段 k 占全局帧 [start, end)。窗口起点 t ∈ [start, end - drop)，drop = T - Ta - To + 1：
      观测帧 t-To+1 … t，动作帧 t-To+1 … t+T-To；越出片段的下标夹到首/末帧（重复首/末帧填充）。
    返回 obs_idx [W, To]、act_idx [W, T]（全局帧下标）和 seg_idx [W]（窗口属于第几个片段）。
    """
    drop = cfg.horizon - cfg.n_action_steps - cfg.n_obs_steps + 1
    obs_off = np.arange(-(cfg.n_obs_steps - 1), 1)
    act_off = np.arange(-(cfg.n_obs_steps - 1), cfg.horizon - cfg.n_obs_steps + 1)
    obs_idx, act_idx, seg_idx = [], [], []
    start = 0
    for k, n in enumerate(lengths):
        end = start + n
        for t in range(start, max(start, end - drop)):
            obs_idx.append(np.clip(t + obs_off, start, end - 1))
            act_idx.append(np.clip(t + act_off, start, end - 1))
            seg_idx.append(k)
        start = end
    return np.stack(obs_idx), np.stack(act_idx), np.array(seg_idx)


class CerebelDataset(Dataset):
    def __init__(self, cfg: Config, segments=None, instructions=None):
        self.cfg = cfg
        if segments is None:
            segments, instructions, self.split_info = load_segments(cfg)
        self.segments, self.instructions = segments, instructions

        all_obs = np.concatenate([s["obs"] for s in segments])
        all_act = np.concatenate([s["action"] for s in segments])
        self.obs_normalizer = MinMaxNormalizer(all_obs)
        self.action_normalizer = MinMaxNormalizer(all_act)
        self.obs = self.obs_normalizer.normalize(torch.from_numpy(all_obs))
        self.action = self.action_normalizer.normalize(torch.from_numpy(all_act))

        obs_idx, act_idx, seg = window_indices([len(s["obs"]) for s in segments], cfg)
        self.obs_idx = torch.from_numpy(obs_idx)
        self.act_idx = torch.from_numpy(act_idx)
        self.instr = torch.tensor([segments[k]["instr"] for k in seg], dtype=torch.long)

    def __len__(self):
        return len(self.obs_idx)

    def __getitem__(self, i):
        return {
            "obs": self.obs[self.obs_idx[i]],          # [n_obs_steps, 72]
            "action": self.action[self.act_idx[i]],    # [horizon, 7]
            "instr": self.instr[i],                    # 指令编号（语言编码在策略里查表得到）
        }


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


def split_by_demo(segments, n_val=2, seed=42):
    """按示教划分训练/验证：每个来源任务随机留 n_val 条示教做验证。

    划分单位是（任务, 示教）：任务 3 一条示教拆出的两个片段一定在同一边，
    所以 11 条指令各有 n_val 条验证示教。返回 (train_segments, val_segments)。
    """
    rng = np.random.default_rng(seed)
    demos = {}                                                  # 任务 → 示教名（按 load_segments 的顺序，确定性）
    for s in segments:
        lst = demos.setdefault(s["task"], [])
        if s["demo"] not in lst:
            lst.append(s["demo"])
    val = {(task, str(d)) for task, lst in demos.items() for d in rng.choice(lst, n_val, replace=False)}
    train_segs = [s for s in segments if (s["task"], s["demo"]) not in val]
    val_segs = [s for s in segments if (s["task"], s["demo"]) in val]
    return train_segs, val_segs


def load_instruction_embeddings(instructions, path=EMBEDDINGS_PATH):
    """按指令表的顺序取出预计算的 CLIP 向量 → ([n_instr, D], 模型名)。

    措辞必须与训练指令一字不差，缺任何一条都直接报错。
    """
    emb = torch.load(path, map_location="cpu", weights_only=True)
    missing = [t for t in instructions if t not in emb["train"]]
    assert not missing, f"{path} 里没有这些指令的编码（先运行 scripts/encode_instructions.py）：{missing}"
    return torch.stack([emb["train"][t] for t in instructions]).float(), emb["model"]


def load_name_embeddings(path=EMBEDDINGS_PATH):
    """objects / sites 每个元素名字的 CLIP 向量 → ({"objects": [4, D], "sites": [7, D]}, 模型名)，顺序同 OBJECT_NAMES / SITE_NAMES。"""
    emb = torch.load(path, map_location="cpu", weights_only=True)
    names = emb.get("names", {})
    missing = [n for n in OBJECT_NAMES + SITE_NAMES if n not in names]
    assert not missing, f"{path} 里没有这些名字的编码（重新运行 scripts/encode_instructions.py）：{missing}"
    return ({"objects": torch.stack([names[n] for n in OBJECT_NAMES]).float(),
             "sites": torch.stack([names[n] for n in SITE_NAMES]).float()}, emb["model"])


VARIANT_KEYS = ("site_pos", "fixture_qpos", "obj_pos", "obj_quat")   # 变体可以替换的原始量


def variant_obs(raw, start, n, site_pos=None, fixture_qpos=None, obj_pos=None, obj_quat=None):
    """一个反事实变体的 [n, 72] 观测：原片段的原始量换上变体给出的那些（None = 不换），再走 build_obs。

    raw：提取文件里该示教的组（或 {键: 数组} 字典）。
      A′（scripts/augment_fixtures.py）：site_pos、fixture_qpos——只改设施关节和随之移动的标记点，
        已排除任何与被改刚体接触的机器人与物体；
      物体增强（scripts/augment_objects.py）：obj_pos、obj_quat——只改一个没被移动过的物体，
        已排除它与机械臂、其他物体、支撑以外的刚体接触，以及支撑件移动。
    其余原始量取原片段。
    """
    d = {k: raw[k][start:start + n] for k in RAW_KEYS}
    for k, v in (("site_pos", site_pos), ("fixture_qpos", fixture_qpos), ("obj_pos", obj_pos), ("obj_quat", obj_quat)):
        if v is not None:
            d[k] = v
    return build_obs(d)


def load_variants(cfg: Config, segments, aug_path, n_val_demos, split_seed):
    """读 scripts/augment_fixtures.py 或 scripts/augment_objects.py 的变体，按片段组织。

    segments：数据集自己的（训练集）片段。变体按（任务, 示教, 片段起点）对上片段；变体文件的划分参数必须与数据集相同，
    且每个变体都必须对得上——验证示教的变体（如果有）会在这里报错，不会混进训练。
    返回 (var_obs72 [M, 72]，var_start：每个片段一个列表，第 c 个变体在 var_obs72 里的起点)。
    """
    key = {(s["task"], s["demo"], s["start"]): k for k, s in enumerate(segments)}
    var_start, chunks, m = [[] for _ in segments], [], 0
    with h5py.File(aug_path, "r") as f, h5py.File(cfg.states_path, "r") as ext:
        split = (int(f.attrs["n_val_demos"]), int(f.attrs["split_seed"]))
        assert split == (n_val_demos, split_seed), f"变体文件的划分 {split} 与数据集 {(n_val_demos, split_seed)} 不同"
        for task in f:
            for demo in f[task]:
                for name, g in f[task][demo].items():
                    k = key.get((task, demo, int(g.attrs["start"])))
                    assert k is not None, f"变体 {task}/{demo}/{name} 对不上训练集片段"
                    n = len(segments[k]["obs"])
                    assert int(g.attrs["length"]) == n, (task, demo, name)
                    for v in sorted(g, key=lambda x: int(x[1:])):   # v0, v1, ...
                        keys = set(g[v].keys())
                        assert keys and keys <= set(VARIANT_KEYS), f"变体 {task}/{demo}/{name}/{v} 有不认识的字段 {keys}"
                        chunks.append(variant_obs(ext[task][demo], segments[k]["start"], n,
                                                  **{key: g[v][key][()] for key in keys}))
                        var_start[k].append(m)
                        m += n
    var_obs72 = np.concatenate(chunks) if chunks else np.zeros((0, cfg.obs_dim), np.float32)
    return var_obs72, var_start


class LiberoGoalTokenDataset(Dataset):
    """LIBERO-Goal 接入 token 接口。样本格式与 PushTDataset 完全一致：

        {"obs": {"objects": [To, 4, 9], "sites": [To, 7, 3], "fixture": [To, 4],
                 "proprio": [To, 11], "instruction": [To, 512]},
         "action": [T, 7]}

    全是原始量（未归一化）：归一化在策略内部完成，统计量由 stats() 提供给 policy.fit_normalizer。
    instruction 是该窗口所属指令的 CLIP 向量，在 To 帧上重复；窗口的指令编号在 self.window_instr。

    state_noise（米）：只对训练集生效，给物体位置、标记点位置、末端位置加独立高斯噪声
    （每帧、每个元素、每个坐标独立），加在归一化之前。验证集永远不加。

    object_names=True：objects 变成 [To, 4, 9+512]、sites 变成 [To, 7, 3+512]，
    每个元素的位姿后面拼上它名字的 CLIP 向量（见 OBJECT_NAMES / SITE_NAMES）。stats() 只含位姿部分。

    aug_path（只对训练集生效）：反事实变体文件（scripts/augment_fixtures.py 的设施变体、scripts/augment_objects.py 的
    物体变体），一个路径或路径列表；多个文件时每个片段的变体合在一起。每次取样本时，从"该窗口所属片段的原片段
    和它的 K 个变体"里均匀随机挑一个（torch 随机数，每个 DataLoader worker 不同），取同样位置的窗口；动作永远来自原片段。
    数据集长度、窗口、训练步数都与不加增强时相同；变体不拼进数据集。stats() 包含变体（min-max 只看范围）。
    不给 aug_path 时不消耗随机数，样本与之前完全相同。验证集永远只用原片段。
    """

    def __init__(self, cfg: Config, train=True, n_val_demos=2, seed=42, state_noise=0.0, object_names=False,
                 segments=None, instructions=None, embeddings_path=EMBEDDINGS_PATH, aug_path=None):
        if segments is None:
            segments, instructions, _ = load_segments(cfg)
        train_segs, val_segs = split_by_demo(segments, n_val_demos, seed)
        self.segments = train_segs if train else val_segs
        self.instructions = instructions                        # 全局指令表：编号 → 文本（训练/验证共用）
        self.instr_emb, self.embedding_model = load_instruction_embeddings(instructions, embeddings_path)
        self.name_emb = None                                    # {"objects": [4, D], "sites": [7, D]}，不开时为 None
        if object_names:
            self.name_emb, name_model = load_name_embeddings(embeddings_path)
            assert name_model == self.embedding_model, (name_model, self.embedding_model)
        self.state_noise = float(state_noise) if train else 0.0
        self.cfg = cfg

        self.obs72 = np.concatenate([s["obs"] for s in self.segments])     # [N, 72]，所有片段首尾相接
        self.action = np.concatenate([s["action"] for s in self.segments])
        self.obs_idx, self.act_idx, self.window_seg = window_indices([len(s["obs"]) for s in self.segments], self.cfg)
        self.window_instr = np.array([self.segments[k]["instr"] for k in self.window_seg])
        self.seg_start = np.cumsum([0] + [len(s["obs"]) for s in self.segments])[:-1]   # 每个片段在 obs72 里的起点
        self.var_obs72, self.var_start, self.n_variants = None, None, None
        if train and aug_path is not None:                     # 反事实变体：只用于训练集
            paths = [aug_path] if isinstance(aug_path, (str, os.PathLike)) else list(aug_path)
            chunks, self.var_start, m = [], [[] for _ in self.segments], 0
            for p in paths:                                    # 多个文件：变体按片段合在一起，下标依次错开
                obs72, starts = load_variants(cfg, self.segments, p, n_val_demos, seed)
                for k, st in enumerate(starts):
                    self.var_start[k] += [m + x for x in st]
                chunks.append(obs72)
                m += len(obs72)
            self.var_obs72 = np.concatenate(chunks)
            self.n_variants = np.array([len(v) for v in self.var_start])

    def stats(self):
        """归一化统计用的原始数据（只来自本划分）。

        set 模态摊平成 [N*M, c]：所有元素共享按特征维的统计量。instruction 不在其中（不归一化）。
        """
        obs = self.obs72 if self.var_obs72 is None else np.concatenate([self.obs72, self.var_obs72])
        src = split_obs(obs, self.cfg)
        return {"action": self.action,
                "objects": src["objects"].reshape(-1, src["objects"].shape[-1]),
                "sites": src["sites"].reshape(-1, src["sites"].shape[-1]),
                "fixture": src["fixture"],
                "proprio": src["proprio"]}

    def __len__(self):
        return len(self.obs_idx)

    def __getitem__(self, i):
        src, idx = self.obs72, self.obs_idx[i]
        if self.var_obs72 is not None:                         # 原片段与它的 K 个变体里均匀挑一个：0 = 原片段
            k = self.window_seg[i]
            c = int(torch.randint(0, self.n_variants[k] + 1, ()))
            if c > 0:                                          # 窗口在片段内的位置不变，换成第 c 个变体的帧
                src, idx = self.var_obs72, self.var_start[k][c - 1] + (idx - self.seg_start[k])
        obs = token_obs(src[idx], self.instr_emb[self.window_instr[i]], self.name_emb, self.cfg)
        if self.state_noise > 0:                                # torch 的随机数在每个 DataLoader worker 里种子不同
            for x in (obs["objects"][..., :3], obs["sites"][..., :3], obs["proprio"][..., :3]):  # 物体、标记点、末端位置
                x += torch.randn_like(x) * self.state_noise    # 名字向量在位姿之后，不受影响
        return {"obs": obs, "action": torch.from_numpy(self.action[self.act_idx[i]])}


# ======================================================================
# 检查：python -m cerebel.data.libero_goal
# ======================================================================
if __name__ == "__main__":
    cfg = Config()
    ds = CerebelDataset(cfg)
    print(f"原子片段 {len(ds.segments)} 个，训练窗口 {len(ds)} 个，单帧观测 {cfg.obs_dim} 维")

    print("\n指令表（每条指令的片段数 / 窗口数）：")
    for i, text in enumerate(ds.instructions):
        n_seg = sum(s["instr"] == i for s in ds.segments)
        print(f"  [{i:2d}] {n_seg:3d} / {(ds.instr == i).sum().item():5d}   {text}")

    cuts = np.array(ds.split_info)
    print(f"\n任务 3 切分：{len(cuts)} 条示教")
    print(f"  切分点位置（占回合长度的比例）：均值 {np.mean(cuts[:, 0] / cuts[:, 1]):.2f}，"
          f"范围 {np.min(cuts[:, 0] / cuts[:, 1]):.2f} ~ {np.max(cuts[:, 0] / cuts[:, 1]):.2f}")
    print(f"  切分时上抽屉拉开量：{-cuts[:, 2].mean() * 100:.1f} 厘米（均值）")
    print(f"  切分时夹爪开合（手指位置）：均值 {cuts[:, 3].mean():.4f}")

    # 6D 检查：两列都应是单位向量且互相垂直
    raw = np.concatenate([s["obs"] for s in ds.segments])
    r6 = raw[:, 0 * 9 + 3: 0 * 9 + 9]                     # 第一个物体（碗）的 6D 朝向
    c1, c2 = r6[:, :3], r6[:, 3:]
    print(f"\n6D 检查（碗）：列长度偏离 1 的最大值 {np.abs(np.linalg.norm(c1, axis=1) - 1).max():.1e}，"
          f"两列点积最大值 {np.abs((c1 * c2).sum(1)).max():.1e}")

    print(f"\n归一化：观测中有 {ds.obs_normalizer.n_const} 维在整个数据集里几乎不变（常数标记点等）")
    print(f"  归一化后 obs 范围 [{ds.obs.min():.3f}, {ds.obs.max():.3f}]，"
          f"action 范围 [{ds.action.min():.3f}, {ds.action.max():.3f}]")
    s = ds[0]
    print(f"\n单个样本：obs {tuple(s['obs'].shape)}，action {tuple(s['action'].shape)}，instr {s['instr'].item()}")

    # token 接口：训练/验证按示教划分，归一化统计量在 set 元素之间共享
    from cerebel.data.normalizer import LinearNormalizer
    kw = dict(segments=ds.segments, instructions=ds.instructions)
    tr, va = LiberoGoalTokenDataset(cfg, train=True, **kw), LiberoGoalTokenDataset(cfg, train=False, **kw)
    print(f"\ntoken 接口：训练窗口 {len(tr)}，验证窗口 {len(va)}（合计 {len(tr) + len(va)}），"
          f"验证示教 {len({(s['task'], s['demo']) for s in va.segments})} 条，指令编码 {tr.embedding_model}")
    print("  样本：" + "，".join(f"{k} {tuple(v.shape)}" for k, v in tr[0]["obs"].items())
          + f"，action {tuple(tr[0]['action'].shape)}")
    norm = LinearNormalizer()
    min_range = {s.name: s.min_range for s in token_specs(cfg) if s.min_range is not None}
    norm.fit({k: torch.from_numpy(v) for k, v in tr.stats().items()}, min_range=min_range)
    print(f"  范围被放宽的维度（观测按 min_range={MIN_RANGE}，action 按常数规则）："
          + "，".join(f"{k} {n}" for k, n in norm.n_widened.items()))
    rng = {k: norm.normalize(k, torch.from_numpy(v)).aminmax() for k, v in tr.stats().items()}
    print("  训练集归一化后范围：" + "，".join(f"{k} [{r.min:.2f}, {r.max:.2f}]" for k, r in rng.items()))