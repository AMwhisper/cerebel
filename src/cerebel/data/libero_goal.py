"""Cerebel 的数据：把回放提取的原始状态转换成中间层的输入，按原子指令组织成训练样本。

三件事：
  1. 表示转换：四元数 → 6D 朝向，拼成每帧 72 维的通用观测（所有物体用同一种格式）。
     定义在 cerebel.obs.libero_goal（中间层运行时也用它），这里导入后用于读取示教和取样本
  2. 任务切分：任务 3 "打开上层抽屉并把碗放进去" 是复合任务，在抽屉打开的那一刻切成两条原子指令
  3. 窗口切分：和 mini_dp 一样，切成（2 帧观测，16 步动作）的窗口，每个样本附带指令编号

两种数据集：
  - CerebelDataset：72 维扁平观测 + 指令编号（早期版本，配合 U-Net 用）
  - LiberoGoalTokenDataset：按模态组织的 token 接口格式，与 PushTDataset 一致，配合 TransformerDiffusionPolicy 用

运行 `python -m cerebel.data.libero_goal` 会打印统计信息并做几项检查。
"""
import os

import h5py
import numpy as np
import torch
from torch.utils.data import Dataset

from cerebel.config import ROOT, Config
from cerebel.obs.libero_goal import (MIN_RANGE, OBJECT_NAMES, RAW_KEYS, SITE_NAMES, build_obs, split_obs, token_obs,
                                     token_specs)   # 观测定义在 cerebel.obs（运行时与训练数据共用）
from cerebel.envs.libero.specs import (COMPOSITE_TASK, ROBOT_BASE_POS, ROBOT_BASE_QUAT,  # 任务常量定义在环境的对象表里，
                                       SPLIT_INSTRUCTIONS)                                   # 不载入 LIBERO
from cerebel.actions import eef_target_labels                        # 末端目标位姿的动作标签（只依赖 numpy）

TOP_DRAWER = 0          # fixture_qpos 的第 0 维是上层抽屉（顺序见 extract_states.py 的 JOINTS）
EMBEDDINGS_PATH = ROOT / "data/cerebel/instruction_embeddings.pt"   # scripts/encode_instructions.py 的输出
AUG_PATH = ROOT / "data/cerebel/libero_goal_states_aug.hdf5"          # scripts/augment_fixtures.py 的输出（A′ 反事实变体）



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
def load_segments(cfg: Config, action_space="eef_delta"):
    """读取全部示教，返回原子片段列表和指令表。

    每个片段：{"obs": [T,72], "action": [T,7 或 10], "instr": 指令编号, "task": 来源任务名, "demo": 示教名,
              "start": 片段第一帧在示教中的帧号（任务 3 的第二段 = split_frame，其余为 0）}
    action_space：
      "eef_delta"（默认）：原始的增量动作（OSC_POSE，7 维）；
      "eef_target"：每步控制器的目标位姿，基座系 [位置 3, 6D 6, 夹爪 1]（cerebel.actions.eef_target_labels，
                    由实际末端位姿 eef_pos / eef_quat 与原始动作还原；scripts/verify_eef_targets.py 与 robosuite 核对过）。
                    整条示教一起算再切分（"旋转全零沿用上一步目标"跨过任务 3 的切分点）；基座位姿取 specs.ROBOT_BASE_*。
    """
    assert action_space in ("eef_delta", "eef_target"), action_space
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
                obs = build_obs(d)
                if action_space == "eef_delta":
                    act = d["actions"][()].astype(np.float32)
                else:                                          # 用 float64 的原始量算，最后才转 float32
                    act = eef_target_labels(d["eef_pos"][()], d["eef_quat"][()], d["actions"][()],
                                            ROBOT_BASE_POS, ROBOT_BASE_QUAT)[0].astype(np.float32)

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


MANIFEST_HEADER = ("split", "task_id", "task", "demo_id", "start", "instr", "instruction")


def split_manifest(cfg: Config, train_segments, val_segments, instructions):
    """训练 / 验证划分清单（制表符分隔的文本，第一行是表头 MANIFEST_HEADER）：每个片段一行。

    (task_id, demo_id) 是原始示教的唯一标识（task_id 取自提取文件里每个任务组的 task_id 属性）；同时记下片段的起点帧
    与所属的原子指令（编号与文本）。任务 3 的一条示教拆成两个片段，占两行。
    行按 (split, task_id, 示教编号, start) 排序，与片段列表的顺序无关；换行符 \\n，最后一行也以 \\n 结尾。
    训练脚本把原文存进运行目录，SHA-256 记进来源信息（cerebel.provenance.data_provenance）。
    """
    with h5py.File(cfg.states_path, "r") as f:
        task_ids = {t: int(f[t].attrs["task_id"]) for t in f}
    rows = [(split, task_ids[s["task"]], s["task"], s["demo"], int(s["start"]), int(s["instr"]))
            for split, segs in (("train", train_segments), ("val", val_segments)) for s in segs]
    rows.sort(key=lambda r: (r[0], r[1], int(r[3].split("_")[1]), r[4]))
    assert len({r[:2] + r[3:5] for r in rows}) == len(rows), "清单里有重复的片段"
    demos = {sp: {(r[1], r[3]) for r in rows if r[0] == sp} for sp in ("train", "val")}
    assert not demos["train"] & demos["val"], "同一条示教同时出现在训练和验证里"
    lines = ["\t".join(MANIFEST_HEADER)]
    lines += ["\t".join(map(str, (*r, instructions[r[5]]))) for r in rows]
    return "\n".join(lines) + "\n"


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
         "action": [T, 7]}            （action_space="eef_target" 时 [T, 10]，见 load_segments）

    全是原始量（未归一化）：归一化在策略内部完成，统计量由 stats() 提供给 policy.fit_normalizer。
    instruction 是该窗口所属指令的 CLIP 向量，在 To 帧上重复；窗口的指令编号在 self.window_instr。

    state_noise（米）：只对训练集生效，给物体位置、标记点位置、末端位置加独立高斯噪声
    （每帧、每个元素、每个坐标独立），加在归一化之前。验证集永远不加。

    object_names=True：objects 变成 [To, 4, 9+512]、sites 变成 [To, 7, 3+512]，
    每个元素的位姿后面拼上它名字的 CLIP 向量（见 OBJECT_NAMES / SITE_NAMES）。stats() 只含位姿部分。

    aug_path（只对训练集生效）：反事实变体文件（scripts/augment_fixtures.py 的设施变体、scripts/augment_objects.py 的
    物体变体），一个路径或路径列表；多个文件时每个片段的变体合在一起。每次取样本时，从"该窗口所属片段的原片段
    和它的 K 个变体"里均匀随机挑一个（torch 随机数，每个 DataLoader worker 不同），取同样位置的窗口；动作永远来自原片段。
    数据集长度、窗口、训练步数都与不加增强时相同；变体不拼进数据集。stats() 只用原片段：加不加增强，归一化完全相同
    （物体变体有的在原数据范围之外，归一化后会超出 [-1, 1]）。
    不给 aug_path 时不消耗随机数，样本与之前完全相同。验证集永远只用原片段。
    """

    def __init__(self, cfg: Config, train=True, n_val_demos=2, seed=42, state_noise=0.0, object_names=False,
                 segments=None, instructions=None, embeddings_path=EMBEDDINGS_PATH, aug_path=None,
                 action_space="eef_delta"):
        if segments is None:
            segments, instructions, _ = load_segments(cfg, action_space)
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
        self.embeddings_path = embeddings_path
        self.aug_paths = []                                    # 实际读取的变体文件（只有训练集）

        self.obs72 = np.concatenate([s["obs"] for s in self.segments])     # [N, 72]，所有片段首尾相接
        self.action = np.concatenate([s["action"] for s in self.segments])
        self.obs_idx, self.act_idx, self.window_seg = window_indices([len(s["obs"]) for s in self.segments], self.cfg)
        self.window_instr = np.array([self.segments[k]["instr"] for k in self.window_seg])
        self.seg_start = np.cumsum([0] + [len(s["obs"]) for s in self.segments])[:-1]   # 每个片段在 obs72 里的起点
        self.var_obs72, self.var_start, self.n_variants = None, None, None
        if train and aug_path is not None:                     # 反事实变体：只用于训练集
            paths = [aug_path] if isinstance(aug_path, (str, os.PathLike)) else list(aug_path)
            self.aug_paths = paths
            chunks, self.var_start, m = [], [[] for _ in self.segments], 0
            for p in paths:                                    # 多个文件：变体按片段合在一起，下标依次错开
                obs72, starts = load_variants(cfg, self.segments, p, n_val_demos, seed)
                for k, st in enumerate(starts):
                    self.var_start[k] += [m + x for x in st]
                chunks.append(obs72)
                m += len(obs72)
            self.var_obs72 = np.concatenate(chunks)
            self.n_variants = np.array([len(v) for v in self.var_start])

    def data_files(self):
        """这个数据集实际读取的数据文件 [(角色, 路径), ...]，给 cerebel.provenance.data_provenance 算哈希：
        提取文件（片段与变体观测都从它读；片段由外部传入时，调用方要用同一个 cfg 读）、每个变体文件、指令 / 名字向量文件。"""
        return ([("states", self.cfg.states_path)] + [("aug", p) for p in self.aug_paths]
                + [("embeddings", self.embeddings_path)])

    def stats(self):
        """归一化统计用的原始数据（只来自本划分的原片段，不含反事实变体）。

        set 模态摊平成 [N*M, c]：所有元素共享按特征维的统计量。instruction 不在其中（不归一化）。
        """
        src = split_obs(self.obs72, self.cfg)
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
    from cerebel.policies.normalizer import LinearNormalizer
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