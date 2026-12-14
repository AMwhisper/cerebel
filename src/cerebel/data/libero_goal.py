"""Cerebel 的数据：把回放提取的原始状态转换成中间层的输入，按原子指令组织成训练样本。

三件事：
  1. 表示转换：四元数 → 6D 朝向，拼成每帧 72 维的通用观测（所有物体用同一种格式）
  2. 任务切分：任务 3 "打开上层抽屉并把碗放进去" 是复合任务，在抽屉打开的那一刻切成两条原子指令
  3. 窗口切分：和 mini_dp 一样，切成（2 帧观测，16 步动作）的窗口，每个样本附带指令编号

运行 `python -m cerebel.data.libero_goal` 会打印统计信息并做几项检查。
"""
import h5py
import numpy as np
import torch
from torch.utils.data import Dataset

from cerebel.config import Config 

COMPOSITE_TASK = "open_the_top_drawer_and_put_the_bowl_inside"
SPLIT_INSTRUCTIONS = ("open the top drawer of the cabinet",
                      "put the bowl in the top drawer of the cabinet")
TOP_DRAWER = 0          # fixture_qpos 的第 0 维是上层抽屉（顺序见 extract_states.py 的 JOINTS）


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


def build_obs(d):
    """把一条示教的原始状态拼成 [T, 72] 的观测。顺序：物体、标记点、设施关节、末端、夹爪。"""
    T = len(d["actions"])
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

    每个片段：{"obs": [T,72], "action": [T,7], "instr": 指令编号, "task": 来源任务名, "demo": 示教名}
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
                                         task=task, demo=dname))
                    continue

                # 复合任务：在上层抽屉打开的时刻切成两段
                q = d["fixture_qpos"][()][:, TOP_DRAWER]
                if q[-1] > -cfg.min_drawer_open:
                    print(f"  跳过 {task}/{dname}：上层抽屉最终只拉开 {-q[-1] * 100:.1f} 厘米")
                    continue
                cut = find_split(q, cfg.split_ratio)
                split_info.append((cut, len(q), q[cut], d["gripper_qpos"][()][cut, 0]))
                for text, sl in zip(SPLIT_INSTRUCTIONS, (slice(0, cut), slice(cut, None))):
                    segments.append(dict(obs=obs[sl], action=act[sl], instr=instr_id(text),
                                         task=task, demo=dname))
    return segments, instructions, split_info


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

        # 窗口切分：和 mini_dp 完全相同的逻辑，每个片段当作一个独立的"回合"
        drop = cfg.horizon - cfg.n_action_steps - cfg.n_obs_steps + 1
        obs_off = np.arange(-(cfg.n_obs_steps - 1), 1)
        act_off = np.arange(-(cfg.n_obs_steps - 1), cfg.horizon - cfg.n_obs_steps + 1)
        obs_idx, act_idx, instr = [], [], []
        start = 0
        for s in segments:
            end = start + len(s["obs"])
            for t in range(start, max(start, end - drop)):
                obs_idx.append(np.clip(t + obs_off, start, end - 1))
                act_idx.append(np.clip(t + act_off, start, end - 1))
                instr.append(s["instr"])
            start = end
        self.obs_idx = torch.from_numpy(np.stack(obs_idx))
        self.act_idx = torch.from_numpy(np.stack(act_idx))
        self.instr = torch.tensor(instr, dtype=torch.long)

    def __len__(self):
        return len(self.obs_idx)

    def __getitem__(self, i):
        return {
            "obs": self.obs[self.obs_idx[i]],          # [n_obs_steps, 72]
            "action": self.action[self.act_idx[i]],    # [horizon, 7]
            "instr": self.instr[i],                    # 指令编号（语言编码在策略里查表得到）
        }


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