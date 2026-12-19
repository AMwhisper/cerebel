"""Cerebel 中间层的全部超参数。"""
import os
from dataclasses import dataclass
from pathlib import Path

# 项目根目录：数据路径都基于它（不依赖当前工作目录）。默认 config.py → cerebel → src → 项目根目录；
# 设了环境变量 CEREBEL_ROOT（非空）时用它，比如包没有以可编辑方式安装、或数据放在别处时。
ROOT = Path(os.environ["CEREBEL_ROOT"]).resolve() if os.environ.get("CEREBEL_ROOT") else Path(__file__).resolve().parents[2]
REGIONS_PATH = ROOT / "data/cerebel/start_regions.json"                # 起始区域（scripts/compute_start_regions.py 的输出，运行时移位用）

@dataclass
class Config:
    # ---------------- 数据 ----------------
    states_path: str = str(ROOT / "data/cerebel/libero_goal_states.hdf5")   # 绝对路径，在哪里运行都能找到
    n_objects: int = 4            # 可移动物体数
    n_sites: int = 7              # 设施标记点数
    n_fixture_joints: int = 4     # 3 个抽屉 + 炉灶旋钮
    action_dim: int = 7           # Δ位置 3 + Δ朝向（轴角）3 + 夹爪 1

    # 任务 3 的切分：上抽屉第一次达到"该回合最终拉开量"的这个比例时切开
    split_ratio: float = 0.9
    min_drawer_open: float = 0.10  # 最终拉开不到 10 厘米的示教视为异常，跳过

    # ---------------- 时间窗口 ----------------
    n_obs_steps: int = 2
    horizon: int = 16
    n_action_steps: int = 8

    # ---------------- 扩散 ----------------
    num_train_timesteps: int = 100
    clip_sample: bool = True
    clip_sample_range: float = 1.0

    # ---------------- 网络 ----------------
    down_dims: tuple = (256, 512, 1024)
    diffusion_step_embed_dim: int = 256
    kernel_size: int = 5
    n_groups: int = 8

    # ---------------- 训练 ----------------
    batch_size: int = 256
    lr: float = 1e-4
    adam_betas: tuple = (0.95, 0.999)
    weight_decay: float = 1e-6
    warmup_steps: int = 500
    train_steps: int = 20_000
    ema_power: float = 0.75
    ema_max_decay: float = 0.9999
    num_workers: int = 8
    log_freq: int = 100
    save_freq: int = 5_000
    seed: int = 0
    device: str = "cuda"
    output_dir: str = "outputs"

    @property
    def obs_dim(self) -> int:
        """单帧观测维度：物体 4×(3+6) + 标记点 7×3 + 设施关节 4 + 末端 (3+6) + 夹爪 2 = 72"""
        return self.n_objects * 9 + self.n_sites * 3 + self.n_fixture_joints + 9 + 2