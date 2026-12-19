"""评估路径构建的观测与训练数据逐位相同（需要 LIBERO 环境、原始示教和 data/cerebel/ 下的提取数据）。

    PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 pytest tests/test_libero_eval_obs.py -s
    python tests/test_libero_eval_obs.py

做法：把设施放回示教录制时的位置，再把验证集每个片段对应的示教 states 逐帧设回场景（set_state，不推进物理），
按评估脚本的方式维护观测历史（ObsHistory：开头用第一帧填满，之后每帧 push），
与 LiberoGoalTokenDataset 对应窗口的样本逐项 torch.equal。不开 / 开 object_names 两种设置都检查。
验证集覆盖全部 10 个任务（任务 3 的两段都在内），共 22 个片段。
"""
import h5py
import numpy as np
import torch

from cerebel.config import ROOT, Config
from cerebel.data.libero_goal import LiberoGoalTokenDataset, load_segments
from cerebel.envs.libero_goal import LiberoGoalScene, task_id_by_name
from cerebel.obs.libero_goal import ObsHistory

RAW_DIR = ROOT / "data/LIBERO-datasets/libero_goal"


def replay_segments(segments):
    """逐帧回放每个片段，返回 {片段下标: [read_state 的结果, ...]}。同一个任务只建一次场景。"""
    frames, by_task = {}, {}
    for k, s in enumerate(segments):
        by_task.setdefault(s["task"], []).append(k)
    for task, ks in by_task.items():
        scene = LiberoGoalScene(task_id_by_name(task))
        with h5py.File(RAW_DIR / f"{task}_demo.hdf5", "r") as raw:
            for k in ks:
                s = segments[k]
                states = raw["data"][s["demo"]]["states"][()]
                scene.use_demo_fixtures(raw["data"][s["demo"]].attrs["model_file"])   # 设施放回录制时的位置（与提取时一致）
                frames[k] = [scene.set_state(states[s["start"] + j]) for j in range(len(s["obs"]))]
        scene.close()
    return frames


def test_eval_obs_matches_dataset():
    cfg = Config()
    segments, instructions, _ = load_segments(cfg)
    datasets = {names: LiberoGoalTokenDataset(cfg, train=False, object_names=names,
                                              segments=segments, instructions=instructions)
                for names in (False, True)}
    val_segments = datasets[False].segments
    assert len({s["task"] for s in val_segments}) == 10
    frames = replay_segments(val_segments)
    offsets = np.cumsum([0] + [len(s["obs"]) for s in val_segments])
    for names, ds in datasets.items():
        n_checked = 0
        for k, seg in enumerate(val_segments):
            # 本片段的窗口：最后一个观测帧（当前帧）在片段内的帧号 → 窗口下标
            windows = {int(ds.obs_idx[w][-1] - offsets[k]): w for w in np.flatnonzero(ds.window_seg == k)}
            instr_vec = ds.instr_emb[seg["instr"]]
            hist = None
            for j, state in enumerate(frames[k]):
                if hist is None:
                    hist = ObsHistory(state, cfg.n_obs_steps)       # 回合开始：第一帧填满历史
                else:
                    hist.push(state)
                if j not in windows:                                # 片段末尾没有窗口（动作不够一个块）
                    continue
                live = hist.obs(instr_vec, ds.name_emb, cfg)
                sample = ds[windows[j]]["obs"]
                assert live.keys() == sample.keys()
                for key in sample:
                    assert live[key].dtype == sample[key].dtype and torch.equal(live[key], sample[key]), \
                        (names, seg["task"], seg["demo"], j, key, (live[key] - sample[key]).abs().max())
                n_checked += 1
        assert n_checked == len(ds), (n_checked, len(ds))         # 验证集的每个窗口都比过
        print(f"object_names={names}：{len(val_segments)} 个片段、{n_checked} 个窗口，评估观测与数据集样本逐位相同")


if __name__ == "__main__":
    test_eval_obs_matches_dataset()
    print("ok test_eval_obs_matches_dataset")
