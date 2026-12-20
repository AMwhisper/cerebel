"""示教生成 v2 · 来源示教（P1、P3，只读）：#1、#7、#2 的训练示教，事件、过渡窗口与来源资格。

数据：提取文件（data/cerebel/libero_goal_states.hdf5）里当前划分（与训练相同的 n_val_demos、split_seed）的训练示教，
每条指令 48 条；三条指令都不是任务 3，片段就是整条示教（start = 0）。
每条来源记下（定义见 cerebel.demogen.design）：
  x0      被操作物体第 0 帧的水平位置（世界系，米）
  e_tc    事件（第一次闭合命令 t_c）那一步 EefTarget 标签的水平位置（基座系，米）
  n_close / n_open / t_c / t_r / t_lift，以及过渡窗口的 t_near / t_peak / t_far / peak_ok
来源资格（P3）：恰好一次闭合、一次张开；t_c < t_lift < t_r；源片段的目标谓词成立（第一帧为假、结束帧为真，
与增强脚本相同；需要 LIBERO，见 goal_holds）。异常示教不作来源，但仍留在原始训练集里。
"""
import numpy as np

from cerebel.config import Config
from cerebel.data.libero_goal import load_segments, split_by_demo, window_indices
from cerebel.demogen.design import gripper_events, lift_time, window_times
from cerebel.envs.libero.specs import OBJECTS

INSTRUCTIONS = ("put the bowl on the stove", "put the cream cheese in the bowl", "put the wine bottle on top of the cabinet")
MANIPULATED = {"put the bowl on the stove": "akita_black_bowl_1",          # 被操作物体 = 目标谓词的第一个参数
               "put the cream cheese in the bowl": "cream_cheese_1",
               "put the wine bottle on top of the cabinet": "wine_bottle_1"}


def load_sources(n_val_demos=2, split_seed=42, cfg=None):
    """训练示教里三条指令的来源 → (sources 列表, 指令表, 全部训练片段)。每个来源是 dict（字段见模块说明，另有
    task、demo、start、instr（编号）、text、obj、T、labels [T, 10]（EefTarget 标签）、z_obj [T]、
    eef [T, 3]（末端位置，提取文件）、obj_p [T, 3]（被操作物体位置）。"""
    cfg = cfg or Config(action_dim=10)
    segs, instructions, _ = load_segments(cfg, "eef_target")
    train, _ = split_by_demo(segs, n_val_demos, split_seed)
    out = []
    for s in train:
        text = instructions[s["instr"]]
        if text not in INSTRUCTIONS:
            continue
        assert s["start"] == 0
        obj = MANIPULATED[text]
        i = OBJECTS.index(obj)
        lab = s["action"].astype(np.float64)
        z_obj = s["obs"][:, 9 * i + 2].astype(np.float64)
        ev = gripper_events(lab[:, 9])
        t_lift = lift_time(z_obj, ev["t_c"]) if ev["t_c"] is not None else None
        times = window_times(lab[:, 2], ev["t_c"], t_lift, ev["t_r"])
        out.append({"task": s["task"], "demo": s["demo"], "start": 0, "instr": int(s["instr"]), "text": text, "obj": obj,
                    "T": len(lab), "labels": lab, "z_obj": z_obj, "x0": s["obs"][0, 9 * i: 9 * i + 2].astype(np.float64),
                    "eef": s["obs"][:, 61:64].astype(np.float64), "obj_p": s["obs"][:, 9 * i: 9 * i + 3].astype(np.float64),
                    "e_tc": lab[ev["t_c"], :2].copy(), **ev, "t_lift": t_lift, **times})
    return out, instructions, train


def one_grasp(src):
    """恰好一次闭合、一次张开。"""
    return src["n_close"] == 1 and src["n_open"] == 1


def lift_ok(src):
    return src["t_lift"] is not None and src["t_r"] is not None and src["t_c"] < src["t_lift"] < src["t_r"]


def goal_holds(sources, raw_dir):
    """源片段的目标谓词：第一帧为假、结束帧（整条示教 = 最后一帧）为真 → {(task, demo): bool}。需要 LIBERO。
    与增强脚本相同：先按示教的 model_file 恢复设施摆放，再逐帧设状态（不推进物理）。"""
    import h5py
    from cerebel.envs.libero import LiberoGoalScene, instruction_specs, task_id_by_name
    goal_of = {s["text"]: s["goal"] for s in instruction_specs()}
    out, scenes = {}, {}
    for src in sources:
        task = src["task"]
        if task not in scenes:
            scenes[task] = LiberoGoalScene(task_id_by_name(task))
        sc = scenes[task]
        with h5py.File(f"{raw_dir}/{task}_demo.hdf5", "r") as raw:
            d = raw["data"][src["demo"]]
            sc.use_demo_fixtures(d.attrs["model_file"])
            states = d["states"][()]
        goal = goal_of[src["text"]]
        sc.set_state(states[0])
        g0 = sc.check(goal)
        sc.set_state(states[len(states) - 1])
        out[(task, src["demo"])] = (not g0) and sc.check(goal)
    for sc in scenes.values():
        sc.close()
    return out


def window_counts(train, cfg=None):
    """每个训练片段的窗口数 {(task, demo, start): n}（与训练数据集的 window_indices 相同）。"""
    cfg = cfg or Config()
    _, _, seg = window_indices([len(s["obs"]) for s in train], cfg)
    n = np.bincount(seg, minlength=len(train))
    return {(s["task"], s["demo"], s["start"]): int(n[k]) for k, s in enumerate(train)}
