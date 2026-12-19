"""分析回放提取出来的状态数据，为中间层的设计做决定。

    python scripts/analyze_states.py

回答三个问题：
  1. 每个物体倾斜了多少 → 朝向能不能只用 yaw 表示
  2. 设施关节在回合开始和结束时的值 → "打开了"的阈值，任务 3 怎么切分
  3. 每个物体从开始到结束移动了多远 → 每个任务实际操作的是哪个物体
"""
import h5py
import numpy as np

PATH = "data/cerebel/libero_goal_states.hdf5"
OBJECTS = ["bowl", "cheese", "wine", "plate"]                    # 顺序与提取脚本中的 OBJECTS 一致
JOINTS = ["上抽屉", "中抽屉", "下抽屉", "旋钮"]                     # 顺序与提取脚本中的 JOINTS 一致


def tilt_deg(quat_xyzw):
    """物体 z 轴与世界 z 轴的夹角（度）。R33 = 1 - 2(qx² + qy²) 就是这个夹角的余弦。"""
    qx, qy = quat_xyzw[..., 0], quat_xyzw[..., 1]
    r33 = np.clip(1 - 2 * (qx ** 2 + qy ** 2), -1, 1)
    return np.degrees(np.arccos(r33))


def main():
    with h5py.File(PATH, "r") as f:
        tasks = sorted(f.keys(), key=lambda k: f[k].attrs["task_id"])

        print("=" * 100)
        print("【回合长度】与【每个物体从开始到结束的平均位移（厘米）】")
        print(f"{'编号':<4}{'长度 均值/最小/最大':<20}" + "".join(f"{o:>10}" for o in OBJECTS) + "    指令")
        for t in tasks:
            g = f[t]
            demos = list(g.keys())
            lens = [len(g[d]["actions"]) for d in demos]
            disp = np.mean([np.linalg.norm(g[d]["obj_pos"][-1] - g[d]["obj_pos"][0], axis=-1)
                            for d in demos], axis=0) * 100
            print(f"{g.attrs['task_id']:<4}{np.mean(lens):>6.0f} / {min(lens):>3} / {max(lens):<6}"
                  + "".join(f"{x:>10.1f}" for x in disp) + f"    {g.attrs['language']}")

        print("\n" + "=" * 100)
        print("【物体倾斜角（度）】所有任务、所有帧中的 最大值 / 99 分位数")
        all_quat = np.concatenate([f[t][d]["obj_quat"][()] for t in tasks for d in f[t]])   # [总帧数, 4, 4]
        tilt = tilt_deg(all_quat)                                                           # [总帧数, 4]
        for i, o in enumerate(OBJECTS):
            print(f"  {o:<8} 最大 {tilt[:, i].max():6.1f}    99 分位 {np.percentile(tilt[:, i], 99):6.1f}")

        print("\n" + "=" * 100)
        print("【设施关节】回合开始 → 结束 的平均值（抽屉单位米，负值为拉开；旋钮单位弧度）")
        print(f"{'编号':<4}" + "".join(f"{j:>18}" for j in JOINTS))
        for t in tasks:
            g = f[t]
            start = np.mean([g[d]["fixture_qpos"][0] for d in g], axis=0)
            end = np.mean([g[d]["fixture_qpos"][-1] for d in g], axis=0)
            print(f"{g.attrs['task_id']:<4}" + "".join(f"{s:>8.3f} → {e:<7.3f}" for s, e in zip(start, end)))


if __name__ == "__main__":
    main()
