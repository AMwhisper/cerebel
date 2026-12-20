"""P0：按控制模式"保持"（scene.hold）与子步接触记录器（需要 LIBERO 环境）。

    python tests/test_substeps.py
    PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 pytest tests/test_substeps.py

  - 增量模式的 hold(n) 与以前的 n 次 step(NOOP) 逐位相同（状态与逐步摘要）；
  - 绝对模式的 hold 不再把 NOOP 当成基座原点的目标：挪动物体 + 落稳前后末端位移 < 1 毫米；
  - 开、关子步记录器，增量 / 绝对模式的短运行（含挪动物体后的 hold）逐位相同；每个策略步记 25 个子步，
    步号、子步号、种类（reset 落稳 / 策略步 / 保持）与接触类别正确。
"""
import numpy as np
import pytest

from cerebel.actions import log_so3, quat_to_mat
from cerebel.envs.libero import NOOP, LiberoGoalScene, state_digest
from cerebel.envs.libero.substeps import class_pairs

TASK = 6                                                            # "put the cream cheese in the bowl" 所在的任务
ACTS = [np.array([0.3, -0.2, -0.5, 0, 0, 0.1, -1.0]), np.array([0.0, 0.4, 0.2, 0.05, 0, 0, 1.0])] * 3


def run(control, substeps, hold_n=0):
    sc = LiberoGoalScene(TASK, control=control, substeps=substeps)
    st = sc.reset(seed=6001)
    digs = [state_digest(st)]
    if hold_n:
        sc.physics.translate_object("plate_1", np.array([0.01, 0.0, 0.0]))
        digs.append(state_digest(sc.hold(hold_n)))
    for a in ACTS:
        if control == "absolute":                                   # 绝对模式：命令 = 当前末端（基座系）附近的目标
            st = sc.state()
            p = st["eef_pos"] - np.array(sc.state_spec.base_pos) + 0.02 * a[:3]
            a = np.r_[p, log_so3(quat_to_mat(st["eef_quat"])), a[6]]
        digs.append(state_digest(sc.step(a)))
    rec = sc.substeps.arrays() if substeps else None
    sc.close()
    return digs, rec


@pytest.mark.parametrize("control", ["delta", "absolute"])
def test_recorder_does_not_change_trajectory(control):
    off, _ = run(control, False, hold_n=3)
    on, rec = run(control, True, hold_n=3)
    assert off == on
    n_steps = 10 + 3 + len(ACTS)                                    # reset 落稳 10 + hold 3 + 策略步
    assert len(rec["meta"]) == 25 * n_steps
    assert np.array_equal(rec["meta"][:, 1], np.tile(np.arange(25), n_steps))
    assert np.array_equal(np.bincount(rec["meta"][:, 2]), [250, 25 * len(ACTS), 75])   # reset、step、hold
    assert np.array_equal(rec["meta"][::25, 0], np.arange(n_steps))
    assert set(rec["classes"]) >= {"arm", "finger_l", "finger_r", "table", "plate_1", "wooden_cabinet_1"}
    on_table = class_pairs(rec, {"plate_1"}, {"table"})
    assert on_table.any() and (rec["contact_depth"] >= 0).all()


def test_delta_hold_equals_step_noop():
    """增量模式：hold(n) 与 n 次 step(NOOP) 的状态逐位相同。"""
    out = []
    for use_hold in (True, False):
        sc = LiberoGoalScene(TASK)
        sc.reset(seed=6002)
        sc.physics.translate_object("plate_1", np.array([0.0, 0.01, 0.0]))
        if use_hold:
            st = sc.hold(10)
        else:
            for _ in range(10):
                st = sc.step(NOOP)
        out.append(state_digest(st))
        sc.close()
    assert out[0] == out[1]


def test_absolute_hold_keeps_eef():
    """绝对模式：挪动物体后 hold(10)，末端位移 < 1 毫米（以前的 step(NOOP) 会把末端拉向基座原点，约 30 厘米）。"""
    sc = LiberoGoalScene(TASK, control="absolute")
    st0 = sc.reset(seed=6003)
    sc.physics.translate_object("plate_1", np.array([0.0, -0.01, 0.0]))
    st = sc.hold(10)
    assert np.linalg.norm(st["eef_pos"] - st0["eef_pos"]) < 1e-3
    sc.close()


def test_full_snapshot_restore_and_setup_mid():
    """P2.6-C：取完整快照不改变轨迹；在同样的场景里恢复快照后继续同样的命令，逐位复现不中断的轨迹；
    setup_mid 之后状态就是给定的扁平状态、qacc_warmstart 全为 0、夹爪的 current_action 是给定值。"""
    from cerebel.demogen.replay import Replayer
    rp = Replayer(TASK, control="absolute")
    st = rp.scene.reset(seed=6001, settle=0)
    p0 = st["eef_pos"] - np.array(rp.scene.state_spec.base_pos)
    r0 = log_so3(quat_to_mat(st["eef_quat"]))
    cmds = [np.r_[p0 + np.array([0.004 * k, -0.003 * k, -0.01 * k]), r0, -1.0 if k < 4 else 1.0] for k in range(8)]
    a = rp.run(cmds, snap_at=(3, 5))
    rp.scene.reset(seed=6001, settle=0)
    b = rp.run(cmds)
    assert np.array_equal(a["flats"], b["flats"])
    assert np.abs(a["snaps"][5]["qacc_warmstart"]).max() > 0
    for t0 in (3, 5):
        rp.scene.reset(seed=6001, settle=0)
        rp.restore_snapshot(a["snaps"][t0])
        r = rp.run(cmds[t0:])
        assert np.array_equal(r["flats"], a["flats"][t0:]), t0
    g = np.array([0.3, -0.3])
    rp.setup_mid(a["flats"][4], None, g)
    assert np.array_equal(rp.flat(), a["flats"][4])
    assert not np.any(rp.scene.physics.mj_data.qacc_warmstart)
    assert np.array_equal(rp.scene.env.env.robots[0].gripper.current_action, g)
    rp.close()


def test_detail_and_probe_do_not_change_trajectory():
    """记录器的 detail、probe、forces 都打开（包了 set_state_from_flattened、forward），轨迹仍逐位相同；快照在预期的时刻。"""
    def go(on):
        sc = LiberoGoalScene(TASK, control="absolute", substeps=True)
        if on:
            sc.substeps.detail = sc.substeps.probe = "cream_cheese_1"
            sc.substeps.forces = True
        st = sc.reset(seed=6004, settle=0)
        digs = [state_digest(st)]
        for a in ACTS:
            p = sc.state()["eef_pos"] - np.array(sc.state_spec.base_pos) + 0.02 * a[:3]
            digs.append(state_digest(sc.step(np.r_[p, log_so3(quat_to_mat(sc.state()["eef_quat"])), a[6]])))
        snaps = [x["label"] for x in sc.substeps.snapshots]
        rec = sc.substeps.arrays()
        sc.close()
        return digs, snaps, rec
    off, _, _ = go(False)
    on, snaps, rec = go(True)
    assert off == on
    assert snaps[:3] == ["rebuilt", "injected_before_forward", "after_first_forward"]
    n = 25 * len(ACTS)
    assert rec["finger_qpos"].shape == (n, 2) and rec["obj_qvel"].shape == (n, 4, 6) and rec["ctrl"].shape[0] == n


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q", "-p", "no:cacheprovider"]))
