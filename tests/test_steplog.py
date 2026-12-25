"""逐步记录器（envs/libero/steplog.py，需要 LIBERO 环境）。

    python tests/test_steplog.py
    PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 pytest tests/test_steplog.py

  - 开、关记录，短运行的状态逐位相同；
  - 行的约定：state_* 比按步的数组多一行，下标 k 就是 s_k；存下的命令、扁平状态与实际相同；
  - 谓词几何取自 env.step 之后、没有再 forward 的 sim.data，与从末态 forward 重建的不必相同；
  - 接触掩码只算策略步；没录到的量（夹爪累积状态为 None）标为缺失、存 NaN；
  - 不支持的指令（没有区域的谓词）、没开子步记录器时报错。
"""
import json

import numpy as np
import pytest

from cerebel.envs.libero import LiberoGoalScene, instruction_specs, state_digest
from cerebel.envs.libero.steplog import StepLog

K = 1                                                               # "put the bowl on the stove"
ACTS = [np.array([0.3, -0.2, -0.5, 0, 0, 0.1, -1.0]), np.array([0.0, 0.4, 0.2, 0.05, 0, 0, 1.0])] * 3


def run(record):
    spec = instruction_specs()[K]
    sc = LiberoGoalScene(spec["task_id"], substeps=record)
    st = sc.reset(seed=1000)
    log = StepLog(sc, spec["goal"]) if record else None
    digs = [state_digest(st)]
    if log:
        log.start(st)
    for a in ACTS:
        if log:
            log.before(a, a)
        st = sc.step(a)
        ok = sc.check(spec["goal"])
        if log:
            log.after(st, ok)
        digs.append(state_digest(st))
    out = None
    if log:
        log.rows["gripper_action"][2] = None                        # 假装有一步没读到
        out = log.arrays({"tau": None})
        out["end_flat"], out["end_state"] = sc.physics.flat_state(), st
        with pytest.raises(ValueError):
            StepLog(sc, [["turnon", "flat_stove_1"]])
    else:
        with pytest.raises(ValueError):
            StepLog(sc, spec["goal"])
    sc.close()
    return digs, out


def test_steplog():
    off, _ = run(False)
    on, z = run(True)
    assert off == on
    T = len(ACTS)
    for k in ("state_obj_pos", "state_site_pos", "state_eef_pos", "state_gripper_qpos", "flat"):
        assert len(z[k]) == T + 1, k
    for k in ("action_policy", "action_cmd", "goal_pos", "goal_ori", "gripper_action", "pred", "pred_obj_pos", "pred_site_pos", "pred_site_mat", "contact_mask"):
        assert len(z[k]) == T, k
    assert np.array_equal(z["action_cmd"], np.array(ACTS)) and np.array_equal(z["flat"][-1], z["end_flat"]) and z["flat"].shape[1] == 79
    assert np.array_equal(z["state_obj_pos"][-1], z["end_state"]["obj_pos"])
    assert np.isnan(z["gripper_action"][2]).all() and np.isfinite(np.delete(z["gripper_action"], 2, 0)).all()
    assert json.loads(str(z["meta"]))["missing"] == ["gripper_action"]
    table = list(z["contact_bodies"]).index("table")                # 碗一直放在桌上：每个子步都接触
    assert np.all(z["contact_mask"][:, table] == 2 ** 25 - 1) and z["contact_class"][table] == "table"
    assert set(z["fixture_names"]) and z["fixture_pos"].shape == (len(z["fixture_names"]), 3)


if __name__ == "__main__":
    test_steplog()
    print("逐步记录器测试通过")
