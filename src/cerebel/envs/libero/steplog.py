"""逐步记录器（二代 V2.1 补录，eval_libero.py --record_steps，默认关）：每个回合一个 npz。只读仿真，不改变轨迹。

    log = StepLog(scene, goal)                 # scene 要开子步接触记录器：LiberoGoalScene(substeps=True)
    log.start(state)                           # 回合开始（reset 落稳之后）
    每一步：log.before(act, cmd) → scene.step(cmd) → ok = scene.check(goal) → log.after(state, ok)
    log.save(path, meta)

时间：第 t 步从 1 数，与 eval_libero 的 steps 同一计数；s_t = 第 t 步执行后的 State，s_0 = 起点。
行的约定：数组第 i 行（从 0 数）对应第 i+1 步，即执行这一步之前的 State + 这一步的命令 + 这一步 25 个子步的接触。
State 与扁平状态多一行终态，所以 state_*[k] 就是 s_k（长度 T+1）；其余按步的数组长度为 T。

npz 的内容：
  state_<键> [T+1, ...]     State 的全部键（obj_pos、obj_quat、site_pos、fixture_qpos、eef_pos、eef_quat、gripper_qpos）
  flat [T+1, 79]            扁平仿真状态 [time, qpos, qvel]
  action_policy [T, D]      策略原始输出（增量 7 维 / 目标位姿 10 维）
  action_cmd [T, 7]         适配后实际下发的动作（交给 scene.step 的，夹爪在最后一维：> 0 合，< 0 开）
  goal_pos [T, 3]、goal_ori [T, 3, 3]   这一步 set_goal 之后控制器的目标位姿（世界系，grip site）
  gripper_action [T, n]、gripper_action_start [n]   夹爪累积状态 current_action：这一步之后 / 第一步之前（没有时为 NaN，并列入 missing）
  pred [T]                  这一步执行后完成谓词的值
  pred_obj_pos [T, 3]、pred_site_pos [T, 3]、pred_site_mat [T, 3, 3]   谓词读到的几何（比从 s_t 重建的早一个子步，不能假定相同）
  contact_bodies [B]、contact_class [B]   与物体接触过的刚体名（不取根，如 wooden_cabinet_1_cabinet_top）与它的类别（substeps.py 的 CLASSES）
  contact_mask [T, B] uint32   25 位掩码：第 j 位（从 0 数）= 这一步第 j 个子步有接触；同一子步多个接触点只算一次
  fixture_names [F]、fixture_pos [F, 3]、fixture_quat [F, 4]   设施的真实摆放（世界系，wxyz）
  meta                      JSON 字符串：调用方给的回合信息，加 object、site、goal、state_objects、state_sites、missing

接触来自子步接触记录器（substeps.py），只取种类为 step 的策略步；reset 落稳的步不算。
在 env.step 与判谓词之间不能调用 sim.forward()（会让谓词看到更新的几何），所以 after 要在 scene.check 之后调用，它自己也不 forward。
"""
import json

import numpy as np

SUBSTEPS = 25                                                       # 每个策略步的仿真子步数


def contact_masks(arr, obj_class, body_names, n_steps):
    """子步记录（SubstepRecorder.arrays()）→ (刚体编号 [B], 类别名 [B], 掩码 [T, B])。
    obj_class：物体的类别名；只取种类为 step 的策略步；物体自己各刚体之间的接触不算。"""
    from cerebel.envs.libero.substeps import KINDS
    meta = arr["meta"]
    step = meta[:, 2] == KINDS.index("step")
    ids = np.unique(meta[step, 0])
    if len(ids) != n_steps or np.sum(step) != n_steps * SUBSTEPS or (n_steps and ids[-1] - ids[0] != n_steps - 1):
        raise RuntimeError(f"子步记录不完整：{len(ids)} 个策略步、{np.sum(step)} 个子步，应为 {n_steps} 步 × {SUBSTEPS}")
    o = arr["classes"].index(obj_class)
    c, b, sub = arr["contact_class"], arr["contact_body"], arr["contact_sub"]
    hit = step[sub] & ((c[:, 0] == o) != (c[:, 1] == o)) if len(sub) else np.zeros(0, bool)
    c, b, m = c[hit], b[hit], meta[sub[hit]] if len(sub) else meta[:0]
    side = (c[:, 0] == o).astype(int)                               # 另一边在哪一列
    rows = np.arange(len(b))
    other, cls = b[rows, side], c[rows, side]
    bodies = np.unique(other)
    mask = np.zeros((n_steps, len(bodies)), np.uint32)
    if len(bodies):
        np.bitwise_or.at(mask, (m[:, 0] - ids[0], np.searchsorted(bodies, other)), np.uint32(1) << m[:, 1].astype(np.uint32))
    names = [arr["classes"][int(cls[np.flatnonzero(other == x)[0]])] for x in bodies]
    return [body_names(int(x)) for x in bodies], names, mask


class StepLog:
    def __init__(self, scene, goal):
        if scene.substeps is None:
            raise ValueError("逐步记录要开子步接触记录器：LiberoGoalScene(substeps=True)")
        if len(goal) != 1 or len(goal[0]) != 3 or goal[0][1] not in scene.state_spec.objects or goal[0][2] not in scene.state_spec.sites:
            raise ValueError(f"逐步记录只支持“一个物体在一个区域里 / 上”的指令，收到 {goal}")
        self.scene, self.goal, self.obj, self.site = scene, goal, goal[0][1], goal[0][2]
        self.rows = {}

    def _add(self, **kw):
        for k, v in kw.items():
            self.rows.setdefault(k, []).append(v)

    def _state(self, state):
        self._add(flat=self.scene.physics.flat_state(), **{f"state_{k}": np.array(v) for k, v in state.items()})

    def start(self, state):
        self.rows, self.missing = {}, []
        self.grip0 = self.scene.physics.gripper_action()
        self.fixtures = self.scene.fixture_placement()
        self._state(state)

    def before(self, act, cmd):
        self._add(action_policy=np.array(act), action_cmd=np.array(cmd, dtype=np.float64))

    def after(self, state, pred):
        """scene.step 与 scene.check 都做完之后调用。"""
        ph = self.scene.physics
        obj, sp, sm = ph.predicate_geometry(self.obj, self.site)
        ctrl = ph.arm_controller()
        self._add(goal_pos=np.array(ctrl.goal_pos, dtype=np.float64), goal_ori=np.array(ctrl.goal_ori, dtype=np.float64),
                  gripper_action=ph.gripper_action(), pred=bool(pred), pred_obj_pos=obj, pred_site_pos=sp, pred_site_mat=sm)
        self._state(state)

    def arrays(self, meta):
        T = len(self.rows["pred"])
        grips = [self.grip0, *self.rows["gripper_action"]]
        n = next((len(g) for g in grips if g is not None), 1)
        if any(g is None for g in grips):                           # 没录到的标缺失，不填默认值
            self.missing.append("gripper_action")
        grips = np.array([np.full(n, np.nan) if g is None else g for g in grips])
        out = {k: np.array(v) for k, v in self.rows.items() if k != "gripper_action"}
        out.update(gripper_action_start=grips[0], gripper_action=grips[1:])
        bodies, cls, mask = contact_masks(self.scene.substeps.arrays(), self.obj, self.scene.physics.model.body_id2name, T)
        fx = list(self.fixtures)
        out.update(contact_bodies=np.array(bodies, dtype=str), contact_class=np.array(cls, dtype=str), contact_mask=mask,
                   fixture_names=np.array(fx, dtype=str), fixture_pos=np.array([self.fixtures[f][0] for f in fx]),
                   fixture_quat=np.array([self.fixtures[f][1] for f in fx]))
        spec = self.scene.state_spec
        out["meta"] = np.array(json.dumps(dict(meta, object=self.obj, site=self.site, goal=self.goal, n_steps=T, substeps=SUBSTEPS,
                                               state_objects=list(spec.objects), state_sites=list(spec.sites), missing=self.missing),
                                          ensure_ascii=False))
        return out

    def save(self, path, meta):
        np.savez_compressed(path, **self.arrays(meta))
        return path


if __name__ == "__main__":                                          # 自检：合成的子步记录 → 掩码（不需要 LIBERO）
    meta = [(0, j, 0) for j in range(25)] + [(t, j, 1) for t in (1, 2) for j in range(25)]
    arr = {"meta": np.array(meta), "classes": ("finger_l", "bowl", "table"),
           # 落稳的一条（不算）；第 1 步子步 0、24 左指（子步 0 两个接触点）；第 2 步子步 3 桌面；第 2 步碗自己两个刚体（不算）
           "contact_sub": np.array([5, 25, 25, 49, 53, 54]), "contact_body": np.array([[7, 1], [1, 5], [5, 1], [5, 1], [1, 9], [1, 2]]),
           "contact_class": np.array([[2, 1], [1, 0], [0, 1], [0, 1], [1, 2], [1, 1]])}
    b, c, m = contact_masks(arr, "bowl", str, 2)
    assert (b, c) == (["5", "9"], ["finger_l", "table"]) and m.tolist() == [[1 | 1 << 24, 0], [0, 1 << 3]], (b, c, m)
    print("逐步记录器自检通过：掩码只算策略步、同一子步多个接触点算一次、物体自身接触不算")
