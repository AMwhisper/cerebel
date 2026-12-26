"""小闭环"放碗后换指令"在真场景上的接线（需要 LIBERO，不用训练好的策略）。

    python tests/test_handoff_scene.py
    PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 pytest tests/test_handoff_scene.py

碗一开始就摆在炉子上，假策略只张开夹爪不动：第一段的谓词一直为真，很快报完成 → 换指令 → 真的移位 → 第二段走满步数上限结束。
  - 逐步记录与运行时给的数自己对得上（handoff_stats.self_check：报出步、done_hold、移位的步和相、距离、谓词）；
  - 关掉记录器再跑，State 和命令逐位相同；同一种子重跑，整个记录逐位相同；
  - 三支的公共前缀逐位相同；交接瞬间的接触、碗的位置能读出来。
"""
import json

import numpy as np
import torch

from cerebel.config import REGIONS_PATH, Config
from cerebel.control import LIBERO_OSC_ACTIONS
from cerebel.envs.libero import LiberoGoalScene, instruction_specs
from cerebel.evaluation import handoff as run
from cerebel.evaluation import handoff_design as hd
from cerebel.evaluation import handoff_stats as hs

STEPS = 20                                                          # 每段的步数上限（真实的批次是 300）


class StillPolicy:
    def predict_action(self, obs, generator=None):
        a = 0.02 * torch.randn((1, 8, 7), generator=generator)      # 动一点点：第二段的随机流不同，轨迹就会不同
        a[..., -1] = -1
        return {"action": a}


def test_real_scene():
    specs = instruction_specs()
    assert all(tuple(specs[k]["text"] for k in hd.INDEX[c]) == hd.CHAINS[c] for c in hd.CHAINS)
    goals = {s["text"]: s["goal"] for s in specs}
    regions = json.loads(REGIONS_PATH.read_text())["instructions"]
    kit = run.Kit(StillPolicy(), Config(), lambda t: torch.zeros(512), None, goals, regions, LIBERO_OSC_ACTIONS)
    goal1, sid = goals[hd.CHAINS["S"][0]], specs[1]["task_id"]
    keep, hs.MAX_STEPS = hs.MAX_STEPS, STEPS
    out, init = {}, None
    try:
        for record in (True, False):
            sc = LiberoGoalScene(sid, substeps=record)
            if init is None:                                        # 手先离开起始区域（不然不会移位），碗挪到炉子上方一点，落稳，取扁平状态作起点
                sc.reset(seed=7)
                for _ in range(12):
                    st = sc.step(np.array([0.3, 0.5, -0.3, 0, 0, 0.1, -1.0]))
                bowl, cook = st["obj_pos"][0], st["site_pos"][sc.state_spec.sites.index(goal1[0][2])]
                sc.physics.translate_object(goal1[0][1], cook - bowl + np.array([0, 0, 0.03]))
                sc.hold(20)
                assert sc.check(goal1)
                init = sc.physics.flat_state()
            for name, arm, offset in ((("p10", "p10", hd.SEED2), ("again", "p10", hd.SEED2), ("p20", "p20", hd.SEED2), ("b", "b", hd.SEED2), ("noise", "p10", hd.SEED2_NOISE))
                                      if record else (("off", "p10", hd.SEED2),)):
                log = run.ChainLog(sc, goal1) if record else run.PlainLog()
                r = run.run_chain(sc, kit, "S", arm, 7, init, log=log, seed2_offset=offset, max_instr_steps=STEPS)
                z = log.arrays(dict(r, offset=offset, seconds=0.0, episode=0, start=0))
                z["meta"] = json.loads(str(z["meta"]))
                out[name] = z
            sc.close()
        for name in ("p10", "p20", "b", "noise"):
            assert hs.self_check(out[name], regions) == [], (name, hs.self_check(out[name], regions))
    finally:
        hs.MAX_STEPS = keep
    r = {k: z["meta"]["r"] for k, z in out.items()}
    assert (r["p10"], r["p20"], r["b"]) == (10, 20, 15) and out["p10"]["meta"]["finish"] == "timeout" and out["p10"]["meta"]["end_pred"][1] is False
    m = hs.mechanism(out["p10"])
    assert m["contact0"] == "无" and m["first_phase"] in hd.PHASES and m["repo_steps"] > 0 and m["slide"] < 0.01 and m["end"] == {"pred": True, "inside": True, "support": True}
    diff = lambda a, b: hs.trajectory_diff(out[a], out[b])
    assert diff("p10", "again") == [] and hs.prefix_diff(out["p10"], out["again"], out["p10"]["meta"]["steps"], hs.CHAIN_KEYS) == []
    assert diff("off", "p10") == [] and "pred" not in out["off"]
    for a, b in (("p10", "p20"), ("p10", "b"), ("p20", "b")):
        k = min(r[a], r[b])
        assert hs.prefix_diff(out[a], out[b], k, hs.CHAIN_KEYS) == [] and hs.prefix_diff(out[a], out[b], k + 1, hs.CHAIN_KEYS) != []
    n = r["p10"] + m["repo_steps"]                                  # 只换第二段噪声：到移位结束都一样，之后不同
    assert hs.prefix_diff(out["p10"], out["noise"], n, hs.CHAIN_KEYS) == [] and "action_policy" in hs.prefix_diff(out["p10"], out["noise"], n + 1)
    p2 = lambda k: out[k]["action_policy"][r[k] + hs.mechanism(out[k])["repo_steps"]:][:STEPS]
    assert np.array_equal(p2("p10"), p2("p20")) and np.array_equal(p2("p10"), p2("b"))      # 三支第二段的噪声序列相同（这个假策略的动作就是噪声）
    bad = {**out["p10"], "meta": dict(out["p10"]["meta"], r=11)}
    assert hs.self_check(bad, regions)                              # 数对不上就会被发现


if __name__ == "__main__":
    test_real_scene()
    print("通过 test_real_scene")
