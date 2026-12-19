"""设施摆放：LIBERO 每次 reset 都在小区域内随机放置柜子、炉灶、酒架；示教录制时的位置只记在 model_file（MuJoCo XML）里。"""
import re

import numpy as np


def fixture_placement_from_xml(model_xml, root_bodies):
    """从示教保存的 model_file（MuJoCo XML）里读出设施根刚体的位姿 → {根刚体名: (pos[3], quat[4] wxyz)}。

    LIBERO 每次 env.reset() 都会在 BDDL 给定的小区域内（约 ±1 厘米）重新随机放置柜子、炉灶、酒架，
    而 states（qpos/qvel）不包含设施位置；示教录制时的实际位置只记录在 model_file 里。
    """
    xml = model_xml.decode() if isinstance(model_xml, bytes) else model_xml
    out = {}
    for name in root_bodies:
        tag = re.search(rf'<body\b[^>]*\bname="{re.escape(name)}"[^>]*>', xml)
        if tag is None:
            continue
        attr = lambda a, default: np.array((re.search(rf'\b{a}="([^"]+)"', tag.group(0)) or [None, default])[1].split(), float)
        out[name] = (attr("pos", "0 0 0"), attr("quat", "1 0 0 0"))   # MuJoCo 省略单位四元数（1 0 0 0）
    return out


def fixture_root_bodies(env):
    """设施的根刚体名（LIBERO reset 时改的就是它们的 model.body_pos / body_quat）。env 是 OffScreenRenderEnv。"""
    return [f.root_body for f in env.env.fixtures_dict.values()]


def demo_fixture_placement(env, model_file):
    """一条示教录制时的设施位姿（从它的 model_file 读出），缺任何一个设施都报错。"""
    roots = fixture_root_bodies(env)
    fixtures = fixture_placement_from_xml(model_file, roots)
    missing = set(roots) - set(fixtures)
    assert not missing, f"model_file 里找不到这些设施：{missing}"
    return fixtures


def apply_fixture_placement(env, fixtures):
    """把设施放到给定位姿（与 LIBERO _reset_internal 放置设施的方式相同：直接改 model.body_pos / body_quat）。

    之后再 set_init_state 设置示教的 states，标记点位置、谓词判断就和录制时一致。
    """
    m = env.env.sim.model
    for body, (pos, quat) in fixtures.items():
        m.body_pos[m.body_name2id(body)] = pos
        m.body_quat[m.body_name2id(body)] = quat
    env.env.sim.forward()
