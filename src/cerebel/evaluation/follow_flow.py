"""新入口开着"边走边对，每一步重新量"时用的表和数，和怎么装（设计见 docs/gen2/in_flow.md 第 3 节）。默认不装：新入口原来的配置、打字的入口都不动，也没有别的地方用它。

    rig = assemble(kit, scene, 目录, is_done, layer=layer(kit, scene))      # evaluation/entry_rig.py；不给 layer 就是现在的样子
规矩和账在 runtime/follow.py；这里只有五句话的表、手的脾气和几条线。装的时候查，缺一样就抛 WontStart，说清是哪一样。

    python -m cerebel.evaluation.follow_flow       # 从训练用的 48 条示教重算老地方、老高度
"""
import numpy as np

from cerebel.control import LIBERO_OSC_ACTIONS
from cerebel.evaluation.align_design import COOK, JOBS, TOP, Job, mm
from cerebel.evaluation.entry_design import OTHERS
from cerebel.evaluation.entry_rig import PLACES, Waiting, WontStart
from cerebel.evaluation.pickwait_design import CARRIERS
from cerebel.evaluation.redirect_design import BOWL, TEXT
from cerebel.runtime.follow import FRAMES, Follow, Rates, Row

RATES = Rates(reach=0.05, unit=0.27 * 0.05, push=0.4, done=1e-9, keep=0.6, get=0.4, near=0.150, next=0.100, dead=0.001, lift=0.03, grip=0.002, far=0.100, tall=0.020)
SAID = {1: TEXT[1], 2: OTHERS[2], 5: TEXT[5], 7: OTHERS[7], 9: TEXT[9]}      # 哪几句在表里
TABLE = {k: JOBS[k] for k in (1, 2, 7, 9)} | {5: Job(BOWL, TOP, JOBS[2].sites, (mm(-88.23, -0.20), mm(26.66, -255.09)))}      # #1、#2、#7、#9 就是 J 那张表；#5 新加，新入口会问"柜顶"
HIGH = dict(zip((BOWL, "cream_cheese_1", "wine_bottle_1", "plate_1", TOP, COOK), mm(898.2, 908.9, 898.7, 902.3, 1126.5, 905.0)))      # 老高度（米）
HAND = LIBERO_OSC_ACTIONS                                           # 量账用的那只手的控制规格
NEAR_OLD, NEAR_HIGH, DEMOS = 0.01, 0.1, 48                          # 重算和表里差多少以内（毫米）；几条示教


class FollowWaiting(Follow, Waiting):
    """新入口的那层（永远不算空着，看得到还没处理的停和取消），里面多了边走边对。"""


def rows(spec):
    """{整句: 表里那一行}。spec：场景的 StateSpec。"""
    lack = sorted({o for j in TABLE.values() for o in (j.thing, *((j.goal, *j.sites) if j.sites else (j.goal,)))} - {*spec.objects, *spec.sites})
    if lack:
        raise WontStart(f"场景里没有表里要的：{lack}")
    at = lambda j: ("site_pos", tuple(map(spec.sites.index, j.sites))) if j.sites else ("obj_pos", (spec.objects.index(j.goal),))
    return {SAID[k]: Row(spec.objects.index(j.thing), at(j), j.old, (HIGH[j.thing], HIGH[j.goal])) for k, j in TABLE.items()}


def check(kit, scene, table):
    """能不能开。"""
    lack = [name for name, text in (*PLACES.items(), ("拿起碗", CARRIERS["stove"])) if text not in table]
    if lack:
        raise WontStart(f"表里缺：{'、'.join(lack)}")
    if scene.control_spec != HAND or kit.action_spec != HAND:
        raise WontStart(f"手的控制规格和量账时的不一样：场景 {scene.control_spec}，策略 {kit.action_spec}")
    if kit.cfg.n_obs_steps != FRAMES:
        raise WontStart(f"历史是 {kit.cfg.n_obs_steps} 帧，账是照 {FRAMES} 帧写的")


def layer(kit, scene, cls=FollowWaiting):
    """→ 开着的时候外面套的那一层，直接交给 assemble 的 layer。cls：单独套（不是新入口）时用 Follow 的别的子类。"""
    table = rows(scene.state_spec)
    check(kit, scene, table)

    def put_on(inner, **kw):
        core = inner
        while hasattr(core, "inner"):
            core = core.inner
        if core.obs_transform is not None:
            raise WontStart("中间层另有观测变换：没有核过两样一起用")
        return cls(inner, table=table, rates=RATES, **kw)
    return put_on


def again(cfg=None):
    """照 J 的算法从训练用的那 48 条示教重算（第一帧的平均）→ {第几条: [(要抓的、目的地, 水平差几毫米, 高低差几毫米)]}，条数不对就报错。"""
    from cerebel.config import Config
    from cerebel.data.libero_goal import load_segments, split_by_demo
    from cerebel.envs.libero.specs import OBJECTS, SITES
    from cerebel.obs.libero_goal import split_obs
    cfg = cfg or Config()
    segs, texts, _ = load_segments(cfg)
    train, out = split_by_demo(segs, 2, 42)[0], {}
    for k, j in TABLE.items():
        first = [split_obs(s["obs"][:1], cfg) for s in train if texts[s["instr"]] == SAID[k]]
        if len(first) != DEMOS:
            raise ValueError(f"#{k} 有 {len(first)} 条示教，应为 {DEMOS}")
        at = lambda o, first=first: np.array([f["objects"][0, OBJECTS.index(o), :3] if o in OBJECTS else f["sites"][0, SITES.index(o), :3] for f in first], float).mean(0)
        out[k] = [(o, 1000 * float(np.abs(at(o)[:2] - old).max()), 1000 * float(abs(at(o)[2] - HIGH[o]))) for o, old in zip((j.thing, j.goal), j.old)]
    return out


if __name__ == "__main__":
    got = again()
    assert all(a < NEAR_OLD and b < NEAR_HIGH for v in got.values() for _, a, b in v), got
    print("；".join(f"#{k} " + "，".join(f"{o} 差 {a:.4f}、高 {b:.3f} 毫米" for o, a, b in v) for k, v in got.items()))
