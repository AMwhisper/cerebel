"""新入口 · 乙的重放（docs/gen2/new_entry.md 第 11 节第 1、2 条）：同一张时刻表，走新入口的装配（entry_rig）和传话（upper/relay）。场景由调用方给，本模块不载入 LIBERO。

    replay(scene, kit, 教过的目录, 时刻表, init, seed, log)
别的话在那一步的 on_tick 里说；停、取消在那一步结清以后说；旧记录在第几步结束，就在那一步说"退出"。
"""
from cerebel.evaluation.entry import Wide
from cerebel.evaluation.entry_rig import assemble, drive
from cerebel.upper.relay import Relay


class Timed(Relay):
    """按时刻表说话。when：{第几步: 话}，在那一步的 on_tick 里说。"""

    def __init__(self, words, when, **kw):
        super().__init__(words, **kw)
        self.when = when

    def on_tick(self, step):
        for x in self.when.get(step, ()):
            self.answer(*x) if isinstance(x, tuple) else self.say(x)
        return super().on_tick(step)


def replay(scene, kit, root, t, init, seed, log=None, limit=None):
    """→ 可以写进 JSON 的结果。t：entry_b_design.times 的时刻表。"""
    state = scene.reset(init, seed=seed)
    rig = assemble(kit, scene, root, lambda s: scene.check(kit.goals[s]), middle=Wide)
    relay = Timed(rig.words, {**{int(k): [v] for k, v in t["when"].items()}, t["end"]: ["退出"]})
    relay.say(t["first"])                                           # 还没开始：排着，一开始就说
    out = drive(rig, relay, scene, state, seed, log=log, late={int(k): [v] for k, v in t["late"].items()}, max_steps=limit or 1000 - scene.settle_steps)
    strip = lambda xs: [{k: v for k, v in x.items() if k != "t"} for x in xs]      # 几点几分每次不同，不记
    return dict(out, f=rig.core.f, z0=rig.core.z0, told=strip(relay.told), heard=strip(relay.heard), n_obs_steps=kit.cfg.n_obs_steps, n_action_steps=kit.cfg.n_action_steps)


if __name__ == "__main__":
    from cerebel.evaluation import entry_b_synth
    entry_b_synth.main()
