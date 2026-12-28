"""看偏（K）的接线：对准（J）的实验用子类（设计见 docs/gen2/blur.md 第 3 节和登记）。J 的文件、runtime/ 和现在的入口、流程都不动，没有别的地方用它。场景由调用方给，本模块不载入 LIBERO。

    r, full = run(scene, kit, task, text, goals, init, fixtures, log)      # 同 align.run，结果另加 bias（七样各偏多少）、looks（每次量偏差时真的在哪、看到的在哪）

Blur   策略和对准看到的是同一份，就像同一个跟踪器报的：真的一帧里，四样东西、七个标记点的水平位置各加上自己那样的向量，别的一个数都不改，真的一帧也不改
  改变行为的只有两处，都是先把真的一帧换成看偏的一份，再照 J 的办：measure 量偏差，dress 拼给模型
  只比 Align 多收一样：七样各偏多少。不收挪动向量、场景挪没挪、J 的记录、哪一档
  拿起来、升多高、掉没掉回去、手在哪，都照真的
"""
import numpy as np

from cerebel.envs.libero.specs import OBJECTS, SITES
from cerebel.evaluation import align as al
from cerebel.evaluation import blur_design as bd
from cerebel.evaluation.align_design import THING

OWNER = [i - 4 for i in bd.owners(SITES)]                           # 每个标记点归哪件设施
if tuple(OBJECTS) != bd.SEVEN[:4]:
    raise ValueError(f"四样东西的次序变了：{OBJECTS}")


class Blur(al.Align):
    def __init__(self, inner, *, bias, **kw):
        """bias：七样各偏多少 [7][2]，米；次序照 blur_design.SEVEN。"""
        super().__init__(inner, **kw)
        self.bias, self.looks = np.array(bias, float), []
        if self.bias.shape != (7, 2) or not np.isfinite(self.bias).all():
            raise ValueError("看偏要七样、每样两个数")

    def seen(self, f):
        """真的一帧 → 看到的一帧。"""
        o, s = f["obj_pos"].copy(), f["site_pos"].copy()
        o[:, :2] += self.bias[:4]
        s[:, :2] += self.bias[4:][OWNER]
        return dict(f, obj_pos=o, site_pos=s)

    def measure(self, which, state):
        s, (key, rows) = self.seen(state), ("obj_pos", [self.thing]) if which == THING else self.goal
        self.looks.append({"which": which, "step": self.step, "real": state[key][rows[0]].tolist(), "seen": s[key][rows[0]].tolist()})      # 只记不改
        return super().measure(which, s)

    def dress(self, f):
        return super().dress(self.seen(f))


def run(scene, kit, task, text, goals, init, fixtures=None, log=None, cls=Blur):
    """照 align.run 走一条基本指令，做法只用"对准"；看偏多少照清单里这一项。"""
    spec, bias, made = scene.state_spec, bd.vectors(task["instr"], task["episode"], task["blur"], task["mm"]), []
    if list(spec.objects) != list(OBJECTS) or list(spec.sites) != list(SITES) or task["way"] != al.ALIGN:
        raise ValueError("东西、标记点的次序变了，或者做法不是对准")

    def make(*a, **kw):
        made.append(cls(*a, bias=bias, **kw))
        return made[-1]
    r, full = al.run(scene, kit, task, text, goals, init, fixtures, log, make)
    return dict(r, bias=bias, looks=made[0].looks), full


if __name__ == "__main__":
    from cerebel.evaluation import blur_synth
    blur_synth.main()
