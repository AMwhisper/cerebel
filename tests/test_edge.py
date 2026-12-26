"""「拿起、停住」流程里两处边角（docs/gen2/retreat.md"修两处边角"一节）：没退开以后锁住；旧任务的"停满了"不算新任务的进度。
合成检查全过，每种在改之前的代码上都查得出；锁住的核对查得出故意弄错的一处；默认关着时不会锁。不需要 LIBERO。"""
import copy
import subprocess
from pathlib import Path

import numpy as np
import pytest

from cerebel.evaluation import adopt_design as ad
from cerebel.evaluation import edge_synth as syn
from cerebel.evaluation import pickwait_design as pd
from cerebel.evaluation import retreat as rr
from cerebel.evaluation.adopt_synth import BASIC, PLATE, Drive, S

ROOT = Path(__file__).resolve().parents[1]
old_code = pytest.mark.skipif(any(subprocess.run(["git", "-C", str(ROOT), "cat-file", "-e", c + "^{commit}"], capture_output=True).returncode for c in (ad.BEFORE, syn.BEFORE)), reason="这份克隆里没有改之前的提交")


@pytest.fixture(scope="module")
def mem(tmp_path_factory):
    return syn.teach(tmp_path_factory.mktemp("sys"))


@old_code
@pytest.mark.parametrize("part, n", [(syn.lock_items, 5), (syn.ready_items, 4)])
def test_synthetic_checks(mem, part, n):
    res = part(mem)
    assert len(res) == n and not [(a, t) for a, ok, t in res if not ok]


def test_lock_check_catches_each_single_fault():
    says = [(syn.STOPPED + 5, PLATE)]
    x = Drive({**BASIC, **dict(says)}, lid=syn.LOW_LID, until=240)
    assert syn.lock_faults(x, says) == []

    def broken(change):
        y = copy.copy(x)
        y.events, y.now, y.p, y.cmds, y.calls = copy.deepcopy(x.events), copy.deepcopy(x.now), [q.copy() for q in x.p], x.cmds.copy(), list(x.calls)
        change(y)
        return syn.lock_faults(y, says)
    faults = (lambda y: y.events.pop(), lambda y: y.events[-1].info.update(why="unsure"), lambda y: y.events[-1].info.update(dropped=pd.STOVE), lambda y: y.events[-1].info.update(rise=0.05), lambda y: y.now[230].update(phase=1), lambda y: y.now[230].update(hold=0), lambda y: y.now[230].update(hold=1),
              lambda y: y.now[230].update(sampled=True), lambda y: y.calls.append(230), lambda y: y.p[235].__iadd__(1e-6), lambda y: y.cmds[235].__iadd__(1e-6), lambda y: y.now[230].update(lift=1))
    assert not [i for i, f in enumerate(faults) if not broken(f)]


def test_only_the_adopted_switch_can_lock():
    """关着时不会锁；E 的中间层自己的"没退开"不走这里，名字也不重。"""
    x = Drive(BASIC, lid=(S, lambda t: 0.0), lift_off=None, until=240)
    assert not x.inner.locked and x.first_move == S + 1
    made = set(rr.RetreatMiddle.__init__.__code__.co_names) | set(rr.RetreatMiddle.reset.__code__.co_names) | set(vars(rr.RetreatMiddle))
    assert not {"locked", "back"} & made and np.isfinite(x.cmds).all()
