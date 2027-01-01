"""碗也靠看第二版（Y2）的接线：就是 Y 的 pair_run.py 另载一份，清单、方向表、存整张彩色的编号换成第二版的。两个开关在 Y 那几份代码里，默认关着，这里照清单打开：规则乙看清单那一项的 near，打分看 eye(…, whole=True)。

    from cerebel.evaluation.pair2_run import R      # 和 pair_run 一样用：R.Rig()、R.run(rig, kit, specs, t)、R.replay(…)
"""
from cerebel.evaluation import pair_run as yr
from cerebel.evaluation.pair2_design import Y2
from cerebel.evaluation.pair2_own import own

R = own(yr, yd=Y2)


if __name__ == "__main__":
    import numpy as np
    at = lambda x: {"obj_pos": np.array([[x, 0, 1.0], [0, 0, 1.0]])}
    for Rule, want in ((yr.se.Rule, 20), (R.Near, 22)):             # 第 5 步起在盘子上；第 17～19 步没看清，留着旧位置，数照样数满；第 20 步看清了，已经在 5 厘米外；第 22 步又回来
        rule = Rule(0, 1)
        rule.begin(at(1.0))
        say = [n for n in range(1, 30) if rule.push(at(0.0 if 5 <= n < 20 or n >= 22 else 0.05), -1.0, True, not 17 <= n < 20 and n >= 17)]
        assert say[0] == want and len(rule.rows) == 30, (Rule, say)
    assert R.yd is Y2 and yr.yd is not Y2 and R.Near is not yr.Near
    print("规则乙多的那一样：照 Y 第 20 步就报，第二版等碗自己回到区域里，第 22 步才报，数没有清零；自检通过")
