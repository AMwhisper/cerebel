"""拿着、脱手、掉落、放稳的标签（cerebel.evaluation.place_labels）：手算的小例子，只用 numpy。

    python tests/test_place_labels.py
    PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 pytest tests/test_place_labels.py

合成的回合：默认每步没有接触、命令为合（+1）、碗高 1.0 米不动、谓词为假；各例子只改要看的那几步。步号从 1 数。
"""
import numpy as np

from cerebel.evaluation import place_labels as pl

FULL = 2 ** 25 - 1                                                  # 25 个子步都有接触
BODIES = [("gripper0_finger_joint1_tip", "finger_l"), ("gripper0_finger_joint2_tip", "finger_r"), ("gripper0_right_gripper", "palm"),
          ("wooden_cabinet_1_cabinet_top", "wooden_cabinet_1"), ("wooden_cabinet_1_cabinet_middle", "wooden_cabinet_1"),
          ("table", "table"), ("flat_stove_1_burner", "flat_stove_1")]
L, R, PALM, TOP, MIDDLE, TABLE, STOVE = range(7)
SITES = ["wooden_cabinet_1_top_region", "flat_stove_1_cook_region"]


def bits(a, b):
    """子步 a … b−1 有接触的掩码。"""
    return sum(1 << j for j in range(a, b))


def episode(T, site=SITES[0], tau=None):
    return {"state_obj_pos": np.tile([0.0, 0.0, 1.0], (T + 1, 1, 1)), "state_site_pos": np.zeros((T + 1, 2, 3)),
            "state_eef_pos": np.tile([0.0, 0.0, 1.1], (T + 1, 1)), "state_gripper_qpos": np.tile([0.004, -0.004], (T + 1, 1)), "action_cmd": np.ones((T, 7)), "pred": np.zeros(T, bool),
            "contact_bodies": np.array([b for b, _ in BODIES]), "contact_class": np.array([c for _, c in BODIES]),
            "contact_mask": np.zeros((T, len(BODIES)), np.uint32),
            "meta": {"object": "bowl", "site": site, "state_objects": ["bowl"], "state_sites": SITES, "tau": tau}}


def hold(e, a, b):
    """第 a … b 步拿着。"""
    e["contact_mask"][a - 1:b, [L, R]] = FULL


def grip(e, t, v):
    e["action_cmd"][t - 1, -1] = v


def height(e, a, z):
    """s_a 起碗高为 z。"""
    e["state_obj_pos"][a:, 0, 2] = z


def one(e):
    segs = pl.hold_segments(e)
    assert len(segs) == 1, segs
    return segs[0]


def test_close_open_then_release():                                 # 先合、再开、然后脱手：第 3~12 步拿着，第 11 步开，第 13 步脱手
    e = episode(40)
    hold(e, 3, 12)
    grip(e, 11, -1)
    s = one(e)
    assert (s["t0"], s["u"], s["n"], s["release"], s["open_and_zero"], s["event"]) == (3, 13, 10, "open", False, False)
    assert s["lead"] == 13 - 3 - 5
    e = episode(40)                                                 # 开命令在第 8 步：比脱手步早 5 步，不在 9~13 的窗口里
    hold(e, 3, 12)
    grip(e, 8, -1)
    assert one(e)["release"] == "close"
    grip(e, 9, -1)                                                  # 早 4 步：在窗口里
    assert one(e)["release"] == "open"


def test_closed_release_drop_or_not():                              # 全合脱手：掉 2.1 厘米算掉落，掉 1.9 厘米不算
    for dz, want in ((0.021, True), (0.019, False)):
        e = episode(40)
        hold(e, 3, 12)
        height(e, 15, 1.0 - dz)
        s = one(e)
        assert (s["release"], s["drop"], s["event"]) == ("close", want, want)
    e = episode(40)                                                 # 参照是脱手前一步的高度 z(s_12)，不是最高点
    hold(e, 3, 12)
    height(e, 8, 0.985)
    height(e, 14, 0.970)
    assert one(e)["drop"] is False
    e = episode(40)                                                 # 第 u+10 步才掉算，第 u+11 步不算
    hold(e, 3, 12)
    height(e, 23, 0.9)
    assert one(e)["drop"] is True
    e = episode(40)
    hold(e, 3, 12)
    height(e, 24, 0.9)
    assert one(e)["drop"] is False


def test_zero_commands():                                           # 窗口里只有零命令；开和零都有归"开"，另加交叉标志
    e = episode(40)
    hold(e, 3, 12)
    grip(e, 12, 0)
    s = one(e)
    assert (s["release"], s["open_and_zero"], s["event"]) == ("zero", False, False)
    grip(e, 13, -1)
    s = one(e)
    assert (s["release"], s["open_and_zero"]) == ("open", True)


def test_still_holding_at_end():                                    # 记录结束时还拿着：是否脱手未知，事件未知，不进误报的分母
    e = episode(20)
    hold(e, 3, 20)
    s = one(e)
    assert (s["u"], s["n"], s["release"], s["drop"], s["lead"], s["event"]) == (None, 18, None, None, None, None)
    c = pl.alarm_counts([s], 0.001)
    assert (c["events"], c["known_not"], c["unknown"], c["false_alarms"]) == (0, 0, 1, 0)


def test_release_near_end():                                        # 脱手后不足 10 步：脱手照记，掉落未知；已经掉了的仍是未知，另标出来
    for z, early in ((1.0, False), (0.9, True)):
        e = episode(20)
        hold(e, 3, 11)                                              # u = 12，要看到 s_22，只有 s_20
        height(e, 14, z)
        s = one(e)
        assert (s["u"], s["release"], s["drop"], s["drop_seen_early"], s["event"]) == (12, "close", None, early, None)
    e = episode(22)                                                 # 恰好够 10 步
    hold(e, 3, 11)
    assert one(e)["drop"] is False


def test_hold_needs_simultaneous_contact():                         # 左右指各 20 个子步，同时只有 15 个：不算拿着；同时 20 个才算
    e = episode(20)
    e["contact_mask"][4, L], e["contact_mask"][4, R] = bits(0, 20), bits(5, 25)
    assert pl.contact_series(e, SITES[0])["both"][4] == 15 and pl.hold_segments(e) == []
    e["contact_mask"][4, L], e["contact_mask"][4, R] = bits(0, 20), bits(0, 20)
    assert one(e)["t0"] == 5
    e["contact_mask"][4, R] = bits(0, 19)
    assert pl.hold_segments(e) == []


def test_other_body_one_substep():                                  # 别的刚体只碰 1 个子步：这一步不算拿着；手掌碰着不影响
    for b, n in ((TABLE, 0), (TOP, 0), (PALM, 1)):
        e = episode(20)
        hold(e, 5, 5)
        e["contact_mask"][4, b] = 1 << 7
        assert len(pl.hold_segments(e)) == n
    e = episode(40)                                                 # 段中间碰一下别的刚体不结束持物段；脱手窗口里碰过什么另记
    hold(e, 3, 12)
    e["contact_mask"][10, TOP] = 1 << 3 | 1 << 24
    s = one(e)
    assert (s["t0"], s["u"]) == (3, 13) and s["touched"] == [[11, "wooden_cabinet_1_cabinet_top", [3, 24]]]


def test_release_needs_whole_step():                                # 只剩一个子步还碰着（手指或手掌）就不算脱手；之后可以有第二段
    e = episode(40)
    hold(e, 3, 8)
    e["contact_mask"][8, PALM] = 1 << 24
    hold(e, 20, 22)
    a, b = pl.hold_segments(e)
    assert (a["t0"], a["u"], b["t0"], b["u"]) == (3, 10, 20, 23)


def settle_episode(T=70, tau=5, site=SITES[0], support=TOP, start=8):
    """谓词从 tau 起为真；第 start−1 步还有手碰着，之后只碰着支撑。"""
    e = episode(T, site, tau)
    e["pred"][tau - 1:] = True
    e["contact_mask"][:, support] = FULL
    e["contact_mask"][:start - 1, L] = 1
    return e


def test_settled_boundary():                                        # 放稳的 1 毫米边界：0.99 毫米算，1.01 毫米不算；相对目标（标记点一起动不算动）
    for d, want in ((0.00099, 1), (0.00101, 0)):
        e = settle_episode()
        e["state_obj_pos"][18:, 0, 0] += d                          # 第 8 步的窗口是 s_8 … s_18
        s = pl.settled(e)
        assert s[7 - 1] == 0 and s[8 - 1] == want and s[18 - 1] == 1
    e = settle_episode()
    e["state_obj_pos"][12:, 0, 1] += 0.01
    e["state_site_pos"][12:, 0, 1] += 0.01
    assert pl.settled(e)[8 - 1] == 1
    s = pl.settled(e)
    assert s[60 - 1] == 1 and np.all(s[60:] == -1)                  # 后面不足 10 步：未知


def test_settled_needs_every_step():                                # 窗口最后一步没有支撑 / 谓词为假 / 手碰一个子步：都不算
    for f in (lambda e: e["contact_mask"].__setitem__((17, TOP), 0), lambda e: e["pred"].__setitem__(17, False),
              lambda e: e["contact_mask"].__setitem__((17, PALM), 1)):
        e = settle_episode()
        f(e)
        s = pl.settled(e)
        assert s[8 - 1] == 0 and s[18 - 1] == 0 and s[19 - 1] == 1
    e = settle_episode()                                            # 碰的是中层抽屉，不是目标支撑
    e["contact_mask"][:, TOP], e["contact_mask"][:, MIDDLE] = 0, FULL
    assert not np.any(pl.settled(e) == 1)
    assert pl.settled(settle_episode(site=SITES[1], support=STOVE))[8 - 1] == 1       # #1：炉子的任一刚体


def test_settle_summary_and_lost():
    r = pl.settle_summary(settle_episode())
    assert (r["at_tau"], r["by_main"], r["at_main"], r["first"], r["lost"]) == (False, True, True, 8, False)
    assert r["curve"][:4] == [0, 0, 0, 1] and len(r["curve"]) == 51
    e = settle_episode()                                            # 放稳后又失稳：第 30 步被碰了一下；τ+40 时又稳了
    e["contact_mask"][29, R] = 1
    r = pl.settle_summary(e)
    assert (r["first"], r["at_main"], r["lost"], r["lost_step"], r["lost_why"], r["resettled"]) == (8, True, True, 30, ["hand"], True)
    e = settle_episode()                                            # 慢慢漂：每个窗口都不到 1 毫米，累计超过
    e["state_obj_pos"][:, 0, 0] += np.arange(71) * 0.00005
    r = pl.settle_summary(e)
    assert r["first"] == 8 and r["at_main"] and r["lost"] and r["lost_step"] in (28, 29) and r["lost_why"] == ["shift"]
    e = settle_episode(T=20)                                        # 记录太短：没看到的是未知，不是"没有"
    e["contact_mask"][:, R] = 1
    r = pl.settle_summary(e)
    assert (r["at_tau"], r["by_main"], r["at_main"], r["lost"]) == (False, None, None, None)
    assert pl.settle_summary(episode(20)) is None                   # 没有 τ


def test_lost_unseen_boundary():                                    # τ = 5：看到 τ+49 = 54。首次放稳在 τ+38 = 43 还能看 1 步，τ+39 = 44 看不到
    r = pl.settle_summary(settle_episode(start=43))
    assert (r["first"], r["lost"], r["lost_step"]) == (43, False, None)
    e = settle_episode(start=43)
    e["pred"][54 - 1] = False                                       # 第 54 步失稳：看得到
    r = pl.settle_summary(e)
    assert (r["first"], r["lost"], r["lost_step"], r["resettled"]) == (43, True, 54, False)
    for start in (43, 44):                                          # 第 55 步（τ+50）才失稳：不算；首次放稳在 44 的记看不到
        e = settle_episode(start=start)
        e["pred"][55 - 1] = False
        r = pl.settle_summary(e)
        assert (r["first"], r["lost"]) == (start, False if start == 43 else pl.UNSEEN)
    r = pl.settle_summary(settle_episode(start=44))
    assert (r["first"], r["by_main"], r["lost"], r["lost_step"], r["lost_why"]) == (44, True, pl.UNSEEN, None, None)
    e = settle_episode()                                            # 从没放稳过：None，与"看不到"区分开
    e["contact_mask"][:, PALM] = 1
    r = pl.settle_summary(e)
    assert (r["first"], r["by_main"], r["lost"], r["resettled"]) == (None, False, None, False)


def test_lost_causes():                                             # 四种原因各一个；同一步有几条就都记
    def cause(f):
        e = settle_episode()
        f(e)
        r = pl.settle_summary(e)
        assert r["first"] == 8 and r["lost"] is True
        return r["lost_step"], r["lost_why"]
    assert cause(lambda e: e["pred"].__setitem__(25 - 1, False)) == (25, ["pred"])
    assert cause(lambda e: e["contact_mask"].__setitem__((26 - 1, PALM), 1 << 24)) == (26, ["hand"])
    assert cause(lambda e: e["contact_mask"].__setitem__((27 - 1, TOP), 0)) == (27, ["support"])
    assert cause(lambda e: e["state_obj_pos"].__setitem__((slice(28, None), 0, 0), 0.002)) == (28, ["shift"])

    def both(e):
        e["pred"][30 - 1:] = False
        e["contact_mask"][30 - 1:, TOP] = 0
        e["state_obj_pos"][31:, 0, 2] -= 0.1
    assert cause(both) == (30, ["pred", "support"])


def test_short_segment_is_a_miss():                                 # 持物段 4 步就全合脱手并掉落：打不了分，但算进漏报
    e = episode(40)
    hold(e, 3, 6)
    height(e, 9, 0.9)
    s = one(e)
    assert (s["n"], s["width"], s["event"]) == (4, None, True)
    c = pl.alarm_counts([s], 0.001)
    assert (c["events"], c["hit"], c["missed"], c["missed_short"]) == (1, 0, 1, 1) and pl.auc([s]) is None
    hold(e, 3, 7)                                                   # 恰好 5 步：能打分，提前 0 步
    s = one(e)
    assert (s["n"], s["lead"]) == (5, 0) and abs(s["width"] - 0.008) < 1e-12


def test_width_and_alarm():                                         # 拿起开度 = 头 5 步执行后（s_3 … s_7）的中位数
    e = episode(40)
    hold(e, 3, 14)
    e["state_gripper_qpos"][3:8, 0] = [0.05, 0.007, 0.007, 0.007, 0.05]
    height(e, 16, 0.9)
    s = one(e)
    assert abs(s["width"] - 0.011) < 1e-12 and s["lead"] == 7 and s["event"]
    q = dict(s, event=False, width=0.009)
    c = pl.alarm_counts([s, q], 0.010)
    assert (c["hit"], c["false_alarms"], c["known_not"], c["leads"]) == (1, 0, 1, [7])
    assert pl.auc([s, q]) == 1.0 and pl.auc([s, dict(q, width=s["width"])]) == 0.5


def test_supplement_a_slip_in_hand():                              # 手里先滑下去再脱手：原定义不算，补充甲算；手在上升
    e = episode(40)
    hold(e, 3, 12)                                                  # u = 13，最高点在 s_2 … s_12 里找
    e["state_obj_pos"][9:, 0, 2] = 1.03
    for k, z in ((10, 1.02), (11, 1.01), (12, 1.005)):
        e["state_obj_pos"][k, 0, 2] = z
    height(e, 13, 1.0)
    e["state_eef_pos"][:, 2] += 0.005 * np.arange(41)
    s = one(e)
    assert (s["release"], s["drop"], s["event"], s["drop_a"], s["event_a"], s["peak"]) == ("close", False, False, True, True, 9)
    assert abs(s["bowl_fell"] - 0.025) < 1e-12 and abs(s["hand_fell"] + 0.015) < 1e-12
    c, a = pl.alarm_counts([s], 0.001), pl.alarm_counts([s], 0.001, "event_a")
    assert (c["events"], c["false_alarms"], a["events"], a["false_alarms"], a["hit"]) == (0, 1, 1, 0, 1)
    grip(e, 12, -1)                                                 # 有开命令：补充甲不算，也不记最高点
    s = one(e)
    assert (s["event"], s["event_a"]) == (False, False) and "peak" not in s


def test_supplement_a_lowered_by_hand():                            # 手带着碗放低 3 厘米后全合脱手：补充甲算，看得出手也降了
    e = episode(40)
    hold(e, 3, 12)
    for k in range(7, 41):
        d = 0.006 * min(k - 6, 5)
        e["state_obj_pos"][k, 0, 2], e["state_eef_pos"][k, 2] = 1.0 - d, 1.1 - d
    s = one(e)
    assert (s["drop"], s["event_a"]) == (False, True) and abs(s["bowl_fell"] - 0.03) < 1e-12 and abs(s["hand_fell"] - 0.03) < 1e-12


def test_supplement_a_window():                                     # 最高点只看 max(t0−1, u−11) … u−1；后面不足 10 步仍是未知
    for k, want in ((8, False), (9, True)):                         # u = 20：窗口从 s_9 起
        e = episode(40)
        hold(e, 3, 19)
        e["state_obj_pos"][k, 0, 2] = 1.03
        assert one(e)["drop_a"] is want, k
    for k, want in ((3, False), (4, True)):                         # t0 = 5、u = 10：窗口从 s_4 起，不到拿起之前去找
        e = episode(40)
        hold(e, 5, 9)
        e["state_obj_pos"][k, 0, 2] = 1.03
        assert one(e)["drop_a"] is want, k
    e = episode(20)
    hold(e, 3, 11)
    height(e, 11, 0.9)
    s = one(e)
    assert (s["drop"], s["drop_a"], s["event_a"]) == (None, None, None)
    e = episode(20)                                                 # 没有脱手：两种定义都未知
    hold(e, 3, 20)
    s = one(e)
    assert (s["event"], s["event_a"]) == (None, None)


def test_supplement_b_one_sided():                                  # 单侧夹起（左指 + 手掌）后掉落：没有持物段，补充乙有一段
    e = episode(40)
    e["contact_mask"][2:12, [L, PALM]] = FULL
    height(e, 14, 0.9)
    assert pl.hold_segments(e) == []
    s, = pl.one_sided_segments(e)
    assert (s["t0"], s["u"], s["n"], s["release"], s["drop"], s["event"]) == (3, 13, 10, "close", True, True)
    e["contact_mask"][2:12, TABLE] = 1                              # 有别的支撑：不算
    assert pl.one_sided_segments(e) == []
    e = episode(40)                                                 # 三者两两都不到 20 个子步：不算
    e["contact_mask"][4, L], e["contact_mask"][4, R], e["contact_mask"][4, PALM] = bits(0, 19), bits(0, 25), bits(6, 25)
    assert pl.one_sided_segments(e) == []


def test_supplement_b_excludes_two_finger_holds():                  # 先单侧、后来双指拿着：不算补充乙；反过来也不算；之后另有一段单侧的单独算
    e = episode(40)
    e["contact_mask"][2:6, [L, PALM]] = FULL
    hold(e, 7, 12)
    assert pl.one_sided_segments(e) == [] and one(e)["t0"] == 7
    e = episode(40)
    hold(e, 3, 6)
    e["contact_mask"][6:12, [R, PALM]] = FULL
    assert pl.one_sided_segments(e) == [] and one(e)["u"] == 13
    e["contact_mask"][19:40, [R, PALM]] = FULL                      # 第 20 步起又单侧夹着，到记录结束：是否脱手未知
    s, = pl.one_sided_segments(e)
    assert (s["t0"], s["u"], s["n"], s["event"]) == (20, None, 21, None)


def test_in_box():
    R90 = np.array([[0.0, 0, 1], [0, 1, 0], [-1, 0, 0]])            # 绕 y 90 度：世界半长 (0.3, 0.2, 0.1)
    p = np.array([[0.29, 0, 0], [0.31, 0, 0], [0, 0, -0.105], [0, 0, 0.105], [0, 0.2, 0]])
    got = pl.in_box(p, np.zeros((5, 3)), np.tile(R90, (5, 1, 1)), [0.1, 0.2, 0.3])
    assert got.tolist() == [True, False, True, False, False]


if __name__ == "__main__":
    for name, f in list(globals().items()):
        if name.startswith("test_"):
            f()
            print("通过", name)
