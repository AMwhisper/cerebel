"""LIBERO-Goal 接入 token 接口的测试（需要 data/cerebel/ 下的 libero_goal_states.hdf5 和 instruction_embeddings.pt）。

    PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 pytest tests/test_libero_token.py -s
    python tests/test_libero_token.py

  a. 打乱 objects / sites 的元素顺序，同一个样本的预测动作不变（不开 / 开 --object_names 两种设置）
  b. 32 个样本过拟合 3000 步，loss 明显下降、采样动作接近示教（两种设置）
  c. 样本中的 instruction 向量与 instruction_embeddings.pt 里对应指令的向量完全相同
  以及：训练/验证划分、状态噪声、名字向量、归一化（set 共享统计量、instruction 与名字不归一化、
  常数维度居中、min_range）、逐样本 loss、A′ 反事实变体（拼法、取样、验证集不受影响、统计量）
  （反事实变体的测试需要 scripts/augment_fixtures.py 生成的 data/cerebel/libero_goal_states_aug.hdf5）
"""
import functools
import time

import h5py
import numpy as np
import torch
from torch.utils.data import default_collate

from cerebel.config import Config
from cerebel.data.libero_goal import (AUG_PATH, EMBEDDINGS_PATH, LiberoGoalTokenDataset, load_segments,
                                      variant_obs, window_indices)
from cerebel.envs.libero.specs import COMPOSITE_TASK
from cerebel.obs.libero_goal import MIN_RANGE, OBJECT_NAMES, SITE_NAMES, token_specs
from cerebel.policies.normalizer import LinearNormalizer
from cerebel.policies.diffusion import TransformerDiffusionPolicy, EMA

To, T, Ta = 2, 16, 8


@functools.lru_cache(maxsize=None)
def data(object_names=False):
    """只读一次数据：返回 (cfg, segments, instructions, 训练集, 验证集)。"""
    cfg = Config()
    segments, instructions, _ = load_segments(cfg)
    kw = dict(segments=segments, instructions=instructions, object_names=object_names)
    return (cfg, segments, instructions,
            LiberoGoalTokenDataset(cfg, train=True, **kw), LiberoGoalTokenDataset(cfg, train=False, **kw))


def make_policy(ds, cfg, **kw):
    """与 train_libero.py 默认相同的结构，归一化统计量来自 ds。"""
    specs = token_specs(cfg, object_names=ds.name_emb is not None)
    p = TransformerDiffusionPolicy(specs, act_dim=7, n_obs_steps=To, horizon=T, n_action_steps=Ta, **kw)
    p.fit_normalizer({k: torch.from_numpy(v) for k, v in ds.stats().items()})
    return p


def test_set_permutation_invariance():                              # a：不开 --object_names
    check_permutation(object_names=False)


def test_set_permutation_invariance_with_names():                   # a：开 --object_names
    check_permutation(object_names=True)


def check_permutation(object_names):
    cfg, _, _, tr, _ = data(object_names)
    torch.manual_seed(0)
    p = make_policy(tr, cfg).eval()                                 # CPU，避免 GPU 非确定性
    batch = default_collate([tr[i] for i in (0, 5000, 20000, len(tr) - 1)])
    obs = batch["obs"]
    perm_obj, perm_site = torch.tensor([2, 0, 3, 1]), torch.tensor([4, 6, 0, 5, 1, 3, 2])  # 没有不动点的排列
    shuffled = dict(obs, objects=obs["objects"][:, :, perm_obj], sites=obs["sites"][:, :, perm_site])
    assert not torch.equal(shuffled["objects"], obs["objects"]) and not torch.equal(shuffled["sites"], obs["sites"])

    def pred(o):
        return p.predict_action(o, generator=torch.Generator().manual_seed(1))["action_pred"]

    a1, a2 = pred(obs), pred(shuffled)
    diff = (a1 - a2).abs().max().item()
    # 对照：真的改动物体位置，输出应当变化（说明 objects 确实被用到，不变性不是因为忽略了它）
    shift = torch.zeros(obs["objects"].shape[-1]); shift[0] = 0.05
    moved_diff = (a1 - pred(dict(obs, objects=obs["objects"] + shift))).abs().max().item()
    msg = f"[object_names={object_names}] 打乱元素顺序后最大差异 {diff:.2e}；物体平移 5 厘米后最大差异 {moved_diff:.2e}"
    assert diff < 1e-4, diff
    assert moved_diff > 1e-3, moved_diff
    if object_names:                                                # 名字确实被用到：只交换两个物体的名字，输出应当变化
        swapped = obs["objects"].clone()
        swapped[:, :, [0, 1], 9:] = obs["objects"][:, :, [1, 0], 9:]
        name_diff = (a1 - pred(dict(obs, objects=swapped))).abs().max().item()
        msg += f"；只交换碗和奶酪的名字后最大差异 {name_diff:.2e}"
        assert name_diff > 1e-3, name_diff
    print(msg)


def test_overfit_32_samples():                                      # b：不开 --object_names
    check_overfit(object_names=False)


def test_overfit_32_samples_with_names():                           # b：开 --object_names
    check_overfit(object_names=True)


def check_overfit(object_names):
    cfg, _, _, tr, _ = data(object_names)
    torch.manual_seed(0)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    idx = np.linspace(0, len(tr) - 1, 32).astype(int)               # 均匀取 32 个窗口，覆盖各条指令
    batch = default_collate([tr[i] for i in idx])
    batch = {"obs": {k: v.to(dev) for k, v in batch["obs"].items()}, "action": batch["action"].to(dev)}
    p = make_policy(tr, cfg).to(dev)
    opt = p.make_optimizer(lr=1e-4)
    ema = EMA(p)
    losses, t0 = [], time.time()
    for _ in range(3000):
        loss = p.compute_loss(batch)
        opt.zero_grad(); loss.backward(); opt.step(); ema.update(p)
        losses.append(loss.item())
    first, last = np.mean(losses[:100]), np.mean(losses[-100:])
    ema.model.eval()
    g = torch.Generator(device=dev).manual_seed(0)
    pred = ema.model.predict_action(batch["obs"], generator=g)["action_pred"]
    norm = ema.model.normalizer
    err = (norm.normalize("action", pred) - norm.normalize("action", batch["action"])).abs().mean().item()
    print(f"[object_names={object_names}] loss（前 100 步均值 → 后 100 步均值）{first:.4f} → {last:.4f}；"
          f"EMA 采样动作与示教的平均绝对误差 {err:.4f}（归一化单位，范围 [-1, 1]）；{time.time() - t0:.0f}s")
    assert last < 0.1 * first, (first, last)
    assert err < 0.1, err


def test_instruction_vectors_match_file():                         # c
    cfg, segments, instructions, tr, va = data()
    emb = torch.load(EMBEDDINGS_PATH, map_location="cpu", weights_only=True)["train"]
    assert len(instructions) == 11 and len(emb) == 11
    rng = np.random.default_rng(0)
    for ds in (tr, va):
        assert ds.instructions == instructions
        for k, text in enumerate(instructions):
            windows = np.flatnonzero(ds.window_instr == k)
            assert len(windows) > 0, text                           # 每条指令在两个划分里都有
            picks = {windows[0], windows[-1], *rng.choice(windows, 10)}
            for i in picks:
                seg = ds.segments[ds.window_seg[i]]
                assert instructions[seg["instr"]] == text           # 窗口来自这条指令的片段
                v = ds[i]["obs"]["instruction"]
                assert v.shape == (To, 512)
                for t in range(To):
                    assert torch.equal(v[t], emb[text]), (text, i, t)


def test_split_by_demo():                                           # 每条指令 2 条验证示教；任务 3 整条示教留出
    cfg, segments, instructions, tr, va = data()
    tr_demos = {(s["task"], s["demo"]) for s in tr.segments}
    va_demos = {(s["task"], s["demo"]) for s in va.segments}
    assert not tr_demos & va_demos
    assert len(tr.segments) + len(va.segments) == len(segments)
    for k in range(len(instructions)):
        assert len({(s["task"], s["demo"]) for s in va.segments if s["instr"] == k}) == 2, instructions[k]
    for task, demo in va_demos:
        if task == COMPOSITE_TASK:                                  # 两段都在验证集
            assert sum(s["task"] == task and s["demo"] == demo for s in va.segments) == 2
    lengths = [len(s["obs"]) for s in segments]
    assert len(tr) + len(va) == len(window_indices(lengths, cfg)[0])  # 划分前后窗口总数一致


def test_state_noise():                                             # 只加在位置上、只加在训练集
    cfg, segments, instructions, tr, _ = data()
    kw = dict(segments=segments, instructions=instructions)
    noisy = LiberoGoalTokenDataset(cfg, train=True, state_noise=0.01, **kw)
    val_noisy = LiberoGoalTokenDataset(cfg, train=False, state_noise=0.01, **kw)
    assert val_noisy.state_noise == 0.0
    torch.manual_seed(0)
    d = {k: [] for k in ("objects_pos", "objects_rot", "sites", "eef_pos", "proprio_rest", "fixture", "action")}
    for i in range(0, len(tr), 997):
        a, b = tr[i], noisy[i]
        assert torch.equal(a["obs"]["instruction"], b["obs"]["instruction"])
        d["objects_pos"].append(b["obs"]["objects"][..., :3] - a["obs"]["objects"][..., :3])
        d["objects_rot"].append(b["obs"]["objects"][..., 3:] - a["obs"]["objects"][..., 3:])
        d["sites"].append(b["obs"]["sites"] - a["obs"]["sites"])
        d["eef_pos"].append(b["obs"]["proprio"][..., :3] - a["obs"]["proprio"][..., :3])
        d["proprio_rest"].append(b["obs"]["proprio"][..., 3:] - a["obs"]["proprio"][..., 3:])
        d["fixture"].append(b["obs"]["fixture"] - a["obs"]["fixture"])
        d["action"].append(b["action"] - a["action"])
    std = {k: torch.cat([x.flatten() for x in v]).std().item() for k, v in d.items()}
    print("噪声标准差：" + "，".join(f"{k} {v:.4f}" for k, v in std.items()))
    for k in ("objects_pos", "sites", "eef_pos"):
        assert 0.009 < std[k] < 0.011, (k, std[k])
    for k in ("objects_rot", "proprio_rest", "fixture", "action"):
        assert std[k] == 0, (k, std[k])


def test_normalizer():                                              # set 共享统计量；instruction 不归一化；常数维度居中
    cfg, _, _, tr, _ = data()
    p = make_policy(tr, cfg)
    n = p.normalizer
    assert n.objects_scale.shape == (9,) and n.sites_scale.shape == (3,)  # 按特征维，不按元素位置
    assert "instruction" not in n.keys
    obs = tr[123]["obs"]
    normed = p._norm_obs({k: v[None] for k, v in obs.items()})
    assert torch.equal(normed["instruction"][0], obs["instruction"])      # 原样通过
    perm = torch.tensor([3, 1, 0, 2])                                     # 先打乱再归一化 = 先归一化再打乱
    shuffled = p._norm_obs({"objects": obs["objects"][None][:, :, perm]})["objects"]
    assert torch.allclose(shuffled, normed["objects"][:, :, perm])
    m = LinearNormalizer()                                                # 常数维度：映射到约 0，变化量保持原样
    x = torch.stack([torch.linspace(-3, 5, 100), torch.full((100,), 0.7)], 1)
    m.fit({"x": x})
    assert m.n_widened["x"] == 1
    assert torch.allclose(m.normalize("x", x)[:, 1], torch.zeros(100), atol=1e-6)
    assert torch.allclose(m.normalize("x", torch.tensor([[5.0, 0.75]]))[0, 1], torch.tensor(0.05), atol=1e-5)
    assert torch.allclose(m.unnormalize("x", m.normalize("x", x)), x, atol=1e-5)


def test_min_range():                                               # 范围小于 min_range：以中点为中心、按 min_range 缩放
    x = torch.stack([torch.linspace(-3, 5, 100),                    # 范围很大：不受影响
                     torch.linspace(0.300, 0.302, 100),             # 范围 2 毫米 < 1 厘米：放宽到 1 厘米
                     torch.full((100,), 0.7)], 1)                   # 常数：同样按 1 厘米，映射到 0
    plain, wide = LinearNormalizer(), LinearNormalizer()
    plain.fit({"x": x}); wide.fit({"x": x}, min_range={"x": 0.01})
    assert wide.n_widened["x"] == 2
    assert torch.equal(wide.x_scale[0], plain.x_scale[0]) and torch.equal(wide.x_offset[0], plain.x_offset[0])  # 逐位相同
    y = wide.normalize("x", x)
    assert torch.allclose(y[:, 1].aminmax().min, torch.tensor(-0.2), atol=1e-4)  # 2 毫米 / 1 厘米 → [-0.2, 0.2]
    assert torch.allclose(y[:, 1].aminmax().max, torch.tensor(0.2), atol=1e-4)
    assert torch.allclose(y[:, 2], torch.zeros(100), atol=1e-6)
    assert torch.allclose(wide.unnormalize("x", y), x, atol=1e-5)
    for bad in ({"x": 1e-5}, {"typo": 0.01}):                       # 小于 eps、键名写错：都应报错
        try:
            LinearNormalizer().fit({"x": x}, min_range=bad)
        except AssertionError:
            continue
        raise AssertionError(f"min_range={bad} 应当报错")
    # LIBERO：下层抽屉在数据里只动了约 1.7 毫米，按 1 厘米归一化后不再被放大到整个 [-1, 1]
    cfg, _, _, tr, _ = data()
    n = make_policy(tr, cfg).normalizer
    print("范围被放宽的维度：", n.n_widened)
    assert n.n_widened["fixture"] == 1
    f = n.normalize("fixture", torch.from_numpy(tr.stats()["fixture"]))
    span = (f.amax(0) - f.amin(0)).tolist()
    print("fixture 归一化后的跨度：", [round(v, 3) for v in span])
    assert span[2] < 2 * 0.0017 / MIN_RANGE + 1e-3 and min(span[0], span[1], span[3]) > 1.999


def test_object_names():                                            # 名字拼在元素里；只有位姿归一化
    cfg, _, _, plain, _ = data(False)
    _, _, _, named, _ = data(True)
    names = torch.load(EMBEDDINGS_PATH, map_location="cpu", weights_only=True)["names"]
    a, b = plain[777]["obs"], named[777]["obs"]
    assert b["objects"].shape == (To, 4, 9 + 512) and b["sites"].shape == (To, 7, 3 + 512)
    assert torch.equal(b["objects"][..., :9], a["objects"]) and torch.equal(b["sites"][..., :3], a["sites"])
    for t in range(To):
        for j, name in enumerate(OBJECT_NAMES):
            assert torch.equal(b["objects"][t, j, 9:], names[name])
        for j, name in enumerate(SITE_NAMES):
            assert torch.equal(b["sites"][t, j, 3:], names[name])
    assert all(np.array_equal(plain.stats()[k], named.stats()[k]) for k in plain.stats())  # 统计量只含位姿
    pa, pb = make_policy(plain, cfg), make_policy(named, cfg)
    na, nb = pa._norm_obs({k: v[None] for k, v in a.items()}), pb._norm_obs({k: v[None] for k, v in b.items()})
    assert torch.equal(nb["objects"][..., :9], na["objects"]) and torch.equal(nb["sites"][..., :3], na["sites"])
    assert torch.equal(nb["objects"][..., 9:], b["objects"][None, ..., 9:])          # 名字原样通过
    assert torch.equal(nb["sites"][..., 3:], b["sites"][None, ..., 3:])


def test_per_sample_loss():                                         # reduction="none" 的均值等于默认的 loss
    cfg, _, _, tr, _ = data()
    p = make_policy(tr, cfg).eval()
    batch = default_collate([tr[i] for i in range(0, 6400, 100)])
    torch.manual_seed(3); mean = p.compute_loss(batch)
    torch.manual_seed(3); per = p.compute_loss(batch, reduction="none")
    assert per.shape == (64,)
    assert torch.allclose(per.mean(), mean, rtol=1e-5), (per.mean(), mean)


@functools.lru_cache(maxsize=None)
def aug_data():
    """带反事实变体的训练集 / 验证集（与 data() 用同一份片段）。"""
    assert AUG_PATH.exists(), f"先运行 scripts/augment_fixtures.py 生成 {AUG_PATH}"
    cfg, segments, instructions, _, _ = data()
    kw = dict(segments=segments, instructions=instructions, aug_path=AUG_PATH)
    return LiberoGoalTokenDataset(cfg, train=True, **kw), LiberoGoalTokenDataset(cfg, train=False, **kw)


def test_aug_variant_obs_reproduces_original():                      # 变体的拼法：换回原片段自己的量时逐位相同
    cfg, segments, *_ = data()
    picks = [next(s for s in segments if s["task"] != COMPOSITE_TASK),
             next(s for s in segments if s["task"] == COMPOSITE_TASK and s["start"] > 0)]   # 普通片段、任务 3 第二段
    with h5py.File(cfg.states_path, "r") as f:
        for s in picks:
            raw, a, n = f[s["task"]][s["demo"]], s["start"], len(s["obs"])
            obs = variant_obs(raw, a, n, raw["site_pos"][a:a + n], raw["fixture_qpos"][a:a + n])
            assert obs.dtype == s["obs"].dtype and np.array_equal(obs, s["obs"]), (s["task"], s["demo"], a)


def test_aug_sampling():                                              # 原片段与变体均匀取；只有设施与标记点会变
    _, _, _, tr, va = data()
    tr_aug, va_aug = aug_data()
    assert len(tr_aug) == len(tr) and np.array_equal(tr_aug.obs_idx, tr.obs_idx) and np.array_equal(tr_aug.act_idx, tr.act_idx)
    assert va_aug.var_obs72 is None and len(va_aug) == len(va)       # 验证集不用变体
    for i in (0, len(va) // 2, len(va) - 1):
        a, b = va[i], va_aug[i]
        assert all(torch.equal(a["obs"][k], b["obs"][k]) for k in a["obs"]) and torch.equal(a["action"], b["action"])
    torch.manual_seed(0); tr[0]; r1 = torch.rand(1)                  # 不加增强时不消耗随机数
    torch.manual_seed(0); r2 = torch.rand(1)
    assert torch.equal(r1, r2)
    nv = tr_aug.n_variants
    i = int(np.flatnonzero(nv[tr_aug.window_seg] >= 3)[0])            # 一个有 ≥ 3 个变体的窗口
    k, K = tr_aug.window_seg[i], int(nv[tr_aug.window_seg[i]])
    ref = tr[i]
    torch.manual_seed(0)
    seen = {}
    for _ in range(60 * (K + 1)):
        x = tr_aug[i]
        for m in ("objects", "proprio", "instruction"):               # 物体、本体、指令永远与原片段相同
            assert torch.equal(x["obs"][m], ref["obs"][m]), m
        assert torch.equal(x["action"], ref["action"])               # 动作永远来自原片段
        dj = (x["obs"]["fixture"] != ref["obs"]["fixture"]).any(0)   # 哪些设施关节不同
        assert dj.sum() <= 1, dj                                      # 每个变体只改一个关节
        key = tuple(x["obs"]["fixture"].flatten().tolist())
        seen[key] = seen.get(key, 0) + 1
    assert len(seen) == K + 1, (len(seen), K)                         # 原片段和 K 个变体都取到了
    counts = np.array(list(seen.values()))
    assert counts.min() > 0.5 * counts.mean(), counts                 # 大致均匀
    st, st_aug = tr.stats(), tr_aug.stats()
    assert st_aug.keys() == st.keys() and all(np.array_equal(st_aug[k], st[k]) for k in st)   # 统计量只用原片段，与不加增强相同
    print(f"  反事实变体：{nv.sum()} 个，{(nv > 0).sum()}/{len(nv)} 个训练片段有变体；窗口 {i}（片段 {k}，K={K}）"
          f"取样分布 {sorted(counts.tolist())}")


def test_eef_target_segments():                                       # --action_space eef_target：只换动作，观测与切分不变
    from cerebel.actions import delta_targets, quat_to_mat, rot6d_to_mat
    from cerebel.envs.libero.specs import ROBOT_BASE_POS
    cfg, segments, _, _, _ = data()
    cfg10 = Config(action_dim=10)
    seg10, instr10, _ = load_segments(cfg10, "eef_target")
    assert len(seg10) == len(segments)
    for a, b in zip(segments, seg10):
        assert (a["task"], a["demo"], a["start"], a["instr"]) == (b["task"], b["demo"], b["start"], b["instr"])
        assert np.array_equal(a["obs"], b["obs"]) and b["action"].shape == (len(a["action"]), 10)
        assert b["action"].dtype == np.float32 and np.array_equal(b["action"][:, 9], a["action"][:, 6])   # 夹爪原样
    with h5py.File(cfg.states_path, "r") as f:                         # 逐帧按公式核对一条示教（含任务 3 的第二段）
        for s in [x for x in seg10 if x["start"] > 0][:1] + seg10[:1]:
            d = f[s["task"]][s["demo"]]
            P, Rs, _ = delta_targets(d["eef_pos"][()], quat_to_mat(d["eef_quat"][()]), d["actions"][()])
            sl = slice(s["start"], s["start"] + len(s["action"]))
            assert np.allclose(s["action"][:, :3] + np.array(ROBOT_BASE_POS), P[sl], atol=1e-6)
            assert max(np.abs(rot6d_to_mat(r) - R).max() for r, R in zip(s["action"][:, 3:9], Rs[sl])) < 1e-6
    ds = LiberoGoalTokenDataset(cfg10, segments=seg10, instructions=instr10, action_space="eef_target")
    assert ds[0]["action"].shape == (cfg10.horizon, 10) and ds.stats()["action"].shape[1] == 10


if __name__ == "__main__":                                          # 不依赖 pytest 也能运行
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn(); print("ok", name)
