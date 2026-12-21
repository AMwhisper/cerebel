"""G3b 新采样路径的训练数据（scripts/train_libero.py --mix C1…C6；设计见 docs/demogen/g3.md"G3b 采样器实现与验证的设计"）。

抽签规则在 cerebel.demogen.sampler（只依赖 numpy）；这里读文件、按样本键取数：
  - 采样表：原始训练窗口（与 LiberoGoalTokenDataset 相同）及每个原始片段的 F、B 变体数（libero_goal_states_aug / objaug）；
    生成示教（g2_dual 的 1122 条，按（指令编号, 来源示教号, 尝试号）排序）的窗口及 F、B 变体数（g2_fix / g2_obj）。
  - 变体顺序：原始 F、B 按 load_variants 的顺序；生成 F 按（关节名, 抽值序号），生成 B 按（物体名, 名额序号）。
  - 观测：原始 O 与旧数据集相同；原始 F、B 用 load_variants；生成 O = g2_dual 那条示教前 T 帧的原始量走 build_obs，
    生成 F、B = 同样的帧换上变体给出的字段再走 build_obs。不加噪声，不截断。
  - 标签永远来自窗口自己的示教：原始取 load_segments 的（float32），生成取 actions_delta / actions_eef_target 转 float32。
  - 归一化统计量（按规则，不随配置在混合训练集上重拟合）：观测与 EefTarget 动作只用原始训练集；
    增量动作用原始训练标签 + g2_dual 1122 条的生成训练标签（都是 float32）拼在一起。
  - MixTrainDataset 只按样本键取数，不消耗随机数；MixSampler 在主进程里按 set_epoch 产出键；样本里另带 "key"（8 个 int64），
    训练循环用它记下实际消费的键序列。
"""
import hashlib

import h5py
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, Sampler

from cerebel.config import ROOT
from cerebel.data.libero_goal import AUG_PATH, load_variants, window_indices
from cerebel.demogen import sampler as S
from cerebel.obs.libero_goal import RAW_KEYS, build_obs, token_obs

OBJAUG_PATH = ROOT / "data/cerebel/libero_goal_states_objaug.hdf5"   # scripts/augment_objects.py 的输出（原始数据的物体变体）
G2_DIR = ROOT / "data/cerebel/demogen"
G2_DUAL, G2_FIX, G2_OBJ = G2_DIR / "g2_dual.hdf5", G2_DIR / "g2_fix.hdf5", G2_DIR / "g2_obj.hdf5"
GEN_LABEL = {"eef_delta": "actions_delta", "eef_target": "actions_eef_target"}
GEN_FIELDS = {S.F: ("site_pos", "fixture_qpos"), S.B: ("obj_pos", "obj_quat")}   # 生成 F、B 变体替换的原始量
NORM_SOURCE = {"eef_delta": "原始 + 生成训练标签共同拟合（G3a 的候选）", "eef_target": "原始训练集（与 names_aug_objaug_eeft 相同）"}


def check_args(args):
    """--mix 的参数核对：与配置或参照超参数冲突就拒绝运行；按配置补上 action_space，写上 lr_total_steps。"""
    space, _, _ = S.CONFIGS[args.mix]
    errs = []
    if args.aug:
        errs.append("--aug 不能与 --mix 同用（变体由配置决定）")
    if args.state_noise != 0:
        errs.append(f"--state_noise 必须为 0（给的是 {args.state_noise}）")
    if args.action_space not in (None, space):
        errs.append(f"{args.mix} 的动作表示是 {space}，与 --action_space {args.action_space} 冲突")
    for k, v in S.HPARAMS.items():
        if getattr(args, k) != v:
            errs.append(f"--{k} 必须与参照 checkpoint 相同（{v}），给的是 {getattr(args, k)}")
    if errs:
        raise SystemExit("--mix 的参数冲突，拒绝运行：" + "；".join(errs))
    args.action_space = space
    args.lr_total_steps = S.TOTAL_STEPS


def gen_demos(instructions, path=G2_DUAL):
    """g2_dual 的生成示教 → [{key, instr, T, demo, attempt}]，按（指令编号, 来源示教号, 尝试号）排序；列表下标就是样本键里的单元号。"""
    out = []
    with h5py.File(path, "r") as f:
        for key, g in f["demos"].items():
            text = str(g.attrs["instruction"])
            assert text in S.EXPANDED_TEXTS, (key, text)
            out.append({"key": key, "instr": list(instructions).index(text), "T": int(g.attrs["T"]),
                        "demo": int(str(g.attrs["source_demo"]).split("_")[1]), "attempt": int(g.attrs["attempt"])})
    out.sort(key=lambda x: (x["instr"], x["demo"], x["attempt"]))
    assert len({(x["instr"], x["demo"], x["attempt"]) for x in out}) == len(out)
    return out


def gen_variant_names(path, keys):
    """g2_fix / g2_obj：每条生成示教的变体 [(组名, 子名)]，按（组名, 子名里的序号）排序；没有变体的示教为 []。"""
    with h5py.File(path, "r") as f:
        d = f["demos"]
        extra = set(d) - set(keys)
        assert not extra, f"{path} 里有对不上 g2_dual 的示教：{sorted(extra)[:3]}"
        return {k: sorted(((a, b) for a in d[k] for b in d[k][a]), key=lambda x: (x[0], int(x[1][1:]))) if k in d else [] for k in keys}


def orig_variant_counts(path, segments, n_val_demos, split_seed):
    """原始变体文件里每个训练片段的变体数（只读结构，不建观测；对应关系与 load_variants 相同）。"""
    key = {(s["task"], s["demo"], s["start"]): k for k, s in enumerate(segments)}
    cnt = np.zeros(len(segments), np.int64)
    with h5py.File(path, "r") as f:
        assert (int(f.attrs["n_val_demos"]), int(f.attrs["split_seed"])) == (n_val_demos, split_seed), path
        for task in f:
            for demo in f[task]:
                for g in f[task][demo].values():
                    cnt[key[(task, demo, int(g.attrs["start"]))]] += len(g)
    return cnt


class MixSource:
    """一个配置要用的数据：采样表（总是有）；load=True 时另读观测与标签。

    base：原始训练集（LiberoGoalTokenDataset(train=True)，不带 aug、不加噪声），提供原始片段、窗口、观测、标签与统计量。
    """

    def __init__(self, cfg, name, base, instructions, n_val_demos, split_seed, load=True):
        assert base.var_obs72 is None and base.state_noise == 0.0, "base 必须是不带变体、不加噪声的原始训练集"
        self.cfg, self.name, self.base, self.instructions = cfg, name, base, list(instructions)
        self.space, self.expanded, self.b_on = S.CONFIGS[name]
        self.split = (n_val_demos, split_seed)
        segs = base.segments
        # ---------- 原始：窗口与变体数 ----------
        self.orig_first = np.searchsorted(base.window_seg, np.arange(len(segs)))   # 每个片段第一个窗口的全局下标
        orig_t = base.obs_idx[:, -1] - base.seg_start[base.window_seg]
        assert (orig_t == np.arange(len(orig_t)) - self.orig_first[base.window_seg]).all()
        self.orig_n = np.array([len(s["obs"]) for s in segs])
        self.orig_instr_of = np.array([s["instr"] for s in segs])
        KF = orig_variant_counts(AUG_PATH, segs, *self.split)
        KB = orig_variant_counts(OBJAUG_PATH, segs, *self.split) if self.b_on else np.zeros(len(segs), np.int64)
        self.files = [("states", cfg.states_path), ("aug", AUG_PATH)] + ([("objaug", OBJAUG_PATH)] if self.b_on else [])
        # ---------- 生成：示教、窗口与变体数 ----------
        self.gen = gen_demos(self.instructions) if (self.expanded or self.space == "eef_delta") else []
        if self.gen:
            self.files.append(("g2_dual", G2_DUAL))
        gen_kw = {}
        if self.expanded:
            keys = [x["key"] for x in self.gen]
            self.gen_names = {S.F: gen_variant_names(G2_FIX, keys), S.B: gen_variant_names(G2_OBJ, keys) if self.b_on else {k: [] for k in keys}}
            self.files += [("g2_fix", G2_FIX)] + ([("g2_obj", G2_OBJ)] if self.b_on else [])
            lens = [x["T"] for x in self.gen]
            self.gen_obs_idx, self.gen_act_idx, gseg = window_indices(lens, cfg)
            self.gen_seg_start = np.cumsum([0] + lens)[:-1]
            self.gen_first = np.searchsorted(gseg, np.arange(len(lens)))
            gen_t = self.gen_obs_idx[:, -1] - self.gen_seg_start[gseg]
            self.gen_n = np.array(lens)
            self.gen_instr_of = np.array([x["instr"] for x in self.gen])
            gen_kw = dict(gen_instr=self.gen_instr_of[gseg], gen_unit=gseg, gen_t=gen_t,
                          gen_KF=[len(self.gen_names[S.F][k]) for k in keys], gen_KB=[len(self.gen_names[S.B][k]) for k in keys])
        self.files.append(("embeddings", base.embeddings_path))
        self.tables = S.Tables(base.window_instr, base.window_seg, orig_t, KF, KB, **gen_kw)
        self.q = S.config_q(name, self.instructions)
        assert set(self.q) <= set(np.unique(self.tables.gen_instr).tolist() if self.expanded else []), "q_k > 0 的指令必须有生成池"
        self.gen_labels = None
        if self.space == "eef_delta":                               # 增量的归一化要用生成训练标签（C5 只为确定量程）
            self.gen_labels = self._gen_labels("eef_delta")
        if load:
            self._load()

    # ---------------- 读观测与标签 ----------------
    def _gen_labels(self, space):
        with h5py.File(G2_DUAL, "r") as f:
            out = []
            for x in self.gen:
                a = f["demos"][x["key"]][GEN_LABEL[space]][()]
                assert len(a) == x["T"], x["key"]
                out.append(a.astype(np.float32))
        return np.concatenate(out)

    def _load(self):
        base = self.base
        self.orig_var = {S.F: load_variants(self.cfg, base.segments, AUG_PATH, *self.split)}
        if self.b_on:
            self.orig_var[S.B] = load_variants(self.cfg, base.segments, OBJAUG_PATH, *self.split)
        for c, (_, starts) in self.orig_var.items():
            assert [len(x) for x in starts] == self.tables.orig_K[:, c].tolist(), "变体数与采样表不同"
        if not self.expanded:
            return
        self.gen_action = self._gen_labels(self.space)
        obs, var = [], {S.F: [], S.B: []}
        self.gen_var_start = {S.F: [], S.B: []}
        m = {S.F: 0, S.B: 0}
        files = {S.F: h5py.File(G2_FIX, "r"), S.B: h5py.File(G2_OBJ, "r") if self.b_on else None}
        with h5py.File(G2_DUAL, "r") as dual:
            for x in self.gen:
                g = dual["demos"][x["key"]]
                raw = {k: g[k][()] for k in RAW_KEYS}
                assert all(len(v) == x["T"] for v in raw.values()), x["key"]
                obs.append(build_obs(raw))
                for c in (S.F, S.B):
                    st = []
                    for a, b in self.gen_names[c][x["key"]]:
                        v = files[c]["demos"][x["key"]][a][b]
                        var[c].append(build_obs({**raw, **{k: v[k][()] for k in GEN_FIELDS[c]}}))
                        st.append(m[c])
                        m[c] += x["T"]
                    self.gen_var_start[c].append(st)
        for f in files.values():
            if f is not None:
                f.close()
        self.gen_obs72 = np.concatenate(obs)
        self.gen_var_obs72 = {c: (np.concatenate(v) if v else np.zeros((0, self.cfg.obs_dim), np.float32)) for c, v in var.items()}
        assert len(self.gen_action) == len(self.gen_obs72)

    # ---------------- 归一化、文件、记录 ----------------
    def stats(self):
        """归一化统计用的原始数据（规则见模块说明）：键与顺序同 LiberoGoalTokenDataset.stats()。"""
        st = dict(self.base.stats())
        if self.space == "eef_delta":
            st["action"] = np.concatenate([st["action"], self.gen_labels])
        return st

    def data_files(self):
        """实际读取的数据文件 [(角色, 路径)]（给 cerebel.provenance.data_provenance 算哈希）。"""
        return list(self.files)

    def settings(self):
        """配置名与全部采样设置（记进 checkpoint 的 "mix"）。"""
        return {"config": self.name, "action_space": self.space, "expanded": self.expanded, "fixture_aug": True, "object_aug": self.b_on,
                "q": {self.instructions[k]: v for k, v in self.q.items()}, "class_probs": list(S.class_probs(self.b_on)),
                "normalizer": {"observation": "原始训练集统计量（与参照 checkpoint 相同）", "action": NORM_SOURCE[self.space], "clip": None},
                "lr_total_steps": S.TOTAL_STEPS, "stream_key": "numpy.random.default_rng([2026, %d, 种子, 用途, epoch])" % S.STAGE,
                "purposes": list(S.PURPOSES), "key_fields": list(S.KEY_FIELDS),
                "windows": {"orig": int(self.tables.n_windows), "generated": int(len(self.tables.gen_instr)) if self.expanded else 0},
                "units": {"orig": len(self.base.segments), "generated": len(self.gen) if self.expanded else 0},
                "variants": {"orig_F": int(self.tables.orig_K[:, S.F].sum()), "orig_B": int(self.tables.orig_K[:, S.B].sum()),
                             "gen_F": int(self.tables.gen_K[:, S.F].sum()) if self.expanded else 0,
                             "gen_B": int(self.tables.gen_K[:, S.B].sum()) if self.expanded else 0}}

    def sampler(self, seed):
        return MixSampler(self.tables, self.name, self.instructions, seed)

    def dataset(self):
        return MixTrainDataset(self)


def normalizer_digest(normalizer):
    """归一化缓冲区的摘要：按名字排序，dtype、形状、字节都算进去 → {"sha256": 总摘要, "buffers": {名字: sha256}}。"""
    h, per = hashlib.sha256(), {}
    for k, v in sorted(normalizer.state_dict().items()):
        t = v.detach().cpu().contiguous()
        b = f"{k}{t.dtype}{tuple(t.shape)}".encode() + t.numpy().tobytes()
        h.update(b)
        per[k] = hashlib.sha256(b).hexdigest()
    return {"sha256": h.hexdigest(), "buffers": per}


class MixTrainDataset(Dataset):
    """只按样本键取数（不消耗随机数）。样本格式与 LiberoGoalTokenDataset 相同，另带 "key"：[8] int64。

    取数键 (来源, 单元, t, 实际类别, 变体序号)：窗口的观测帧与动作槽用 window_indices 的下标（与旧数据集相同的夹紧）；
    F、B 换成该类第 v 个变体在同一位置的帧；动作永远来自该窗口自己的示教。
    """

    def __init__(self, src: MixSource):
        b = src.base
        self.cfg, self.instr_emb, self.name_emb = b.cfg, b.instr_emb, b.name_emb
        self.n = len(b)
        self.o_obs72, self.o_action, self.o_obs_idx, self.o_act_idx = b.obs72, b.action, b.obs_idx, b.act_idx
        self.o_first, self.o_seg_start, self.o_n, self.o_instr = src.orig_first, b.seg_start, src.orig_n, src.orig_instr_of
        self.o_var = {c: v for c, v in src.orig_var.items()}       # 类别 → (obs72, 每个片段的变体起点列表)
        self.has_gen = src.expanded
        if self.has_gen:
            self.g_obs72, self.g_action, self.g_obs_idx, self.g_act_idx = src.gen_obs72, src.gen_action, src.gen_obs_idx, src.gen_act_idx
            self.g_first, self.g_seg_start, self.g_n, self.g_instr = src.gen_first, src.gen_seg_start, src.gen_n, src.gen_instr_of
            self.g_var = {c: (src.gen_var_obs72[c], src.gen_var_start[c]) for c in (S.F, S.B)}

    def __len__(self):
        return self.n

    def __getitem__(self, key):
        source, unit, t, act, var = (int(key[c]) for c in S.LOAD_COLS)
        if source == S.ORIG:
            obs72, action, obs_idx, act_idx = self.o_obs72, self.o_action, self.o_obs_idx, self.o_act_idx
            first, seg_start, n, instr, variants = self.o_first, self.o_seg_start, self.o_n, self.o_instr, self.o_var
        else:
            assert source == S.GEN and self.has_gen, key
            obs72, action, obs_idx, act_idx = self.g_obs72, self.g_action, self.g_obs_idx, self.g_act_idx
            first, seg_start, n, instr, variants = self.g_first, self.g_seg_start, self.g_n, self.g_instr, self.g_var
        assert 0 <= t < n[unit] - (self.cfg.horizon - self.cfg.n_action_steps - self.cfg.n_obs_steps + 1), key
        w = first[unit] + t                                         # 窗口的全局下标
        idx = obs_idx[w]
        src = obs72
        if act != S.O:                                              # 换成该类第 var 个变体在同一位置的帧
            vobs, starts = variants[act]
            src, idx = vobs, starts[unit][var] + (idx - seg_start[unit])
        else:
            assert var == 0, key
        obs = token_obs(src[idx], self.instr_emb[instr[unit]], self.name_emb, self.cfg)
        return {"obs": obs, "action": torch.from_numpy(action[act_idx[w]]), "key": torch.tensor([int(x) for x in key], dtype=torch.int64)}


class MixSampler(Sampler):
    """主进程里的采样器：set_epoch(e) 之后，按位置 j = 0 … W−1 产出第 e 轮的样本键（tuple，8 个 int）。

    键只取决于（配置, 种子, epoch）：模型初始化、worker 数、预取、torch 的全局随机数都不影响。DataLoader 的 drop_last 丢掉末尾不满一批的位置。
    """

    def __init__(self, tables, name, instructions, seed):
        self.tables, self.name, self.instructions, self.seed = tables, name, list(instructions), int(seed)
        self.epoch, self._keys = None, None

    def set_epoch(self, epoch):
        if epoch != self.epoch:
            self.epoch, self._keys = int(epoch), None

    def keys(self):
        if self._keys is None:
            assert self.epoch is not None, "先调用 set_epoch"
            self._keys = S.epoch_keys(self.tables, self.name, self.instructions, self.seed, self.epoch)
        return self._keys

    def __iter__(self):
        return iter([tuple(r) for r in self.keys().tolist()])

    def __len__(self):
        return self.tables.n_windows


def make_loader(dataset, sampler, bs, workers):
    """新路径的训练 DataLoader（训练入口与 g3b 核对共用）：顺序由 MixSampler 决定，drop_last 丢尾。"""
    return DataLoader(dataset, bs, sampler=sampler, num_workers=workers, pin_memory=True, persistent_workers=workers > 0, drop_last=True)


if __name__ == "__main__":                                          # 自检：python -m cerebel.data.demogen_mix
    from cerebel.config import Config
    from cerebel.data.libero_goal import LiberoGoalTokenDataset, load_segments
    cfg = Config(action_dim=10)
    segs, instructions, _ = load_segments(cfg, "eef_target")
    base = LiberoGoalTokenDataset(cfg, train=True, object_names=True, segments=segs, instructions=instructions)
    src = MixSource(cfg, "C4", base, instructions, 2, 42)
    ds, smp = src.dataset(), src.sampler(0)
    smp.set_epoch(0)
    keys = smp.keys()
    m = S.n_consumed(len(keys), 64)
    gen = keys[:m, 2] == S.GEN
    print(f"C4：原始窗口 {src.tables.n_windows}，生成窗口 {len(src.tables.gen_instr)}，第 0 轮生成占比 {gen.mean():.4f}，"
          f"实际 O/F/B {np.bincount(keys[:m, 6], minlength=3).tolist()}")
    for r in (keys[np.argmax(gen)], keys[np.argmax(~gen)]):         # 一个生成、一个原始样本
        x = ds[tuple(r)]
        assert x["key"].tolist() == r.tolist() and tuple(x["action"].shape) == (cfg.horizon, 10)
        assert x["obs"]["objects"].shape[:2] == (cfg.n_obs_steps, 4)
    st = src.stats()
    assert np.array_equal(st["action"], base.stats()["action"]), "EefTarget 的动作统计量只用原始训练集"
    batch = next(iter(make_loader(ds, smp, 64, 0)))
    assert batch["key"].numpy().tolist() == keys[:64].tolist()
    print("data.demogen_mix 自检通过")
