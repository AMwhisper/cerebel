"""在 LIBERO-Goal 上训练 Transformer 扩散策略（token 接口，结构与 train_pusht.py 相同）。

    python -u scripts/train_libero.py --out runs/libero/tdp_v0 > runs/libero/tdp_v0.log 2>&1
    python -u scripts/train_libero.py --out runs/libero/noise5mm --state_noise 0.005   # 位置加 5 毫米噪声
    python -u scripts/train_libero.py --out runs/libero/names --object_names           # 元素拼上名字的 CLIP 向量
    python -u scripts/train_libero.py --out runs/libero/names_aug --object_names --aug data/cerebel/libero_goal_states_aug.hdf5
    python -u scripts/train_libero.py --out /tmp/smoke --epochs 1 --max_steps 300 --loss_trace /tmp/smoke.jsonl   # 冒烟 / 核对

观测模态见 cerebel.obs.libero_goal.token_specs：objects / sites 是 set，fixture / proprio / instruction 是 lowdim。
训练/验证按示教划分（每条指令 2 条验证示教，任务 3 整条示教留出），归一化统计量只来自训练集。
--aug：反事实变体文件，可以给多个（A′ 设施变体 scripts/augment_fixtures.py、物体变体 scripts/augment_objects.py；
多个文件时每个片段的变体合在一起）。训练集每次取样本时从原片段和它的变体里均匀挑一个，
数据集长度与训练步数不变；验证集只用原片段，验证 loss 可以与不加增强的基线直接比较。
验证 loss 按指令分别统计，固定随机种子（每个 epoch 用同样的扩散噪声和步数，曲线之间可比）；
每个 epoch 打印总体均值、11 条指令的平均值和最差的 3 条，全部 11 个值存进 checkpoint。
每 --save_every 个 epoch 保存 ep*.pt，每个 epoch 覆盖 latest.pt；checkpoint 里同时保存指令表和对应的 CLIP 向量。
这一版不做环境评估：验证 loss 只用来确认训练正常，选模型要看以后的评估成功率。
--max_steps N（默认 0 = 不限）：训练到第 N 步就停（这个 epoch 照常算验证 loss、存 checkpoint）；学习率曲线仍按 --epochs 算。
--loss_trace 文件（默认不写）：核对用，JSON 行——第一行是归一化器的全部缓冲区（数值原样），之后每步一行 loss，
最后一行是验证 loss 和最终权重（policy、EMA）的摘要。两个开关都不改变训练本身。
来源信息（cerebel.provenance）：训练开始时把 git 提交号、有没有未提交改动（有就记 diff 的 SHA-256，原文另存为运行目录里的
git_diff.patch）、environment.yml 的 SHA-256、完整命令行写进日志，并存进每个 checkpoint 的 "provenance"；不改变训练的数值。
读完数据后再补上数据版本（provenance["data"]）：实际读取的每个数据文件（提取文件、每份变体文件、指令 / 名字向量文件）
完整内容的 SHA-256，以及训练 / 验证划分清单（原文存为运行目录里的 split_manifest.tsv）的 SHA-256。

--mix C1…C6（G3b 的新采样路径，默认不开；设计见 docs/demogen/g3.md"G3b 采样器实现与验证的设计"）：
    python -u scripts/train_libero.py --mix C4 --object_names --seed 0 --out runs/libero/g3_C4_s0
  配置名决定动作表示、示教（原始 / 扩展）、物体增强 B 与动作归一化的来源（cerebel.demogen.sampler.CONFIGS）；设施增强 F 全开。
  抽签全在主进程的 MixSampler 里（共同随机数 default_rng([2026, 4, 种子, 用途, epoch])），数据集只按样本键取数，
  不消耗随机数（cerebel.data.demogen_mix）。与 --aug、--state_noise ≠ 0、不同的 --action_space、与参照 checkpoint 不同的超参数
  冲突时拒绝运行。学习率的总步数固定为 89,800（args.lr_total_steps），与 --epochs 脱钩；--max_steps 只截短。
  checkpoint 另存 "mix"：采样设置、数据文件与划分清单的 SHA-256、归一化缓冲区摘要、每个 epoch 实际消费的样本键序列的
  SHA-256 与请求 / 采用 / 退回次数。给了 --loss_trace 时每步另记学习率与这一批键的 SHA-256。
不给 --mix 时，训练与之前逐位相同。
"""
import argparse, hashlib, json, os, time                            # 标准库
import numpy as np                                                  # 数值计算
import torch                                                        # 张量
from cerebel.config import Config                                   # 数据路径与时间窗口
from cerebel.data.libero_goal import LiberoGoalTokenDataset, load_segments, split_manifest  # 数据集、划分清单
from cerebel.obs.libero_goal import OBJECT_NAMES, SITE_NAMES      # 元素名字
from cerebel.policies.diffusion import EMA                          # 权重的滑动平均
from cerebel.policies.loading import build_policy, policy_action_spec   # 按超参数构建策略（评估时用同一个函数）、动作空间
from cerebel.policies.schedule import lr_scheduler                  # 学习率调度（与 g3b 的核对共用）
from cerebel.demogen.sampler import CONFIGS as MIX_CONFIGS, ConsumedTally, keys_sha256   # --mix 的配置表、消费记录（只依赖 numpy）
from cerebel.provenance import collect as collect_provenance, log_lines as provenance_lines   # 来源信息
from cerebel.provenance import data_log_lines, data_provenance       # 数据版本（文件哈希、划分清单）


def to_dev(batch, dev):                                             # 把嵌套的 batch 搬到设备上
    return {"obs": {k: v.to(dev, non_blocking=True) for k, v in batch["obs"].items()},  # 观测
            "action": batch["action"].to(dev, non_blocking=True)}   # 动作


@torch.no_grad()
def val_losses(model, vdl, val_ds, n_instr, dev):                  # 验证集逐样本 loss，按指令分组
    model.eval()                                                    # eval 模式
    with torch.random.fork_rng(devices=[torch.cuda.current_device()] if dev.type == "cuda" else []):  # 不打扰训练的随机数
        torch.manual_seed(0)                                        # 每个 epoch 同样的噪声和扩散步数
        per = torch.cat([model.compute_loss(to_dev(b, dev), reduction="none").cpu() for b in vdl])  # (N_val,)
    instr = torch.from_numpy(val_ds.window_instr)                   # vdl 不打乱，顺序与窗口一致
    assert len(per) == len(instr), (len(per), len(instr))
    by_instr = torch.stack([per[instr == k].mean() for k in range(n_instr)])  # 每条指令的平均 loss
    return per.mean().item(), by_instr                              # 总体均值（按窗口），逐指令


def weights_digest(state_dict):                                     # 权重的摘要（核对用）：按名字排序，dtype、形状、字节都算进去
    h = hashlib.sha256()
    for k in sorted(state_dict):
        t = state_dict[k].detach().cpu().contiguous()
        h.update(f"{k}{t.dtype}{tuple(t.shape)}".encode())
        h.update(t.numpy().tobytes() if t.dtype != torch.bfloat16 else t.view(torch.int16).numpy().tobytes())
    return h.hexdigest()[:16]


def main():                                                         # 入口
    ap = argparse.ArgumentParser()                                  # 命令行
    ap.add_argument("--epochs", type=int, default=100)              # 遍历数据的次数
    ap.add_argument("--bs", type=int, default=64)                   # batch 大小
    ap.add_argument("--lr", type=float, default=1e-4)               # 峰值学习率
    ap.add_argument("--warmup", type=int, default=1000)             # warm-up 步数
    ap.add_argument("--d", type=int, default=256)                   # token 宽度
    ap.add_argument("--n_dec", type=int, default=6)                 # 解码器层数
    ap.add_argument("--n_enc", type=int, default=2)                 # 观测编码器层数
    ap.add_argument("--p_drop", type=float, default=0.1)            # dropout
    ap.add_argument("--horizon", type=int, default=16)              # T
    ap.add_argument("--n_obs_steps", type=int, default=2)           # To
    ap.add_argument("--n_action_steps", type=int, default=8)        # Ta
    ap.add_argument("--infer_steps", type=int, default=10)          # DDIM 步数
    ap.add_argument("--state_noise", type=float, default=0.0)       # 位置噪声标准差（米），0 = 关闭，只用于训练集
    ap.add_argument("--object_names", action="store_true")          # objects / sites 元素拼上名字的 CLIP 向量
    ap.add_argument("--n_val_demos", type=int, default=2)           # 每条指令留几条示教做验证
    ap.add_argument("--split_seed", type=int, default=42)           # 训练/验证划分的随机种子
    ap.add_argument("--aug", nargs="+", default=None)               # 反事实变体文件（A′ 设施 / 物体增强，可给多个；只用于训练集），None = 不增强
    ap.add_argument("--seed", type=int, default=0)                  # 初始化与训练的随机种子
    ap.add_argument("--save_every", type=int, default=10)           # 每隔几个 epoch 保存一个 ep*.pt
    ap.add_argument("--out", default="runs/libero/tdp")             # checkpoint 目录，每个实验用新的
    ap.add_argument("--workers", type=int, default=8)               # DataLoader 进程数
    ap.add_argument("--amp", action="store_true")                   # GPU 上用 bf16 autocast
    ap.add_argument("--max_steps", type=int, default=0)             # >0：训练到这么多步就停（冒烟 / 核对用）
    ap.add_argument("--loss_trace", default=None)                   # 核对用：逐步 loss 与归一化缓冲区写成 JSON 行
    ap.add_argument("--action_space", default=None, choices=("eef_delta", "eef_target"))  # 动作标签：增量（不给时）/ 基座系目标位姿；--mix 时由配置决定
    ap.add_argument("--mix", default=None, choices=tuple(MIX_CONFIGS))  # G3b 的新采样路径（配置名），不给 = 旧路径
    args = ap.parse_args()                                          # 解析
    if args.mix:                                                    # 新路径：冲突就拒绝；按配置补上 action_space、lr_total_steps
        from cerebel.data.demogen_mix import check_args as mix_check_args
        mix_check_args(args)
    else:
        args.action_space = args.action_space or "eef_delta"        # 旧路径：与之前的默认值相同
    if os.path.exists(os.path.join(args.out, "latest.pt")):         # 不覆盖已有实验的结果
        raise SystemExit(f"{args.out} 里已有 checkpoint，请换一个 --out")
    os.makedirs(args.out, exist_ok=True)                            # 输出目录
    provenance = collect_provenance(args.out)                       # 来源信息（有未提交改动时 diff 原文存进输出目录）
    for line in provenance_lines(provenance):
        print(line, flush=True)
    torch.manual_seed(args.seed); np.random.seed(args.seed)         # 固定随机种子
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")  # 设备

    act_spec = policy_action_spec(args)                             # 动作空间（eef_delta：7 维；eef_target：10 维）
    cfg = Config(n_obs_steps=args.n_obs_steps, horizon=args.horizon, n_action_steps=args.n_action_steps,
                 action_dim=act_spec.dim)                           # 时间窗口
    segments, instructions, _ = load_segments(cfg, args.action_space)   # 只读一次数据，训练/验证共用
    kw = dict(n_val_demos=args.n_val_demos, seed=args.split_seed, object_names=args.object_names,
              segments=segments, instructions=instructions)
    train_ds = LiberoGoalTokenDataset(cfg, train=True, state_noise=args.state_noise, aug_path=args.aug, **kw)  # 训练集（可加噪声、增强）
    val_ds = LiberoGoalTokenDataset(cfg, train=False, **kw)         # 验证集（不加噪声）
    mix = None                                                      # --mix：原始训练集 + 配置要用的变体与生成示教，按样本键取数
    if args.mix:
        from cerebel.data.demogen_mix import MixSource, make_loader, normalizer_digest
        mix = MixSource(cfg, args.mix, train_ds, instructions, args.n_val_demos, args.split_seed)
        mix_ds, mix_sampler = mix.dataset(), mix.sampler(args.seed)
    provenance["data"] = data_provenance(mix.data_files() if mix else train_ds.data_files(),   # 数据版本：读过的文件的哈希、划分清单（原文存进输出目录）
                                         split_manifest(cfg, train_ds.segments, val_ds.segments, instructions), args.out)
    for line in data_log_lines(provenance["data"]):
        print(line, flush=True)
    if mix:                                                         # 顺序由 MixSampler 决定（主进程），drop_last 丢尾
        dl = make_loader(mix_ds, mix_sampler, args.bs, args.workers)
    else:
        dl = torch.utils.data.DataLoader(train_ds, args.bs, shuffle=True, num_workers=args.workers,
                                         pin_memory=True, persistent_workers=args.workers > 0, drop_last=True)  # 训练
    vdl = torch.utils.data.DataLoader(val_ds, args.bs, shuffle=False, num_workers=min(2, args.workers))  # 验证（顺序固定）

    policy = build_policy(args, cfg)                                # 构建
    policy.fit_normalizer({k: torch.from_numpy(v) for k, v in (mix.stats() if mix else train_ds.stats()).items()})  # 只用训练集的统计量（--mix 按规则）
    policy.to(dev)                                                  # 搬到 GPU
    ema = EMA(policy)                                               # 用于验证和保存的平均权重
    opt = policy.make_optimizer(lr=args.lr)                         # AdamW
    total = args.epochs * len(dl)                                   # 总步数
    if mix:                                                         # 新路径：总步数固定，与 --epochs 脱钩；--max_steps 只截短
        if total != args.lr_total_steps:
            raise SystemExit(f"--mix 要求 epochs × 每轮步数 = {args.lr_total_steps}，现在是 {args.epochs} × {len(dl)} = {total}")
        total = args.lr_total_steps
    sched = lr_scheduler(opt, total, args.warmup)                   # 学习率
    meta = {"instructions": list(instructions),                     # 指令表：编号 → 文本
            "instruction_embeddings": train_ds.instr_emb,           # [n_instr, 512]，与指令表顺序一致
            "embedding_model": train_ds.embedding_model,            # 用哪个 CLIP 模型编码的
            "action_space": {"kind": act_spec.kind, "dim": act_spec.dim, "frame": act_spec.rot_frame,   # 动作空间与坐标系
                             "rot_repr": act_spec.rot_repr},
            "provenance": provenance}                              # 来源信息（旧 checkpoint 没有）
    if args.object_names:                                           # 名字向量也存下来，评估时原样拼进元素
        meta["element_names"] = {"objects": list(OBJECT_NAMES), "sites": list(SITE_NAMES)}
        meta["name_embeddings"] = train_ds.name_emb                 # {"objects": [4, 512], "sites": [7, 512]}
    if mix:                                                         # 采样设置、数据文件与划分清单、归一化摘要、每个 epoch 的消费记录
        meta["mix"] = {**mix.settings(), "seed": args.seed, "data_files": provenance["data"]["files"],
                       "split_manifest_sha256": provenance["data"]["split_manifest_sha256"],
                       "normalizer": {**mix.settings()["normalizer"], **normalizer_digest(policy.normalizer)}, "epochs": []}
        print(f"--mix {args.mix}：" + json.dumps({k: meta["mix"][k] for k in ("action_space", "expanded", "object_aug", "q", "class_probs",
                                                                               "lr_total_steps", "windows", "units", "variants")},
                                                ensure_ascii=False) + f"  归一化 {meta['mix']['normalizer']['sha256'][:16]}", flush=True)
    print(f"params: {sum(p.numel() for p in policy.parameters()) / 1e6:.2f}M  "
          f"train windows: {len(train_ds)}  val windows: {len(val_ds)}  steps/epoch: {len(dl)}  "
          f"state_noise: {args.state_noise} m  object_names: {args.object_names}", flush=True)  # 概要
    if train_ds.var_obs72 is not None:                              # 增强概况
        nv = train_ds.n_variants
        print(f"反事实变体 {' + '.join(args.aug)}：{nv.sum()} 个，{(nv > 0).sum()}/{len(nv)} 个训练片段有变体，"
              f"每个片段 {nv.min()}~{nv.max()} 个（平均 {nv.mean():.2f}）；取到原片段的概率按窗口平均 "
              f"{np.mean(1 / (nv[train_ds.window_seg] + 1)):.2f}", flush=True)
    print("按最小范围（或常数规则）放宽的维度：" + "，".join(f"{k} {n}" for k, n in policy.normalizer.n_widened.items()), flush=True)
    for k, text in enumerate(instructions):                         # 指令表：日志里用编号指代
        print(f"  #{k:<2d} {text}", flush=True)
    trace = open(args.loss_trace, "w", buffering=1) if args.loss_trace else None   # 核对用的逐步记录
    if trace:
        trace.write(json.dumps({"buffers": {k: v.detach().cpu().double().flatten().tolist()
                                            for k, v in policy.normalizer.state_dict().items()}}) + "\n")

    step = 0                                                        # 全局步数
    for epoch in range(args.epochs):                                # 逐 epoch
        t0, losses = time.time(), []                                # 计时与 loss 记录
        if mix:                                                     # 本轮的样本键（主进程）；消费记录只计实际取到的 batch
            mix_sampler.set_epoch(epoch)
            tally = ConsumedTally()
        for batch in dl:                                            # 逐 batch
            if mix:
                kb = batch["key"].numpy()
                tally.update(kb)
            batch = to_dev(batch, dev)                              # 搬到设备
            with torch.autocast("cuda", torch.bfloat16, enabled=args.amp and dev.type == "cuda"):  # 可选混合精度
                loss = policy.compute_loss(batch)                   # 扩散 loss
            opt.zero_grad(set_to_none=True)                         # 清梯度
            loss.backward()                                         # 反传
            torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)  # 梯度裁剪
            lr_used = opt.param_groups[0]["lr"]                     # 这一步实际用的学习率（只读）
            opt.step(); sched.step(); ema.update(policy)            # 更新权重、学习率、EMA
            losses.append(loss.item()); step += 1                   # 记录
            if trace:
                rec = {"step": step, "loss": losses[-1]}
                if mix:
                    rec.update(lr=lr_used, keys=keys_sha256(kb))
                trace.write(json.dumps(rec) + "\n")
            if args.max_steps and step >= args.max_steps:           # 冒烟：到步数就停
                break
        if mix:
            meta["mix"]["epochs"].append({"epoch": epoch, **tally.summary()})
            print(f"  mix ep {epoch}：消费 {tally.n}，键序列 SHA-256 {tally.summary()['sha256'][:16]}，" + tally.describe(), flush=True)
        vl, by_instr = val_losses(ema.model, vdl, val_ds, len(instructions), dev)  # 用 EMA 权重算验证 loss
        worst = by_instr.argsort(descending=True)[:3].tolist()      # 最差的 3 条指令
        print(f"ep {epoch:4d}  train {np.mean(losses):.4f}  val {vl:.4f}  "
              f"[指令均值 {by_instr.mean():.4f}  最差 " + "  ".join(f"#{k} {by_instr[k]:.4f}" for k in worst) + "]  "
              f"lr {sched.get_last_lr()[0]:.2e}  {time.time() - t0:.0f}s", flush=True)  # 日志
        ck = {"policy": policy.state_dict(), "ema": ema.model.state_dict(), "args": vars(args), "epoch": epoch,
              "val_loss": vl, "val_loss_per_instr": by_instr.tolist(), **meta}  # checkpoint 内容
        if (epoch + 1) % args.save_every == 0:                      # 定期保留
            torch.save(ck, os.path.join(args.out, f"ep{epoch + 1:04d}.pt"))
        torch.save(ck, os.path.join(args.out, "latest.pt"))         # 最新
        if args.max_steps and step >= args.max_steps:
            break
    if trace:
        trace.write(json.dumps({"final": {"steps": step, "val": vl, "val_per_instr": by_instr.tolist(),
                                          "policy": weights_digest(policy.state_dict()),
                                          "ema": weights_digest(ema.model.state_dict())}}) + "\n")
        trace.close()


if __name__ == "__main__":                                          # 脚本入口
    main()                                                          # 运行
