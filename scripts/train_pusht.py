"""Train the Transformer Diffusion Policy on Push-T.

Examples:
    python scripts/train_pusht.py --zarr data/pusht/pusht/pusht_cchi_v7_replay.zarr --obs image,agent_pos
    python scripts/train_pusht.py --zarr ... --obs keypoint,agent_pos        # same network, different sensors
    python scripts/train_pusht.py --zarr ... --obs image,agent_pos --eval_every 50   # needs the diffusion_policy repo on PYTHONPATH
"""
import argparse, math, os, time, collections                       # stdlib helpers
import numpy as np                                                  # arrays
import torch                                                        # tensors
from cerebel.interface import ModalitySpec                          # sensor interface
from cerebel.policies.diffusion import TransformerDiffusionPolicy, EMA  # our policy
from cerebel.data.pusht import PushTDataset                         # Push-T loader

SPECS = {                                                           # every modality Push-T can offer
    "image": ModalitySpec("image", "image", (3, 96, 96), grid=4, crop=(84, 84)),  # 16 tokens per frame
    "agent_pos": ModalitySpec("agent_pos", "lowdim", (2,)),         # 1 token per frame
    "keypoint": ModalitySpec("keypoint", "set", (9, 2)),            # 9 tokens per frame, order-free
}


def cosine_lr(step, total, warmup):                                 # linear warm-up then cosine decay
    if step < warmup:                                               # warm-up phase
        return (step + 1) / warmup                                  # 0 -> 1
    p = (step - warmup) / max(1, total - warmup)                    # progress after warm-up
    return 0.5 * (1 + math.cos(math.pi * min(1.0, p)))              # 1 -> 0


def to_dev(batch, dev):                                             # move a nested batch to the device
    return {"obs": {k: v.to(dev, non_blocking=True) for k, v in batch["obs"].items()},  # observations
            "action": batch["action"].to(dev, non_blocking=True)}   # actions


def make_env(obs_keys):                                             # pick the official env that provides these sensors
    if "image" in obs_keys:                                         # image observations requested
        from diffusion_policy.env.pusht.pusht_image_env import PushTImageEnv  # returns {"image", "agent_pos"}
        return PushTImageEnv(render_size=96)                        # 96x96 observations, same as the dataset
    from diffusion_policy.env.pusht.pusht_keypoints_env import PushTKeypointsEnv  # returns a flat 40-d vector
    return PushTKeypointsEnv(render_size=96)                        # all 9 keypoints visible by default


def env_obs_to_dict(o):                                             # convert any env observation into named sensors
    if isinstance(o, dict):                                         # image env already returns a dict
        return o                                                    # {"image": (3,96,96), "agent_pos": (2,)}
    # keypoint env layout: [9 block keypoints (18), agent position (2), visibility mask (20)]
    return {"keypoint": o[:18].reshape(9, 2),                       # same (9, 2) layout as the zarr "keypoint" array
            "agent_pos": o[18:20]}                                  # agent position, same as zarr state[:, :2]


@torch.no_grad()
def eval_env(policy, args, dev, max_steps=300):                     # roll out in the official Push-T env
    try:                                                            # the env lives in the diffusion_policy repo
        make_env(args.obs)                                          # probe that the env can be imported
    except ImportError:                                             # repo not on PYTHONPATH
        print("[eval] diffusion_policy not importable, skipping env eval")  # tell the user
        return None                                                 # no score
    policy.eval()                                                   # eval mode (center crop, no dropout)
    scores, successes = [], []                                      # max coverage and success flag per episode
    for ep in range(args.eval_episodes):                            # fixed test seeds
        env = make_env(args.obs)                                    # fresh env for every episode
        env.seed(100000 + ep)                                       # same seeds as the DP paper's test set
        o = env_obs_to_dict(env.reset())                            # first observation as a sensor dict
        hist = collections.deque([o] * args.n_obs_steps, maxlen=args.n_obs_steps)  # pad history with the first frame
        best, steps, done = 0.0, 0, False                           # episode state
        while steps < max_steps and not done:                       # until timeout or success
            obs = {k: torch.from_numpy(np.stack([h[k] for h in hist]))[None].float().to(dev) for k in args.obs}  # (1, To, ...)
            acts = policy.predict_action(obs)["action"][0].cpu().numpy()  # (Ta, 2)
            for a in acts:                                          # execute the chunk open-loop
                o, r, done, _ = env.step(a)                         # step the simulator
                hist.append(env_obs_to_dict(o))                     # update history
                best, steps = max(best, r), steps + 1               # track best coverage
                if done or steps >= max_steps:                      # stop early
                    break                                           # leave the chunk
        scores.append(best)                                         # record episode score
        successes.append(done)                                      # the env sets done=True only when coverage passes the threshold
        env.close()                                                 # release the renderer
    policy.train()                                                  # back to training mode
    return float(np.mean(scores)), float(np.mean(successes))        # (mean max-coverage, success rate)


def main():                                                         # entry point
    ap = argparse.ArgumentParser()                                  # CLI
    ap.add_argument("--zarr", required=True)                        # path to pusht_cchi_v7_replay.zarr
    ap.add_argument("--obs", default="image,agent_pos")             # comma-separated modalities
    ap.add_argument("--epochs", type=int, default=300)              # passes over the data
    ap.add_argument("--bs", type=int, default=64)                   # batch size
    ap.add_argument("--lr", type=float, default=1e-4)               # peak learning rate
    ap.add_argument("--warmup", type=int, default=1000)             # warm-up steps (transformers need it)
    ap.add_argument("--d", type=int, default=256)                   # token width
    ap.add_argument("--n_dec", type=int, default=6)                 # decoder layers
    ap.add_argument("--n_enc", type=int, default=2)                 # obs encoder layers
    ap.add_argument("--p_drop", type=float, default=0.1)            # dropout in attention/FFN
    ap.add_argument("--horizon", type=int, default=16)              # T
    ap.add_argument("--n_obs_steps", type=int, default=2)           # To
    ap.add_argument("--n_action_steps", type=int, default=8)        # Ta
    ap.add_argument("--infer_steps", type=int, default=10)          # DDIM steps
    ap.add_argument("--eval_every", type=int, default=0)            # epochs between env evals (0 = off)
    ap.add_argument("--eval_episodes", type=int, default=20)        # episodes per env eval
    ap.add_argument("--out", default="runs/pusht_tdp")              # checkpoint dir
    ap.add_argument("--workers", type=int, default=8)               # dataloader workers
    ap.add_argument("--amp", action="store_true")                   # bf16 autocast on GPU
    args = ap.parse_args()                                          # parse
    args.obs = tuple(args.obs.split(","))                           # list of modality names
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")  # device
    os.makedirs(args.out, exist_ok=True)                            # output dir

    kw = dict(obs_keys=args.obs, horizon=args.horizon, n_obs_steps=args.n_obs_steps, n_action_steps=args.n_action_steps)  # dataset args
    train_ds, val_ds = PushTDataset(args.zarr, train=True, **kw), PushTDataset(args.zarr, train=False, **kw)  # split by episode
    dl = torch.utils.data.DataLoader(train_ds, args.bs, shuffle=True, num_workers=args.workers,
                                     pin_memory=True, persistent_workers=args.workers > 0, drop_last=True)  # train loader
    vdl = torch.utils.data.DataLoader(val_ds, args.bs, num_workers=min(2, args.workers))  # val loader

    policy = TransformerDiffusionPolicy([SPECS[k] for k in args.obs], act_dim=2, n_obs_steps=args.n_obs_steps,
                                        horizon=args.horizon, n_action_steps=args.n_action_steps, d=args.d,
                                        n_enc=args.n_enc, n_dec=args.n_dec, p_drop=args.p_drop,
                                        num_infer_steps=args.infer_steps)  # build
    policy.fit_normalizer({k: torch.from_numpy(v) for k, v in train_ds.stats().items()})  # min-max from train split
    policy.to(dev)                                                  # move to GPU
    ema = EMA(policy)                                               # averaged copy for evaluation
    opt = policy.make_optimizer(lr=args.lr)                         # AdamW
    total = args.epochs * len(dl)                                   # total optimizer steps
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: cosine_lr(s, total, args.warmup))  # LR schedule
    print(f"params: {sum(p.numel() for p in policy.parameters()) / 1e6:.2f}M  train windows: {len(train_ds)}")  # summary

    step = 0                                                        # global step
    for epoch in range(args.epochs):                                # epochs
        t0, losses = time.time(), []                                # timing and loss log
        for batch in dl:                                            # mini-batches
            batch = to_dev(batch, dev)                              # to device
            with torch.autocast("cuda", torch.bfloat16, enabled=args.amp and dev.type == "cuda"):  # optional mixed precision
                loss = policy.compute_loss(batch)                   # diffusion loss
            opt.zero_grad(set_to_none=True)                         # clear grads
            loss.backward()                                         # backprop
            torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)  # guard against spikes
            opt.step(); sched.step(); ema.update(policy)            # update weights, LR and EMA
            losses.append(loss.item()); step += 1                   # log
        with torch.no_grad():                                       # validation loss with the EMA model
            ema.model.eval()                                        # eval mode
            vl = np.mean([ema.model.compute_loss(to_dev(b, dev)).item() for b in vdl]) if len(val_ds) else float("nan")  # mean val loss
        msg = f"ep {epoch:4d}  train {np.mean(losses):.4f}  val {vl:.4f}  lr {sched.get_last_lr()[0]:.2e}  {time.time() - t0:.0f}s"  # log line
        if args.eval_every and (epoch + 1) % args.eval_every == 0:  # periodic rollout
            res = eval_env(ema.model, args, dev)                    # (mean max coverage, success rate)
            if res is not None:                                     # env available
                msg += f"  env {res[0]:.3f}  succ {res[1]:.0%}"     # append both metrics
                torch.save({"policy": policy.state_dict(), "ema": ema.model.state_dict(), "args": vars(args),
                            "epoch": epoch, "env_score": res[0], "success": res[1]},
                           os.path.join(args.out, f"ep{epoch + 1:04d}.pt"))  # keep a checkpoint at every eval
        print(msg, flush=True)                                      # print
        torch.save({"policy": policy.state_dict(), "ema": ema.model.state_dict(), "args": vars(args), "epoch": epoch},
                   os.path.join(args.out, "latest.pt"))             # checkpoint


if __name__ == "__main__":                                          # script entry
    main()                                                          # run