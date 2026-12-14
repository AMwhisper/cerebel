"""Smoke tests on synthetic data: shapes, learning, missing sensors, permutation invariance, Push-T loader."""
import os, sys, tempfile                                            # stdlib
import numpy as np                                                  # arrays
import torch                                                        # tensors
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # import package from repo root
from transformer_dp import ModalitySpec, TransformerDiffusionPolicy, EMA  # under test
from transformer_dp.pusht_dataset import PushTDataset               # under test

torch.manual_seed(0)                                                # reproducible
SPECS = [ModalitySpec("image", "image", (3, 32, 32), grid=2, crop=(28, 28)),  # tiny image
         ModalitySpec("agent_pos", "lowdim", (2,)),                 # vector
         ModalitySpec("keypoint", "set", (5, 2))]                   # point set
B, To, T, Ta, Da = 8, 2, 8, 4, 2                                    # sizes


def make_policy(**kw):                                              # small model for CPU
    p = TransformerDiffusionPolicy(SPECS, Da, To, T, Ta, d=64, n_head=4, n_enc=1, n_dec=2, p_drop=0.0, **kw)  # build
    p.fit_normalizer({"action": torch.rand(100, Da) * 10, "agent_pos": torch.rand(100, 2) * 500, "keypoint": torch.rand(100, 2)})  # fake stats
    return p                                                        # policy


def make_obs(n=B):                                                  # random observations
    return {"image": torch.rand(n, To, 3, 32, 32), "agent_pos": torch.rand(n, To, 2) * 500, "keypoint": torch.rand(n, To, 5, 2)}  # dict


def test_shapes():                                                  # predict_action output sizes
    p = make_policy().eval()                                        # eval mode
    out = p.predict_action(make_obs())                              # run
    assert out["action_pred"].shape == (B, T, Da)                   # full chunk
    assert out["action"].shape == (B, Ta, Da)                       # executed slice
    assert torch.isfinite(out["action_pred"]).all()                 # no NaN


def test_missing_modality():                                        # drop a sensor entirely, or per sample
    p = make_policy().eval()                                        # eval mode
    obs = make_obs(); del obs["image"]                              # robot without camera
    assert torch.isfinite(p.predict_action(obs)["action"]).all()    # still works
    only = {"agent_pos": make_obs()["agent_pos"]}                   # just one sensor
    assert torch.isfinite(p.predict_action(only)["action"]).all()   # still works
    valid = {"keypoint": torch.tensor([True, False] * (B // 2))}    # half the batch lacks keypoints
    batch = {"obs": make_obs(), "action": torch.rand(B, T, Da) * 10}  # training batch
    assert torch.isfinite(p.compute_loss(batch, valid))             # loss finite with per-sample masks


def test_keypoint_permutation_invariance():                         # set tokens: order must not matter
    p = make_policy().eval()                                        # deterministic
    obs = make_obs(2)                                               # two samples
    perm = torch.randperm(5)                                        # shuffle keypoints
    obs2 = dict(obs, keypoint=obs["keypoint"][:, :, perm])          # permuted copy
    g1, g2 = torch.Generator().manual_seed(1), torch.Generator().manual_seed(1)  # same sampling noise
    a1 = p.predict_action(obs, generator=g1)["action_pred"]         # original order
    a2 = p.predict_action(obs2, generator=g2)["action_pred"]        # shuffled order
    assert torch.allclose(a1, a2, atol=1e-4), (a1 - a2).abs().max()  # identical actions


def test_learns():                                                  # loss should drop on a learnable mapping
    p = make_policy()                                               # train mode
    opt = p.make_optimizer(lr=1e-3)                                 # fast LR for the test
    ema = EMA(p)                                                    # exercise EMA too
    obs = make_obs(64)                                              # fixed dataset
    act = (obs["agent_pos"][:, -1:, :] / 50).repeat(1, T, 1) + torch.linspace(0, 1, T)[None, :, None]  # action depends on obs
    first, last = None, None                                        # loss log
    for i in range(300):                                            # short training
        loss = p.compute_loss({"obs": obs, "action": act})          # diffusion loss
        opt.zero_grad(); loss.backward(); opt.step(); ema.update(p)  # update
        first = loss.item() if i == 0 else first                    # initial loss
        last = loss.item() if last is None else 0.9 * last + 0.1 * loss.item()  # smoothed loss
    print(f"loss {first:.3f} -> {last:.3f}")                        # report
    assert last < 0.5 * first                                       # clearly learning
    p.eval()                                                        # check sample quality
    pred = p.predict_action({k: v[:16] for k, v in obs.items()})["action_pred"]  # sample
    err = (pred - act[:16]).abs().mean().item()                     # mean abs error in raw units
    print(f"sample mean abs error {err:.3f} (action range ~10)")    # report
    assert err < 1.5                                                # roughly right


def test_state_dict_roundtrip():                                    # normalizer buffers survive save/load
    p = make_policy()                                               # fitted
    q = TransformerDiffusionPolicy(SPECS, Da, To, T, Ta, d=64, n_head=4, n_enc=1, n_dec=2)  # unfitted twin
    q.load_state_dict(p.state_dict())                               # load
    x = torch.rand(3, 2)                                            # probe
    assert torch.allclose(p.normalizer.normalize("action", x), q.normalizer.normalize("action", x))  # same mapping


def test_pusht_dataset():                                           # loader on a fake zarr with the real layout
    import zarr                                                     # zarr v2
    d = tempfile.mkdtemp()                                          # temp dir
    path = os.path.join(d, "fake.zarr")                             # store path
    root = zarr.open(path, "w")                                     # create
    N = 120                                                         # frames
    root["data/img"] = np.random.randint(0, 255, (N, 96, 96, 3), dtype=np.uint8)  # images
    root["data/state"] = np.random.rand(N, 5).astype(np.float32) * 512  # states
    root["data/keypoint"] = np.random.rand(N, 9, 2).astype(np.float32) * 512  # keypoints
    root["data/action"] = np.random.rand(N, 2).astype(np.float32) * 512  # actions
    root["meta/episode_ends"] = np.array([30, 70, 120])             # three episodes
    ds = PushTDataset(path, obs_keys=("image", "agent_pos", "keypoint"), val_ratio=0.0)  # all train
    s = ds[0]                                                       # first window (padded before)
    assert s["obs"]["image"].shape == (2, 3, 96, 96) and s["obs"]["image"].max() <= 1  # CHW in [0, 1]
    assert s["obs"]["keypoint"].shape == (2, 9, 2) and s["action"].shape == (16, 2)  # sizes
    assert torch.equal(s["obs"]["agent_pos"][0], s["obs"]["agent_pos"][1])  # first frame repeated as padding
    assert len(ds) == sum(e - s_ - 16 + 7 + 1 + 1 for s_, e in [(0, 30), (30, 70), (70, 120)])  # window count
    st = ds.stats()                                                 # normalizer stats
    assert st["keypoint"].shape[-1] == 2                            # pooled per (x, y)


if __name__ == "__main__":                                          # run without pytest
    for name, fn in list(globals().items()):                        # every test function
        if name.startswith("test_"):                                # by prefix
            fn(); print("ok", name)                                 # run and report
