"""Push-T replay buffer (pusht_cchi_v7_replay.zarr from the Diffusion Policy release) as sequence samples.

zarr layout:
    data/img       (N, 96, 96, 3) uint8
    data/state     (N, 5)  [agent_x, agent_y, block_x, block_y, block_angle]
    data/keypoint  (N, 9, 2) block keypoints
    data/action    (N, 2)  target agent position
    meta/episode_ends (E,) exclusive end index of each episode
Windows that run past an episode edge are padded by repeating the first / last frame.
"""
import numpy as np                                                  # arrays
import torch                                                        # tensors
import zarr                                                         # replay buffer format


class PushTDataset(torch.utils.data.Dataset):                       # yields {'obs': {...}, 'action': ...}
    def __init__(self, path, obs_keys=("image", "agent_pos"), horizon=16, n_obs_steps=2,
                 n_action_steps=8, val_ratio=0.02, train=True, seed=42):
        root = zarr.open(path, "r")                                 # open read-only
        self.obs_keys = obs_keys                                    # which modalities to serve
        self.action = root["data/action"][:].astype(np.float32)     # (N, 2)
        state = root["data/state"][:].astype(np.float32)            # (N, 5)
        self.src = {"agent_pos": state[:, :2]}                      # agent position
        if "image" in obs_keys:                                     # only load images when needed (RAM)
            self.src["image"] = root["data/img"][:]                 # (N, 96, 96, 3) uint8
        if "keypoint" in obs_keys:                                  # block keypoints as an unordered set
            self.src["keypoint"] = root["data/keypoint"][:].astype(np.float32)  # (N, 9, 2)
        ends = root["meta/episode_ends"][:]                         # episode boundaries
        starts = np.concatenate([[0], ends[:-1]])                   # episode starts
        E = len(ends)                                               # episode count
        rng = np.random.default_rng(seed)                           # reproducible split
        n_val = max(1, int(round(E * val_ratio))) if val_ratio > 0 else 0  # validation episodes
        val = np.zeros(E, bool)                                     # mask of validation episodes
        val[rng.choice(E, n_val, replace=False)] = True             # pick them
        keep = ~val if train else val                               # episodes for this split
        self.T, self.To = horizon, n_obs_steps                      # sizes
        pad_before, pad_after = n_obs_steps - 1, n_action_steps - 1  # allowed padding at the edges
        self.idx = []                                               # (window_start, ep_start, ep_end)
        for s, e, k in zip(starts, ends, keep):                     # every episode
            if not k:                                               # not in this split
                continue                                            # skip
            for i in range(s - pad_before, e - horizon + pad_after + 1):  # all valid window starts
                self.idx.append((i, s, e))                          # store
        self.episode_ranges = [(s, e) for s, e, k in zip(starts, ends, keep) if k]  # used for stats

    def stats(self):                                                # raw arrays for fitting the normalizer
        rows = np.concatenate([np.arange(s, e) for s, e in self.episode_ranges])  # frames of this split
        out = {"action": self.action[rows], "agent_pos": self.src["agent_pos"][rows]}  # vector data
        if "keypoint" in self.src:                                  # keypoints: normalize per (x, y)
            out["keypoint"] = self.src["keypoint"][rows].reshape(-1, 2)  # all points pooled
        return out                                                  # dict key -> array

    def __len__(self):                                              # number of windows
        return len(self.idx)                                        # count

    def _window(self, arr, i, s, e, n):                             # n frames starting at i, clamped to [s, e)
        rows = np.clip(np.arange(i, i + n), s, e - 1)               # edge padding by index clamping
        return arr[rows]                                            # (n, ...)

    def __getitem__(self, j):                                       # one training sample
        i, s, e = self.idx[j]                                       # window start and episode bounds
        obs = {}                                                    # observation dict
        for k in self.obs_keys:                                     # requested modalities
            x = self._window(self.src[k], i, s, e, self.To)         # (To, ...)
            if k == "image":                                        # HWC uint8 -> CHW float [0, 1]
                x = np.moveaxis(x, -1, 1).astype(np.float32) / 255.0  # (To, 3, 96, 96)
            obs[k] = torch.from_numpy(np.ascontiguousarray(x))      # tensor
        act = torch.from_numpy(self._window(self.action, i, s, e, self.T))  # (T, 2)
        return {"obs": obs, "action": act}                          # sample
