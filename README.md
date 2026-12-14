# Cerebel

[中文](README_zh.md) | **English**

**Cerebel** is the *middle layer* of a hierarchical robot control system. The name comes from the cerebellum: it turns high-level intent into coordinated, precise motion.

```
High level: multimodal LLM (slow, ~1 Hz)      — understands the task, splits it into subtasks,
   │                                             picks targets, decides when a subtask is done
   │  atomic instruction (language) + target
   ▼
Fast perception: pose tracker (≥10 Hz)        — continuously reports object poses
   │                                             (ground truth in simulation)
   │  numeric state of objects / fixtures
   ▼
Middle layer: Cerebel (this project)          — atomic instruction + numeric state + proprioception → actions
   │
   ▼
Robot
```

The middle layer **never sees raw images**. Its inputs are a language instruction, numeric object/fixture state, and proprioceptive sensors.

## Design principles

- **Generality over benchmark success rate.** No hand-crafted special cases for particular objects or simulators. Every object uses the same representation, so any perception module that outputs object poses can be plugged in directly.
- **Clear interfaces, replaceable modules.** The high level, fast perception and the middle layer are connected through fixed interfaces. The long-term goal is an open robot ecosystem where users can choose their own high-level model.
- **Pretrained language encoder, not a learned ID table.** The middle layer must understand instructions that are worded differently but mean the same thing.
- **Contact sensors (tactile, force) feed the middle layer directly** in the future; semantic sensors (vision, speech) go to the high level.

## Status

Currently built on **LIBERO-Goal** (10 tasks sharing one scene), with a diffusion policy (DDPM + 1D conditional U-Net) as the action model.

- [x] Environment setup, scene exploration, data download, state extraction by replay, data statistics
- [x] Generic 72-dim observation, splitting of compound task 3, windowed dataset, packaged as `src/cerebel/`
- [ ] Precompute CLIP text embeddings for the 11 atomic instructions (512-dim, frozen)
- [ ] `policy.py`: FiLM conditioning = diffusion step 256 + observation 2×72 + instruction 512
- [ ] `train.py`, `evaluate.py` (evaluation builds the same 72-dim observation online in the environment)
- [ ] Compound task chaining: the high level issues two atomic instructions and the middle layer executes task 3 step by step

## Installation

```bash
conda create -n cerebel python=3.10
conda activate cerebel
# Install PyTorch, h5py, numpy, and LIBERO (see third_party/LIBERO or the official repo)
pip install -e .          # editable install; code changes take effect without reinstalling
```

Notes:
- Messages like `robosuite WARNING: No private macro file found` and `Local assets not found. Downloading...` can be ignored.
- The first LIBERO import may ask for a dataset path in the terminal; just press Enter.
- Use `python -u` when redirecting output to a file, otherwise logs are buffered.

## Data pipeline

```bash
# The utexas Box links in LIBERO's official download script are dead; use the HuggingFace mirror
hf download yifengzhu-hf/LIBERO-datasets --repo-type dataset --include "libero_goal/*" --local-dir data/LIBERO-datasets

python scripts/extract_states.py   # replay ~500 demos frame by frame and extract object/fixture/robot state
python scripts/analyze_states.py   # statistics: episode length, object displacement, tilt, fixture joints
python -m cerebel.data.libero_goal # dataset self-check
```

The raw LIBERO hdf5 files **do not contain object poses**, only images and robot state. Object and fixture state has to be recovered by replaying the 79-dim simulator `states` with `set_init_state` at every frame (open-loop replay of actions accumulates error). The correct training pair is `states[t]` ↔ `actions[t]`; the end-effector consistency error after re-alignment is 0.47–0.76 mm across all 10 tasks.

## Observation and actions

The 72-dim observation (`cerebel.data.libero_goal.build_obs`) uses one uniform format for every object:

| Index | Content |
|---|---|
| 0–35 | 4 objects, object *i* occupies [9i, 9i+9): position 3 + 6D orientation 6 |
| 36–56 | 7 site positions: cabinet top, top/middle/bottom drawer regions, stove cook region, stove body, wine rack |
| 57–60 | Fixture joints: top, middle, bottom drawer, stove knob |
| 61–63 | End-effector position |
| 64–69 | End-effector 6D orientation |
| 70–71 | Gripper finger positions (~0–0.04, 0.04 = fully open) |

- **6D orientation** = the first two columns of the rotation matrix: continuous and unique, unlike quaternions (±q double cover and jumps). Objects tilt a lot (99th percentile: bowl 27°, cream cheese 36°, wine bottle 66°), so yaw alone is not enough.
- **Normalization**: MinMax to [-1, 1]; dimensions with range < 1e-4 are treated as constant.
- **Actions** (7-dim, OSC controller): Δposition 3 + Δorientation (axis-angle) 3 + gripper 1 (-1 open, +1 close). These are **deltas**, not absolute positions.

## Instructions

Task 3, "open the top drawer and put the bowl inside", is a compound task. It is split when the top drawer first reaches 90% of its final opening in that episode, into "open the top drawer of the cabinet" and "put the bowl in the top drawer of the cabinet".

Result: **11 atomic instructions, 550 segments, 59,878 training windows.**

## Project layout

```
cerebel/
├── pyproject.toml
├── src/cerebel/
│   ├── config.py              # hyperparameters; data paths are relative to the project root
│   ├── interface/modality.py  # ModalitySpec: any sensor modality → tokens
│   ├── policies/diffusion/
│   │   ├── policy.py          # Transformer diffusion policy, EMA
│   │   ├── transformer.py     # Transformer denoiser
│   │   ├── scheduler.py       # cosine DDPM schedule (training) + DDIM sampler (inference)
│   │   └── unet.py            # 1D conditional U-Net
│   └── data/
│       ├── libero_goal.py     # 72-dim observation, quaternion → 6D, task-3 split, windowed dataset
│       ├── pusht.py           # Push-T dataset
│       └── normalizer.py      # per-key min-max normalizer
├── scripts/
│   ├── extract_states.py      # replay raw demos and extract object/fixture/robot state
│   ├── analyze_states.py      # data statistics
│   ├── train_pusht.py         # train the Transformer diffusion policy on Push-T
│   └── eval_ckpt.py           # evaluate Push-T checkpoints over many episodes
├── tests/                     # unit tests: python tests/<file>.py
├── test/                      # exploration and verification scripts
├── runs/                      # checkpoints and logs, not tracked by git (runs/pusht/: Push-T baseline)
├── data/                      # not tracked by git
└── third_party/               # LIBERO and diffusion_policy official repos, reference only, not tracked by git
```

## Planned experiments

- **Scheme A vs. B**: give the middle layer all objects vs. only two slots ("object to manipulate" and "target location") chosen by the high level — tests whether the hierarchical split works.
- **Perception noise**: add noise to ground-truth poses, including random orientation flips that mimic symmetric objects — tests robustness to perception errors.
- **Paraphrased instructions** — tests language generalization.
- **Unseen skill–object combinations** (e.g. "put the cream cheese on the stove") — tests skill reuse.
