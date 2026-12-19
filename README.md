# Cerebel

[中文](README_zh.md) | **English**

**Cerebel** is the *middle layer* of a hierarchical robot control system. The name comes from the cerebellum: it turns high-level intent into coordinated, precise motion.

```
High level: multimodal LLM (slow, ~1 Hz)      — understands the task, splits it into subtasks,
   │                                             picks skills, decides when the whole task is done
   │  atomic instruction (language)
   ▼
Middle layer: Cerebel (this project)          — atomic instruction + numeric object/fixture state
   ▲                                             + proprioception → actions
   │  numeric state of objects / fixtures
   │
Fast perception: pose tracker (≥10 Hz)        — continuously reports object poses
                                                 (ground truth in simulation)
```

The middle layer **never sees raw images**. Its inputs are a language instruction, numeric object/fixture state, and proprioception; images go to the high level.

## Design principles

- **Generality over benchmark success rate.** No hand-crafted special cases for particular objects or simulators. Every object uses the same representation, so any perception module that outputs object poses can be plugged in directly.
- **Clear interfaces, replaceable modules.** The high level, the middle layer and the environment are connected through fixed protocols, so users can choose their own high-level model, or swap the simulator for another one or a real robot.
- **Pretrained language encoder, not a learned ID table.** The middle layer must understand instructions that are worded differently but mean the same thing.
- **Contact sensors (tactile, force) feed the middle layer directly** in the future; semantic sensors (vision, speech) go to the high level.

## Current environment and models

- **Simulator**: [LIBERO-Goal](https://github.com/Lifelong-Robot-Learning/LIBERO) (10 tasks sharing one kitchen scene), robosuite + MuJoCo, end-effector delta control (OSC) at 20 Hz.
- **Middle layer**: a Transformer diffusion policy with a token interface — objects and fixture sites are set modalities (order-independent), fixture joints and proprioception are low-dimensional modalities, and the instruction is a frozen CLIP text embedding. It knows 11 atomic instructions (the compound task "open the top drawer and put the bowl inside" is split into two).
- **Fast perception**: simulator ground truth for now.
- **High level**: either a scripted plan (for evaluation) or an LLM through the OpenAI API, which looks at the front camera, receives the middle layer's events, picks instructions from the skill library, and makes the final call on whether the whole task is done.
- **Training data**: object and fixture state recovered by replaying the LIBERO demos frame by frame, plus counterfactual augmentation (changing task-irrelevant fixture joints or objects) so that a skill does not depend on task-irrelevant state.

## Layers and interfaces

```
High level Planner ── instruction ──▶ MiddleLayer ── motion command ──▶ control adapter ──▶ Scene
        ▲                                 │   ▲                                                │
        └───────────── event ─────────────┘   └──────── state (latest from the scene) ◀───────┘
```

- `cerebel/protocols.py` (numpy only) defines the data types (state, state spec, control spec, motion commands, events and commands) and three protocols: `Scene` (environment), `Planner` (high level) and `MiddleLayer`. Any implementation that satisfies a protocol can be swapped in.
- `cerebel/control.py`: the control adapter turns the middle layer's motion commands into the environment's control commands (scales, gripper conventions). Unsupported combinations raise; out-of-range commands are counted, not clipped.
- State has a single source, the environment: the run loop holds the latest state returned by the scene.
- Dependency rules are enforced by a test (`tests/test_layering.py`): the protocols, the control adapter, the runtime and the high level do not depend on LIBERO, the training data or ROS. LIBERO only appears under `cerebel/envs/libero/` and is loaded on demand. ROS2 will be added later as one replaceable transport layer, not part of the core.

## Installation

The environment is locked: `environment.yml` (conda: Python 3.10.22 + exact pip versions) and `requirements.lock.txt` (the same pip packages) are the exact versions the code is verified with.

```bash
conda env create -n cerebel -f environment.yml   # Python 3.10.22 + all pip packages at their exact versions
conda activate cerebel
pip install -e . --no-deps                       # editable install of cerebel itself; the lock file decides the versions
```

- Without conda: in a Python 3.10 environment, `pip install -r requirements.lock.txt && pip install -e . --no-deps`.
- PyTorch 2.10.0 comes from PyPI, whose Linux build ships CUDA 12.8; no extra index is needed. Other CUDA versions (`--index-url https://download.pytorch.org/whl/cuXXX`) are a different build and are not guaranteed to reproduce results bit for bit.
- `pyproject.toml` lists the dependencies with loose lower bounds (`pip install -e ".[libero,train,upper,dev]"`), for using cerebel inside another environment; exact versions come from the lock files.
- Data paths are relative to the project root; set `CEREBEL_ROOT` to use another root.
- After rebuilding, check the environment with `python -m cerebel.runtime`, `pytest tests/`, and the verification tools below (`run_golden.sh` / `train_smoke.sh` compared with references recorded on a known-good environment).

Notes:
- Messages like `robosuite WARNING: No private macro file found` and `Local assets not found. Downloading...` can be ignored; the first LIBERO import may ask for a dataset path in the terminal — just press Enter.
- Use `python -u` when redirecting output to a file, otherwise logs are buffered.
- The LLM high level reads the key only from the environment variable `OPENAI_API_KEY`; never put it in code or commit it.
- If pytest fails at startup because of a third-party plugin, set `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1`.

## Data pipeline

```bash
# The utexas Box links in LIBERO's official download script are dead; use the HuggingFace mirror
hf download yifengzhu-hf/LIBERO-datasets --repo-type dataset --include "libero_goal/*" --local-dir data/LIBERO-datasets

python scripts/extract_states.py         # replay the demos frame by frame; extract object / fixture / robot state
python scripts/verify_extraction.py      # verify the extraction against independent sources (XML text, raw records)
python scripts/compute_split_points.py   # split point of the compound task (first frame where the top drawer's open predicate holds)
python scripts/encode_instructions.py    # CLIP embeddings: instructions, paraphrases, element names
python scripts/compute_start_regions.py  # start region of each instruction (for repositioning between skills)
python -u scripts/augment_fixtures.py    # counterfactual fixture-joint augmentation
python -u scripts/augment_objects.py     # object-state augmentation
python -m cerebel.data.libero_goal       # dataset self-check
```

The raw LIBERO hdf5 files **do not contain object poses**, only images and robot state; object and fixture state is read after setting the simulator state at every frame (open-loop replay of the demo actions accumulates error). Fixture placement (cabinet, stove, wine rack) is not in the simulator state either: each demo's recorded placement lives only in its `model_file` and must be restored before replay.

## Training and evaluation

```bash
python -u scripts/train_libero.py --out runs/libero/names_aug_objaug --object_names \
    --aug data/cerebel/libero_goal_states_aug.hdf5 data/cerebel/libero_goal_states_objaug.hdf5
python -u scripts/eval_libero.py --ckpt runs/libero/names_aug_objaug/ep0100.pt   # per-instruction evaluation: success rate, confusion matrix, videos
```

## Task chains and the LLM high level

```bash
python -m cerebel.runtime                # runtime self-check (fake environment + fake policy)
python -u scripts/run_chain.py --ckpt runs/libero/names_aug_objaug/ep0100.pt --chain C3 --reposition   # scripted high level issues two instructions in turn

export OPENAI_API_KEY=...
python -m cerebel.upper                  # high-level self-check (offline)
python -u scripts/run_upper.py --ckpt runs/libero/names_aug_objaug/ep0100.pt --chain C3 --reposition --episodes 5
python -u scripts/chat_upper.py          # interactive mode: type goals in the terminal; the high level picks skills and drives the arm (--no_show: no window)
```

`--reposition` moves the arm to the next skill's start region before switching skills. In interactive mode the scene keeps its state between goals; commands are `/reset [n]`, `/state`, `/help`, `/quit`. It raises LIBERO's step limit and is for demos only.

## Observation and actions

The 72-dim observation (`cerebel.obs.libero_goal.build_obs`) uses one uniform format for every object:

| Index | Content |
|---|---|
| 0–35 | 4 objects, object *i* occupies [9i, 9i+9): position 3 + 6D orientation 6 |
| 36–56 | 7 site positions: cabinet top, top/middle/bottom drawer regions, stove cook region, stove body, wine rack |
| 57–60 | Fixture joints: top, middle, bottom drawer, stove knob |
| 61–63 | End-effector position |
| 64–69 | End-effector 6D orientation |
| 70–71 | Gripper finger positions |

- **6D orientation** = the first two columns of the rotation matrix: continuous and unique, unlike quaternions (±q double cover and jumps).
- **Token interface**: the 72 dims are split into objects (set), sites (set), fixture, proprio and instruction; each feature is normalized, with set elements sharing statistics.
- **Actions** (7-dim): Δposition 3 + Δorientation (axis-angle) 3 + gripper 1 (-1 open, +1 close). These are deltas, not absolute positions.

## Project layout

```
cerebel/
├── src/cerebel/
│   ├── protocols.py        # data types and protocols: Scene, Planner, MiddleLayer
│   ├── control.py          # control adapter: motion command → environment control command
│   ├── runtime/            # middle layer Cerebel, stall detection, repositioning, run loop
│   ├── upper/              # high level: scripted (ScriptedPlanner) and LLM (LLMPlanner), model clients, the high level's camera view
│   ├── obs/                # observation definition (shared by the runtime and the training data)
│   ├── policies/           # Transformer diffusion policy and its normalizer; rebuilding a policy from a checkpoint
│   ├── data/               # training datasets (LIBERO-Goal; Push-T, legacy)
│   ├── evaluation/         # task-chain definitions, diagnostic observation transforms, evaluation metrics, failure classification
│   ├── interface/          # any sensor modality → tokens
│   └── envs/
│       ├── libero/         # LIBERO-Goal scene (Scene implementation), object tables, fixture placement, offline-tool entry point
│       └── render.py       # video recording
├── scripts/                # data pipeline, training, evaluation, task chains, LLM high level, interactive mode, analysis; refactor/ holds the verification tools for code changes
├── tests/                  # unit tests: python tests/<file>.py or pytest tests/
├── runs/                   # checkpoints and logs, not tracked by git
├── data/                   # not tracked by git
└── third_party/            # official repos, reference only, not tracked by git
```

## Tests and verification

```bash
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 pytest tests/      # unit tests (some need LIBERO and the data)
scripts/refactor/run_golden.sh <dir>                # when changing code: per-step digests (hashes of actions and states), compared with the previous code
scripts/refactor/train_smoke.sh <dir>               # when changing code: per-step loss and weight digests of a short training run
python -m ruff check .                              # static check (pyflakes rules only: undefined names, unused imports, ...; no formatter)
```

## Push-T (legacy)

The Push-T parts — `cerebel/data/pusht.py`, `cerebel/policies/diffusion/unet.py`, `scripts/train_pusht.py`, `scripts/eval_ckpt.py` — are kept only to reproduce early results of the Transformer diffusion policy. They are not on the main line.

## Next steps

- ROS2 transport layer: the core does not depend on ROS; the bridge runs in a separate process.
- Experiments: give the middle layer only the "object to manipulate" and "target location" chosen by the high level vs. all objects; robustness to perception noise; paraphrased instructions; skill–object combinations not seen in training.
