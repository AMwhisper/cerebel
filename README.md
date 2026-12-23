# Cerebel

[中文](README_zh.md) | **English**

**Cerebel is the middle layer of a hierarchical robot control system.**
Named after the cerebellum, it turns language instructions into coordinated motion
using numeric scene state and proprioception.

[Installation](#installation) · [Training and evaluation](#training-and-evaluation) ·
[Skill learning](#proposed-architecture-for-skill-learning) · [Project notes in Chinese](docs/README.md)

## Current architecture

For “open the top drawer and put the bowl inside,” the planner issues two instructions.
Cerebel executes each one and reports events such as completion or a stall.
The planner decides whether the **whole task** is complete.

```mermaid
flowchart LR
    P["Planner"] -->|Instruction| M["Cerebel"]
    M -->|Event| P
    M -->|Motion| A["Control adapter"]
    A --> S["Simulator"]
    S -->|Numeric state| M
```

The vision-language planner can inspect camera images. **Cerebel never receives raw images.**
Fast perception supplies the spatial information needed to guide motion, a design
inspired by the dorsal visual stream. The simulator currently supplies this state
directly. The design targets pose updates at 10 Hz or faster, while the planner
can check progress about once a second and react to events between checks.

### Design principles

- **Use a common representation.** Every object has the same pose format. Avoid rules specific to a particular object or benchmark.
- **Keep modules replaceable.** The planner, middle layer and scene communicate through explicit protocols.
- **Preserve language.** A pretrained text encoder lets us test whether a skill transfers to a paraphrased instruction.
- **Keep feedback local.** Future force and tactile measurements would go directly to the middle layer.

### Environment and models

- [LIBERO-Goal](https://github.com/Lifelong-Robot-Learning/LIBERO) provides 10 tasks in one kitchen scene.
  The arm runs at 20 Hz in robosuite and MuJoCo.
- One Transformer diffusion policy serves **11 instructions**. The drawer task is split into two at the
  first frame where the simulator reports the top drawer open. Other instructions can span an entire
  pick-and-place sequence. [Observations and task boundaries](docs/observations.md)
- The policy uses frozen CLIP text embeddings, sets of object and site tokens, fixture joint values
  and proprioception. Training uses replayed demonstrations and counterfactual changes to
  task-irrelevant fixtures and objects. [Data pipeline](docs/data.md)
- A scripted planner or a multimodal model via the OpenAI API selects instructions.
  The model can inspect the front camera and react to events. [Planner details](docs/upper.md)

### Interfaces

[Scene, Planner and MiddleLayer](src/cerebel/protocols.py) define the contracts.
The runtime keeps the latest state returned by the scene. The [control adapter](src/cerebel/control.py)
converts motion commands to the selected control mode and rejects unsupported combinations.
[Dependency tests](tests/test_layering.py) keep the core independent of LIBERO, training data and ROS.

## Proposed architecture for skill learning

**The following capabilities are proposed and remain untested.**
The current policy can put a bottle on a rack. Its interface has no
separate command to pick up the bottle and wait for a destination. Can that skill be learned
from complete demonstrations, then reused in a longer routine?

```mermaid
flowchart TB
    D["Full demonstrations"] --> F["Discover and test candidate skills"]
    P["Planner"] -->|Goal and object| C
    subgraph B["Proposed middle layer"]
        L["Verified skill library"] --> C["Select or switch skills"]
        C --> E["Closed-loop skill execution"]
    end
    F --> L
    O["Scene state and proprioception"] --> C
    O --> E
    E --> A["Control adapter and robot"]
    A -. Practice outcomes .-> C
```

**Discover a skill.** Look for recurring changes in the relationship between the gripper and
objects across demonstrations. Merge neighboring segments at multiple time scales without
providing phase labels or task IDs. For each candidate, learn when it can start, how to act on
feedback and when to stop. Only register it after verifying its effect from new starting states.
The selector can then match a desired effect, such as holding an object securely, to a skill
that can start in the current state. A human-readable name can come later.

**Test reuse.** Ask the candidate to lift a bowl with the destination withheld. Once it stops,
check that the bowl is held securely. From the same handoff state, test both placing it on a plate
and placing it on the stove. Compare against fixed-length segments and simple gripper event rules.
The bottle demonstrations suggest two different grasps. Try each with both the rack and the
cabinet top before deciding whether a single grasp works for both.

**Learn through practice.** The planner first demonstrates a sequence. A proposed selection policy
would then practice when to switch between existing skills, keeping their motion policies frozen.
For example, compare switching to bowl placement now with pulling the drawer a little farther first.
After a restart, test whether one goal suffices without further guidance. Compare against a conditional
script and an equal amount of additional imitation. Count a planner takeover separately from
independent success.

**Reuse missed placements.** A controlled release that misses its target can supply another training
example with the actual resting position as the goal. Keep the original failure on record and screen
out slips and uncontrolled bounces. During execution the policy receives only the requested goal and
observations available so far.

The proposed segmentation draws on [BUDS](https://arxiv.org/abs/2109.13841) and
[CompILE](https://arxiv.org/abs/1812.01483). The proposed relabeling borrows from
[HER](https://arxiv.org/abs/1707.01495) and uses the supervised approach of
[GCSL](https://arxiv.org/abs/1912.06088).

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
python scripts/compute_split_points.py   # split point of the compound task (first frame where the top drawer's open predicate holds)
python scripts/encode_instructions.py    # CLIP embeddings: instructions, paraphrases, element names
python scripts/compute_start_regions.py  # start region of each instruction (for repositioning between skills)
python -u scripts/augment_fixtures.py    # counterfactual fixture-joint augmentation
python -u scripts/augment_objects.py     # object-state augmentation
python -m cerebel.data.libero_goal       # dataset self-check
```

If you kept the older fixed-placement extraction, the following command checks both versions
against the recorded XML and robot state. Skip this comparison on a fresh install.

```bash
python scripts/verify_extraction.py --old data/cerebel/libero_goal_states_v1_fixed_placement.hdf5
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
- **Policy inputs.** The 72 values describe objects, sites, fixture joints and the robot.
  The language embedding is a separate input. Elements within each set share normalization statistics.
- **Default actions** (`eef_delta`, 7 values) encode a position change, an axis-angle rotation
  and a gripper command (−1 open, +1 close).
- **Target poses** (`--action_space eef_target`, 10 values) encode a position and 6D orientation
  in the robot base frame plus the gripper command. Evaluate these checkpoints with
  `scripts/eval_libero.py --control absolute`. [Control conventions](docs/architecture.md)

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
│   ├── demogen/            # demonstration generation, replay and validation
│   ├── evaluation/         # task-chain definitions, diagnostic observation transforms, evaluation metrics, failure classification
│   ├── interface/          # any sensor modality → tokens
│   └── envs/
│       ├── libero/         # LIBERO-Goal scene (Scene implementation), object tables, fixture placement, offline-tool entry point
│       └── render.py       # video recording
├── scripts/                # data pipeline, training, evaluation, task chains, LLM high level, interactive mode, analysis; refactor/ holds the verification tools for code changes
├── docs/                   # architecture, experiments and verification notes (Chinese)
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
