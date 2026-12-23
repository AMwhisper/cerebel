# Cerebel

[中文](README_zh.md) | **English**

**Cerebel is the middle layer of a hierarchical robot control system.**
Named after the cerebellum, it turns language instructions into coordinated motion
using numeric scene state and proprioception.

[Installation](#installation) · [Training and evaluation](#training-and-evaluation) ·
[Second-generation roadmap](#second-generation-research-roadmap) ·
[Current status](docs/current.md) · [Project notes in Chinese](docs/README.md)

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

## Second-generation research roadmap

The current policy can put a bowl on the stove, but it has no command for “pick up the bowl
and wait for a destination.” Can Cerebel extract that skill from full demonstrations,
practice a sequence taught by the planner and perform it independently after a restart?

**This is a research proposal.** V2.0–V2.5 label the planned studies.
The [first-generation E1 evaluation](docs/demogen/eval.md) measures task success and how
the arm follows a displaced object. After reviewing E1, we plan to keep the default
first-generation diffusion policy and its matching control mode as the baseline.

### Proposed architecture for skill learning

The planner specifies the goal and object, judges final success and can take over.
Cerebel uses numeric scene state from fast perception and proprioception to assess each
skill and decide whether to continue, switch, stop or request help. Dotted arrows show
how demonstrations and practice inform learning.

```mermaid
flowchart TB
    D["Full demonstrations"] -.-> F
    P["Planner"] -->|Goal and object| C
    subgraph B["Proposed middle layer"]
        F["Discover and test candidate skills"] -.-> L["Skill library"]
        L --> C["Select or switch skills"]
        C --> E["Closed-loop skill execution"]
        H["Assess effects and failure risk"] --> C
    end
    O["Scene state and proprioception"] --> C
    O --> E
    O --> H
    H -->|Report progress or request help| P
    E --> A["Control adapter and robot"]
    A -. Practice outcomes .-> C
```

### Research stages

- **V2.0 · Assess skill outcomes.** Use existing task-chain logs to test whether observation
  history alone reveals an open drawer, a secure grasp or a bowl resting inside the drawer.
  Measure premature stops, missed completions and delay. The simulator would still supply
  poses, with its completion signals reserved for labeling and scoring.
- **V2.1 · Learn when to switch skills.** Freeze the motion policy for the first simulation
  experiment. From the same point in a drawer pull, switch to bowl placement immediately
  or pull a little farther. Give both branches the same step budget and score the final placement.
  If the better choice depends on observable cues that simple rules miss, teach the selector
  to imitate the planner. Then compare learning through practice against two baselines,
  further imitation on an equal budget and a tuned rule. If a fixed opening threshold suffices
  or the benefit is unclear, prioritize bowl pickup.
- **V2.2 · Discover and reuse actions.** This study can proceed independently. Start with
  demonstrations of placing a bowl on the stove, cabinet top or plate. First split each
  demonstration at events such as the gripper closing and the bowl starting to move with the
  hand. Test whether the resulting pickup skill works on its own. Then look for recurring
  patterns of relative motion without task IDs or phase labels. Compare automatic segmentation
  with fixed-length and event-based splits under the same conditions.
- **V2.3 · Learn when to request help.** Predict risk while letting each attempt run to see
  how often a warning would interrupt a successful recovery. Then compare independent success
  across all attempts, unnecessary handoffs and steps saved under the same takeover budget.
- **V2.4 · Learn from missed placements.** First check that the policy can accept an explicit
  target and that controlled releases yield a range of predictable landing positions. Relabel
  a training copy with the actual resting position, excluding slips and bounces. Keep the
  original failure on record. At execution time, use only the requested target and observations
  available so far. Test transfer to the middle drawer before any practice there, then measure
  adaptation separately.
- **V2.5 · Retain skills.** Verify each skill from new starting states before recording its
  preconditions, expected effect and limits. After a restart, test new combinations and
  recheck existing skills. Restore the earlier policy to see whether the gains disappear.

### Two independent demonstrations

1. **Reuse a skill.** Say “pick up the bowl” without specifying a destination. Once Cerebel
   reports a secure grasp, wait a random interval. From the same state, ask for the plate
   in one trial and the stove in another. Verify both placements without a second grasp.
2. **Retain a routine.** After a restart, say “put the bowl in the top drawer” once.
   Start with the drawer open in one trial and closed in another. Give no further guidance.
   Count requests for help and planner takeovers separately from independent success.

Once both tests pass, replace the original bowl-placement step with the newly extracted skills
and retest the full sequence. A later test will pair each of two observed bottle grasps
with both the rack and the cabinet top to check when different grasps are necessary.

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

## Other research directions

- Keep the core independent of ROS by running the ROS 2 bridge in a separate process.
- Compare providing only the planner's chosen object and target with providing all objects.
- Test perception noise, paraphrased instructions and skill–object combinations unseen in training.
