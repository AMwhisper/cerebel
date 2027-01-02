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
directly. In a [first offline test](docs/gen2/plate.md), pretrained vision models that
were not fine-tuned here found the plate by name in images redrawn from recorded runs,
then tracked it. In 355 of 359 runs, every step from pickup until the robot stops
updating the plate's position had a reading at most 4 steps old with a horizontal error
within 10 mm. Routine tracking took a median of about 16 ms per frame on an RTX 4090,
not counting image capture, transfer, or the first and later searches by name. The arm
did not act on these readings.
The design targets pose updates at 10 Hz or faster, while the planner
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
- Instructions come from a scripted planner, typed commands or a multimodal model via the OpenAI API.
  The model can inspect the front camera and react to events. [Planner details](docs/upper.md)

### Interfaces

[Scene, Planner and MiddleLayer](src/cerebel/protocols.py) define the contracts.
The runtime keeps the latest state returned by the scene. The [control adapter](src/cerebel/control.py)
converts motion commands to the selected control mode and rejects unsupported combinations.
[Dependency tests](tests/test_layering.py) keep the core independent of LIBERO, training data and ROS.

## Second-generation research roadmap

The first-generation policy can put a bowl on the stove. It has no command for “pick up the bowl
and wait for a destination,” and it usually fails once an object has been moved a few centimeters.
We first expanded the training set with generated demonstrations, hoping the policy would learn to
follow a displaced object. That [fell short of the preset criteria](docs/demogen/eval.md).
The second generation holds off on retraining. It adds rules and memory around the same policy
and tests them one at a time.

**Results are as of December 29, 2026, and all come from simulation. Unless a line says otherwise,
object positions are exact and arrive without delay.** Criteria and predictions were fixed before
each run, and the results were recomputed independently from the raw logs. The full record is in
[current status](docs/current.md) and the [project notes](docs/README.md), both in Chinese.

### Can the arm keep up when things move?

The policy weights stay the same. Cerebel measures how far an object has shifted and adjusts the
arm's path to match, while the policy still sees positions it is used to. The table draws on four
instructions: bowl on the stove, wine bottle on the cabinet, cream cheese in the bowl, and bowl on
the plate. The first three test a moved target object and the last two a moved destination.
Every shift is 5 cm, horizontal.

| Situation | Baseline | With correction |
|---|---|---|
| Nothing moved | 1,376/1,600 (86%) | 1,472/1,600 (92%) |
| Target object moved before the start | 151/598 (25%) | 493/598 (82%) |
| Destination moved before the start | 70/400 (18%) | 349/400 (87%) |
| Target object slides while the arm reaches for it | 145/598 (24%) | 505/598 (84%) |
| Destination slides while the object is carried | 73/400 (18%) | 360/400 (90%) |

- The first three rows compare the default behavior with [correcting while moving](docs/gen2/walk.md),
  which measures positions once at the start and once after pickup. The last two compare that
  version with [measuring again at every step](docs/gen2/again.md).
- With nothing moved, most of the gain comes from putting the cream cheese in the bowl.
- The later an object slides, the harder it is to follow. In the hardest case, bowl on the plate,
  success drops to 111/200.
- Position errors of 10 mm still met the criteria, while 15 mm did not. This was
  [tested](docs/gen2/blur.md) on an earlier version that [stops to align](docs/gen2/align.md).
- Measuring again at every step also met its criteria with [delay and jitter](docs/gen2/late.md).
  Compared with the same method on exact, undelayed positions, success changed by −1.1 percentage
  points with nothing moved and +1.0 with a slide partway through, at 0.1 s of delay and 2 mm of
  jitter (standard deviation per axis). At 0.2 s and 5 mm the changes were −2.4 and −1.4, the first
  with a 95% interval reaching down to −4.4, close to the limit of −5.
- In [tests of waiting, switching targets, resuming after a pause and chaining
  instructions](docs/gen2/in_flow.md), turning the correction on raised completion rates by 38.5 to
  62.3 percentage points across five groups with a planned 5 cm shift, and by 3.9 points without
  one. One criterion was not met: the share of runs ending with another object displaced or tilted
  changed by an estimated +1.25 points (95% interval −0.23 to +2.81), and the upper bound had to
  stay below +2.
- Nothing checks for obstacles along the path yet.
- **This correction layer is still a candidate. The default pipeline does not use it.**

### Holding, pausing and remembering

| Ability | Result |
|---|---|
| [Pick up and wait](docs/gen2/pick_wait.md) | Say “pick up the bowl,” wait 4 seconds, then name a place. For 167 of 200 pickups, the stove, cabinet top and plate all succeeded from the same grasp |
| [Pause and resume](docs/gen2/stop_go.md) | Across 11 instructions, pause for 4 seconds partway through, then continue. 793 of 967 succeeded, against 807 for the same episodes without a pause |
| [Teach once, keep after a restart](docs/gen2/skill_memory.md) | Cerebel places the bowl and turns on the stove in the order it was taught. Out of 200 matched pairs, 188 succeeded in both orders |
| [Lift before moving on](docs/gen2/retreat.md) | For placing the bowl on the cabinet and then turning on the stove, full-sequence success rose from 338/400 to 352/400 |
| [Tell when the bowl has settled](docs/gen2/confirm_results.md) | Uses observations only, with no simulator signal. The first “settled” report is better timed, but full task chains [showed no difference](docs/gen2/handoff.md) |

Ideas that missed their criteria are documented too, and none is in use:
[using less force while repositioning](docs/gen2/reposition_cap.md),
[restoring the pre-pause view on resume](docs/gen2/resume_feel.md),
[coasting to a stop](docs/gen2/coast.md) and [rejoining the original motion](docs/gen2/rejoin.md).

### Proposed architecture for skill learning

The planner specifies the goal and object, judges final success and can take over.
Cerebel uses numeric scene state from fast perception and proprioception to assess each
skill and decide whether to continue, switch, stop or request help. Most of the solid arrows
now have a first version built from hand-written rules. Dotted arrows show how demonstrations
and practice would inform learning. That part, and requesting help, have not started.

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

### What still needs testing

When a bowl task followed bottle placement, the hand moved toward the next task without first
withdrawing. Of 553 runs where the robot reported placing the bottle on the cabinet, 251 no longer
met that condition at the end. This happened both with and without the correction. In a [follow-up
test](docs/gen2/leave.md) with 800 matched pairs across four sequences, opening the gripper and
lifting before moving sideways increased the number of runs ending with the bottle on the cabinet
from 373 to 681. Full-sequence successes rose from 239 to 410. The hand finished repositioning
within 30 mm of the next starting point in 426 runs versus 438 at baseline. This missed the required
improvement. A [second test](docs/gen2/elbow.md) added one check. Once the hand has risen 8 cm, the
robot reads how much its elbow can still open before the arm is fully straight: with at least 0.1
rad left it moves on at once, otherwise it keeps rising. The same four sequences were run on new
random seeds, giving 800 pairs matched against the default flow. Full-sequence successes rose from
248 to 670, and the bottle ended on the cabinet in 700 runs versus 363. The hand finished within 30
mm of the next starting point in 702 runs, versus 470 for the default flow, 581 when always moving
on at 8 cm, and 441 when always continuing to rise. All preset criteria were met. This is one model
in simulation, and the default flow is unchanged for now. With jitter, the built-in stall detector
missed every episode that the same rule flags on exact positions, so it needs its own test before
anything relies on it.

- **V2.0 · Assess skill outcomes.** Hand-written rules can already tell from observations alone
  whether the bowl is held securely and whether it has settled. Simulator signals still decide
  whether a drawer is open and whether an instruction is complete.
- **V2.1 · Learn when to switch skills.** Not started. The plan is to freeze the motion policy and,
  from the same point in a drawer pull, compare switching to bowl placement immediately with
  pulling a little farther. If the better choice depends on observable cues that simple rules miss,
  Cerebel would learn to choose. If a fixed opening threshold suffices, there is nothing to learn.
- **V2.2 · Discover and reuse actions.** By borrowing a full pick-and-place instruction, Cerebel can
  already stop once the bowl is secure and change the destination. The policy still has no separate
  pickup skill. The search for recurring segments has not started. It would run without task IDs or
  phase labels and be compared with fixed-length and event-based splits under the same conditions.
- **V2.3 · Learn when to request help.** Not started. First predict risk while letting each attempt
  run, to see how often a warning would interrupt a successful recovery. Then compare independent
  success, unnecessary handoffs and steps saved under the same takeover budget.
- **V2.4 · Learn from missed placements.** Not started. First check that landing positions are
  predictable and varied enough, and that the policy can accept an explicit target. Then relabel a
  training copy with the actual resting position and keep the original failure on record.
- **V2.5 · Retain skills.** A taught sequence can be saved as a card and followed after a restart.
  Teaching currently means filling in a form. No language model is involved yet, and motions learned
  through practice are not saved.

### Two independent demonstrations

1. **Reuse a skill: a basic version works in simulation.** Say “pick up the bowl.” After a secure
   grasp, wait 1, 4 or 10 seconds, then place it on the stove, cabinet top and plate from that same
   state. All three placements succeeded for 164 to 168 of 200 pickups at each wait. The waits were
   fixed, not yet random.
2. **Retain a routine: not done yet.** After a restart, say “put the bowl in the top drawer” once.
   Start with the drawer open in one trial and closed in another. Give no further guidance.
   Count requests for help and planner takeovers separately from independent success.
   So far this works only for a shorter routine, placing the bowl and turning on the stove.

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
python -u scripts/chat_entry.py          # type fixed phrases while the arm is moving, including stop; offline, no LLM (--no_show: no window)

export OPENAI_API_KEY=...
python -u scripts/chat_model.py          # everyday entry: say what you want in plain words, also while the arm is moving; calls the LLM (--no_show: no window)
python -m cerebel.upper                  # high-level self-check (offline)
python -u scripts/run_upper.py --ckpt runs/libero/names_aug_objaug/ep0100.pt --chain C3 --reposition --episodes 5
python -u scripts/chat_upper.py          # the older interactive mode: type a goal, wait until it is done (--no_show: no window)
```

`--reposition` moves the arm to the next skill's start region before switching skills. In interactive mode the scene keeps its state between goals; commands are `/reset [n]`, `/state`, `/help`, `/quit`. It raises LIBERO's step limit and is for demos only.

`chat_model.py` is the entry for everyday use. Type in Chinese or English at any time. The arm stops as soon as you speak, the model works out what you meant and then gives the arm one short command at a time. These exact words act at once, without the model: 停, stop, wait, 取消 (cancel), 继续 (continue), 重来 (start over), 退出 (quit). Anything else, "cancel" in English included, goes through the model.
It needs the network and `OPENAI_API_KEY`. One goal takes about 3 to 4 model calls, about 5 to 7 US cents. Calls are counted in `runs/interactive/till`; once the total reaches 1,500 calls or 20 dollars, whichever comes first, it stops calling (`--calls` and `--usd` change the two limits). When it has stopped, the program says what to do next; details are in the [runtime notes](docs/runtime.md) (in Chinese).

To stay offline, use `chat_entry.py`, which calls no language model. You can type while the arm is moving to stop, cancel, resume or change the destination.
After picking up the bowl it holds still and asks where to put it. It understands a fixed set of Chinese phrases; the [runtime notes](docs/runtime.md) (in Chinese) list them along with the limits.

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
│   ├── runtime/            # middle layer Cerebel, stall detection, repositioning, run loop; pick-up-and-hold, skill cards, pause / resume / switch / cancel
│   ├── upper/              # high level: scripted (ScriptedPlanner) and LLM (LLMPlanner), model clients, the high level's camera view, the relay for typed commands
│   ├── obs/                # observation definition (shared by the runtime and the training data)
│   ├── policies/           # Transformer diffusion policy and its normalizer; rebuilding a policy from a checkpoint
│   ├── data/               # training datasets (LIBERO-Goal; Push-T, legacy)
│   ├── demogen/            # demonstration generation, replay and validation
│   ├── evaluation/         # task-chain definitions, diagnostic observation transforms, evaluation metrics, failure classification; wiring, statistics and checks for the second-generation studies
│   ├── interface/          # any sensor modality → tokens
│   └── envs/
│       ├── libero/         # LIBERO-Goal scene (Scene implementation), object tables, fixture placement, offline-tool entry point
│       └── render.py       # video recording
├── scripts/                # data pipeline, training, evaluation, task chains, LLM high level, interactive mode, analysis; gen2_*.py run the second-generation studies; refactor/ holds the verification tools for code changes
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
- Test paraphrased instructions and skill–object combinations unseen in training.
- Test continuously moving objects, orientation errors and a real pose tracker.
