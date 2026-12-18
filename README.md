# Cerebel

[中文](README_zh.md) | **English**

**Cerebel** is the *middle layer* of a hierarchical robot control system. The name comes from the cerebellum: it turns high-level intent into coordinated, precise motion.

```
High level: multimodal LLM (slow, ~1 Hz)      — understands the task, splits it into subtasks,
   │                                             picks targets, decides when the task is done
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

## What is here

Built on **LIBERO-Goal** (10 tasks sharing one scene):

- **Data**: the raw demos contain no object poses, so object, fixture and robot state is extracted by replaying the simulator state frame by frame. Each demo's fixture placement is restored from its `model_file` before replay, and the extraction is checked against independent sources.
- **Middle layer**: a Transformer diffusion policy with a token interface. Objects and sites are set modalities (permutation-invariant), fixture joints and proprioception are low-dimensional modalities, and the instruction is a frozen CLIP text embedding. It knows 11 atomic instructions.
- **Runtime**: an event interface between the high level and the middle layer (`done` / `stalled` / `timeout` / `reposition`), stall detection, debounced completion, and moving the arm to a skill's start region before switching skills.
- **Data augmentation**: counterfactual fixture-joint augmentation (A′) and object-state augmentation, so that a skill does not depend on task-irrelevant state (e.g. it can still place the bowl while the stove is on).
- **LLM high level**: GPT looks at the front camera, receives the middle layer's events, picks instructions from the skill library, and makes the final call on whether the task is done. There is also an interactive terminal mode.

## Main results

**Middle layer** (the default middle layer is "A′ + object augmentation"):

| Middle layer | Single instruction, mean of 11 | Bowl onto stove while stove is on (C2, step 2) | Open middle drawer while stove is on (C4, step 2) | Open middle drawer while bottle is on rack (C3, step 2) |
|---|---|---|---|---|
| Baseline (elements carry names) | 87.9% | 1/49 | 0/49 | 56/62 |
| A′ (fixture augmentation) | 85.9% | 98/100 | 47/50 | 25/56 |
| **A′ + object augmentation (default)** | **86.5%** | **96/100** | **46/50** | **49/50** |

- Single instruction: two training seeds, 50 episodes per instruction each. C2 and C3 step 2 use two training seeds (the baseline's C2 has seed 0 only); C4 uses seed 0 only. C3 is grouped by the bottle's actual height when step 2 starts.
- A skill only works near the start region it was trained from: without repositioning, the second skill of every two-skill chain failed.
- When an earlier skill changes unrelated fixture or object state (stove on, bottle on rack), the next skill fails. Counterfactual augmentation fixes this, and it still works after removing the "bottle on rack" variants (it generalizes from similar states).

**LLM high level** (GPT-6.3 Astra, prompt v1, default middle layer, 50 episodes per chain, success by LIBERO predicates):

| Chain | Script (stop at timeout) | Script (re-issue once after timeout) | GPT |
|---|---|---|---|
| C2 turn on stove → put bowl on stove | 47/50 | 49/50 | 50/50 |
| C3 put wine bottle on rack → open middle drawer | 23/50 | 28/50 | 25/50 |
| C4 turn on stove → open middle drawer | 46/50 | 49/50 | 49/50 |

- Almost every episode GPT rescues over the stop-at-timeout script is also rescued by the rule "re-issue once after a timeout"; against that rule there is no measurable difference.
- With the goal reworded, GPT picks the right first instruction 40/40 times; for a goal outside the skill library (open the bottom drawer) it answers `cannot` 10/10 times.
- **Completion criterion**: the high level judges task completion from the images; the middle layer's `done` / `timeout` are only self-reports about a single skill. In C3 the bottle often lies tilted on the rack: it looks "on the rack" in the image but LIBERO's `on` predicate is false. Evaluation therefore reports two metrics: predicate success (primary) and state-based success (secondary). For example, C3 with seed 100 is 38/50 by predicate and 49/50 by state.
- Prompt v2 (state explicitly when overriding the middle layer's signal; check every sub-goal before finishing) makes the reasons more transparent, but its decisions are almost identical to v1. Cost is about $0.04 per episode.

**Known limitations**

- "Push the plate to the front of the stove" gets worse with object augmentation (71.5% vs. 84.5%, 400 episodes each); cause not yet known.
- The bottle often leans on the rack (59–74° tilt) and the predicate fails: placement precision of the middle layer is not good enough.
- Only one front camera: when finishing, sub-goals are often hidden by the arm, so the high level cannot check them in the current image.

The full experiment log (methods, controls, per-episode analysis) is in [CLAUDE.md](CLAUDE.md) (Chinese).

## Installation

```bash
conda create -n cerebel python=3.10
conda activate cerebel
# PyTorch, numpy, scipy, h5py, imageio, opencv-python, and LIBERO (with robosuite and MuJoCo; see the official repo)
pip install transformers   # CLIP instruction embeddings
pip install openai pillow  # LLM high level and interactive mode (optional)
pip install -e .           # editable install; code changes take effect without reinstalling
```

Notes:
- Messages like `robosuite WARNING: No private macro file found` and `Local assets not found. Downloading...` can be ignored.
- The first LIBERO import may ask for a dataset path in the terminal; just press Enter.
- Use `python -u` when redirecting output to a file, otherwise logs are buffered.
- The LLM high level reads the key only from the environment variable `OPENAI_API_KEY`; never put it in code or commit it.
- If pytest fails at startup because of a third-party plugin, set `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1`.

## Data pipeline

```bash
# The utexas Box links in LIBERO's official download script are dead; use the HuggingFace mirror
hf download yifengzhu-hf/LIBERO-datasets --repo-type dataset --include "libero_goal/*" --local-dir data/LIBERO-datasets

python scripts/extract_states.py         # replay ~500 demos frame by frame; extract object / fixture / robot state
python scripts/verify_extraction.py      # verify the extraction against independent sources (XML text, raw records)
python scripts/compute_split_points.py   # task-3 split points (first frame where the top drawer's open predicate holds)
python scripts/encode_instructions.py    # CLIP embeddings: instructions, paraphrases, element names
python scripts/compute_start_regions.py  # start region of each instruction (for repositioning)
python -u scripts/augment_fixtures.py    # A′: counterfactual fixture-joint augmentation (~2 min)
python -u scripts/augment_objects.py     # object-state augmentation (~6 min)
python -m cerebel.data.libero_goal       # dataset self-check
```

The raw LIBERO hdf5 files **do not contain object poses**, only images and robot state. Object and fixture state is read after setting the 79-dim simulator `states` at every frame (open-loop replay of the demo actions accumulates error). Fixture placement (cabinet, stove, wine rack) is not in `states` either: each demo's recorded placement lives only in its `model_file` and must be restored before replay. The correct training pair is `states[t]` ↔ `actions[t]`.

## Training and evaluation

```bash
# Default middle layer: element names + A′ + object augmentation
python -u scripts/train_libero.py --out runs/libero/names_aug_objaug --object_names \
    --aug data/cerebel/libero_goal_states_aug.hdf5 data/cerebel/libero_goal_states_objaug.hdf5

# Per-instruction evaluation in LIBERO: success rate, 11×11 confusion matrix, videos
python -u scripts/eval_libero.py --ckpt runs/libero/names_aug_objaug/ep0100.pt
```

100 epochs take about 22 minutes on an RTX 4090.

## Task chains

A scripted high level issues two atomic instructions in turn and the middle layer executes them:

```bash
python -m cerebel.runtime                # self-check (fake environment + fake policy)
python -u scripts/run_chain.py --ckpt runs/libero/names_aug_objaug/ep0100.pt --chain C3 --reposition
python -u scripts/run_chain.py ... --on_timeout reissue   # re-issue once after a timeout (baseline for the LLM high level)
```

The chains are task 3 (open the top drawer → put the bowl inside) and C1–C4. `--reposition` moves the arm to the next skill's start region before switching skills.

## LLM high level

```bash
export OPENAI_API_KEY=...
python -m cerebel.upper                  # self-check (offline)
python -u scripts/run_upper.py --ckpt runs/libero/names_aug_objaug/ep0100.pt --chain C3 --reposition --episodes 50
```

The high level only sees the goal text, the skill library, the middle layer's events and its own images. It does not see the plan, the actions, or any numeric state. Its answer is structured JSON: `instruct` / `continue` / `finish` / `cannot`. The summary reports both success rates, classifies the episodes where the high level declared success by the two criteria, and counts how often (and why) the high level overrode the middle layer's signals.

### Interactive mode

```bash
python -u scripts/chat_upper.py              # live window (front + wrist cameras)
python -u scripts/chat_upper.py --no_show    # no display: save videos only
```

Type a goal in the terminal (English or Chinese); the high level picks skills and drives the arm. When it finishes you can type the next goal, and the scene keeps its state. Commands: `/reset [n]` goes back to official initial state *n*, `/state` prints the simulator ground truth, `/help`, `/quit`; press Ctrl+C during execution to interrupt the current goal. Each goal's decisions, calls and cost are logged to `runs/interactive/<time>/session.jsonl`, with videos in `videos/` next to it. Interactive mode raises LIBERO's 1000-step limit; it is for demos only and its results are not comparable to the official evaluation.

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
- **Token interface**: the 72 dims are split into objects (set, 4×9), sites (set, 7×3), fixture (4), proprio (11) and instruction (512-dim CLIP). Each feature is min-max normalized to [-1, 1], with set elements sharing statistics; the instruction vector is not normalized. Optionally, each element gets the CLIP embedding of its name appended (`--object_names`).
- **Actions** (7-dim, OSC controller): Δposition 3 + Δorientation (axis-angle) 3 + gripper 1 (-1 open, +1 close). These are **deltas**, not absolute positions.

## Instructions

Task 3, "open the top drawer and put the bowl inside", is a compound task. It is split at the first frame where the top drawer's open predicate holds, into "open the top drawer of the cabinet" and "put the bowl in the top drawer of the cabinet". This way, where "open the top drawer" ends in the training data is the same definition the runtime uses to report completion.

Result: **11 atomic instructions, 550 segments, 59,878 training windows.** Instructions are frozen CLIP text embeddings. The most similar pair among the 11 (open the middle / top drawer) has cosine similarity 0.987, so the current high level only chooses among these 11 standard instructions.

## Project layout

```
cerebel/
├── src/cerebel/
│   ├── config.py              # hyperparameters; data paths are relative to the project root
│   ├── runtime.py             # high level ↔ middle layer event interface, Cerebel, stall detection, repositioning, scripted high level
│   ├── upper/                 # LLM high level (LLMPlanner) and model clients (OpenAI / scripted / replay)
│   ├── interface/modality.py  # ModalitySpec: any sensor modality → tokens
│   ├── policies/diffusion/    # Transformer diffusion policy, denoiser, DDPM / DDIM schedules, 1D U-Net
│   ├── data/                  # LIBERO-Goal observation and token dataset, Push-T dataset, normalizer
│   └── envs/                  # live scene (state readout, BDDL predicates, fixture placement), video recording
├── scripts/                   # data pipeline, training, evaluation, task chains, LLM high level, interactive mode, analysis
├── tests/                     # unit tests: python tests/<file>.py or pytest tests/
├── test/                      # exploration and verification scripts
├── runs/                      # checkpoints and logs, not tracked by git
├── data/                      # not tracked by git
└── third_party/               # LIBERO and diffusion_policy official repos, reference only, not tracked by git
```

`policies/diffusion` was also validated on Push-T (200 episodes per checkpoint: 25.0–31.5% success with keypoints, 45.5–55.5% with images).

## Next steps

- **Placement precision of the middle layer**: the bottle often leans on the rack and the predicate fails.
- **Single-camera occlusion**: needs a second view, or a skill such as "back off".
- **Why "push the plate to the front of the stove" got worse**: its target region is not in the observation, so the policy may use unrelated objects as a reference (to be verified).
- **Scheme A vs. B**: give the middle layer all objects vs. only the "object to manipulate" and "target location" chosen by the high level — tests whether the hierarchical split works.
- **Perception noise**: add noise to ground-truth poses, including random orientation flips that mimic symmetric objects.
- **Language and compositional generalization**: paraphrased instructions; skill–object combinations not seen in training (e.g. "put the cream cheese on the stove").
