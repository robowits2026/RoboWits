# RoboWits: Unexpected Challenges for Robotic Creative Problem Solving

**RoboWits**, a bi-manual robotic benchmark designed to systematically evaluate cognitive reasoning, creative tool use, and robustness to unexpected conditions.

## Installation

```bash
# Using uv (recommended)
uv sync

# Install local patched LeRobot
pip install -e third_party/lerobot
```

## Assets

Robot meshes, object meshes, and scene textures are distributed separately. Download and unzip the asset archive into the `assets/` directory at the project root:

```bash
# Install gdown if needed
pip install gdown

# Download from Google Drive
gdown --fuzzy "https://drive.google.com/file/d/1fM39MUBgM_DoB67m3r3KvOPZ3vPYkBdA/view?usp=sharing" -O assets.zip

# Unzip into assets/
unzip assets.zip -d assets/
rm assets.zip
```

After unzipping, the directory should look like:

```
assets/
  toolbench/
    work_table.glb
    marvin_bimanual/
      ...
  worktable_texture/
    grained black plastic_Normal.jpg
    grained black plastic_Roughness.jpg
  ...
```

Alternatively, set the `GS_GYM_ASSET_PATHS` environment variable to a colon-separated list of directories to search:

```bash
export GS_GYM_ASSET_PATHS=/path/to/my/assets
```

## Quick Start

### Single Environment

`gs_gym.make` always returns a `gym.vector.VectorEnv`. For a single environment, set `n_envs=1` (the default).

```python
import gs_gym

env = gs_gym.make("robowits/02-retrieve-cube-v0")  # n_envs=1
obs, info = env.reset()
action = env.action_space.sample()  # Shape: (1, 14) for EE_ABS mode
obs, reward, terminated, truncated, info = env.step(action)
env.close()
```

### Vectorized Environments

```python
import gs_gym

envs = gs_gym.make("robowits/02-retrieve-cube-v0", n_envs=4)
obs, info = envs.reset()
actions = envs.action_space.sample()  # Shape: (4, 14) for EE_ABS mode
obs, rewards, terminated, truncated, info = envs.step(actions)
envs.close()
```

### Listing Tasks

```python
import gs_gym

print(gs_gym.list_tasks())
print(gs_gym.list_tasks(benchmark="robowits"))
print(gs_gym.list_benchmarks())
```

## Task Suite

### RoboWits-10 Benchmark

10 representative tasks for standardized evaluation. Each policy is trained per-task on 50 demonstrations.

| Task | ACT | | Pi0 | | Pi0.5 | |
|------|:---:|:---:|:---:|:---:|:-----:|:-----:|
| | Seed | Mut | Seed | Mut | Seed | Mut |
| 01 Align Blocks    | 16%, 0.30 |  7%, 0.18 | 14%, 0.29 | 10%, 0.22 | 24%, 0.39 | 16%, 0.29 |
| 02 Retrieve Cube   |  2%, 0.02 |  0%, 0.00 |  0%, 0.00 |  0%, 0.00 |  2%, 0.02 |  4%, 0.04 |
| 03 Gap Retrieve    |  6%, 0.06 |  8%, 0.08 | 16%, 0.16 |  8%, 0.08 | 18%, 0.18 |  8%, 0.08 |
| 04 Pinch Card      |  2%, 0.60 |  0%, 0.51 |  0%, 0.60 |  0%, 0.52 |  0%, 0.52 |  0%, 0.47 |
| 06 Dominos         | 82%, 0.95 | 33%, 0.59 | 92%, 0.98 | 47%, 0.61 | 80%, 0.96 | 57%, 0.61 |
| 09 Hold Cup        |  0%, 0.48 |  0%, 0.43 |  0%, 0.56 |  0%, 0.41 |  2%, 0.53 |  8%, 0.41 |
| 13 Cover With Lid  |  0%, 0.50 |  0%, 0.43 |  0%, 0.56 |  0%, 0.44 |  0%, 0.57 |  0%, 0.43 |
| 16 Stand Bulb      |  2%, 0.54 |  0%, 0.12 |  0%, 0.56 |  0%, 0.12 |  0%, 0.57 |  0%, 0.12 |
| 17 Ball Onto Tower |  0%, 0.56 |  0%, 0.51 |  0%, 0.57 |  0%, 0.55 |  0%, 0.53 |  5%, 0.48 |
| 25 Water Into Mug  |  0%, 0.29 |  0%, 0.27 |  0%, 0.32 |  0%, 0.26 |  0%, 0.26 |  0%, 0.19 |
| **Average**        | **11.0%, 0.43** | **4.8%, 0.31** | **12.2%, 0.46** | **6.5%, 0.32** | **12.6%, 0.45** | **9.8%, 0.31** |

Format: success rate (%), progress score [0,1]. Seed/Mut = evaluated on seed episodes / mutation variants.

Mutation variants are registered as `robowits/{TASK_NUM}_{MUT_NUM}-v0` (e.g. `robowits/02_01-v0`) and vary object geometry, material properties, initial placement, and scene layout.

## Observation & Control Modes

### Observation Modes

| Mode | Dim | Contents |
|------|-----|----------|
| `"JOINT"` (default) | 16D | Right joints (7) + right gripper (1) + left joints (7) + left gripper (1) |
| `"EE"` | 14D | Right EE pos (3) + rot axis-angle (3) + left EE pos (3) + rot axis-angle (3) + grippers (2) |
| `"JOINT_EE"` | 28D | JOINT (16D) + EE (14D) concatenated |

### Control Modes

| Mode | Dim | Description |
|------|-----|-------------|
| `"EE_ABS"` (default) | 14D | Absolute end-effector pose (IK handled internally) |
| `"EE_DELTA"` | 14D | Delta end-effector pose |
| `"JOINT_ABS"` | 16D | Absolute joint positions |
| `"JOINT_DELTA"` | 16D | Delta joint positions (gripper width is absolute) |

### Observation Format

**Environment output:**
- `"agent_pos"`: `(n_envs, D)` numpy array — robot proprioceptive state
- `"pixels"`: dict of `(n_envs, H, W, 3)` numpy uint8 arrays
  - `"ego"`: Static ego-view camera
  - `"wrist_right"`: Right wrist camera
  - `"wrist_left"`: Left wrist camera

**After `preprocess_observation()` (LeRobot format):**
- `"observation.state"`: `torch.Tensor (n_envs, D)`
- `"observation.images.ego"`: `torch.Tensor (n_envs, 3, H, W)` — channel-first, normalized [0, 1]
- `"observation.images.wrist_right"`: `torch.Tensor (n_envs, 3, H, W)`
- `"observation.images.wrist_left"`: `torch.Tensor (n_envs, 3, H, W)`

## Evaluation

```bash
# With a local checkpoint
CHECKPOINT_PATH=/path/to/checkpoint TASK_IDS="01 02 06" bash scripts/eval.sh

# With a HuggingFace model
CHECKPOINT_PATH=lerobot/pi0 TASK_IDS="01 02 06" bash scripts/eval.sh

# Mutation variants
CHECKPOINT_PATH=lerobot/pi0 TASK_IDS="01 02" bash scripts/eval_mutation.sh
```

Or invoke `lerobot-eval` directly:

```bash
lerobot-eval \
    --env.type=gs_gym \
    --env.task=robowits/02-retrieve-cube-v0 \
    --env.control_mode=EE_ABS \
    --env.observation_mode=EE \
    --policy.path=lerobot/pi0 \
    --eval.n_episodes=50
```

**Eval dataset format** — `dataset/eval_dataset_50/<task_id>.json` is a JSON array of 50 episodes. Each episode is an object mapping object names to their initial state:

```json
[
  {
    "target cube": {
      "material": "rigid",
      "pos": [0.499, -0.074, 0.783],
      "euler": [0.0, 0.0, -0.454],
      "vel": [0.0, 0.0, 0.0],
      "bounds": [[0.465, -0.108, 0.758], [0.532, -0.041, 0.808]],
      "convex_hull_2d": [...]
    }
  },
  ...
]
```

Mutation variants follow the same format in `dataset/eval_dataset_mutation_10/<task_id>_<mut_id>.json` (10 episodes each). Pass the file path via `eval_dataset_json` when constructing the env.

## Acknowledgements

We build on top of [LeRobot](https://github.com/huggingface/lerobot) for policy training and evaluation infrastructure, and [Genesis](https://github.com/Genesis-Embodied-AI/Genesis) as the underlying physics simulation engine.