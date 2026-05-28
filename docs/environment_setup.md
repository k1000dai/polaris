# Environment Setup (this machine)

Reproduction steps for running `scripts/eval.py` on this workstation.

## Machine specs

- **OS**: Ubuntu 22.04.2 (Jammy)
- **GPU**: 2x NVIDIA RTX A5500 (24 GB each)
- **NVIDIA Driver**: 535.104.12 (system CUDA: 12.2)
- **System nvcc**: 11.5 (from `nvidia-cuda-toolkit` apt package)
- **System GCC**: 11.4
- **Python**: 3.11 (managed by `uv`)

## Known mismatches vs. upstream defaults

The upstream `pyproject.toml` assumes a newer machine. The following adjustments are required:

| Upstream default | Problem on this machine | Fix |
|---|---|---|
| torch index `cu130` (CUDA 13.0) | System has only CUDA 12.2 (driver 535.104) — uv falls back to torch 1.13.1+cu116 | Switch to `cu121` index |
| `torch` / `torchvision` unpinned | uv picks incompatible pair (e.g. torch 2.4.1 + torchvision 0.20.1) | Pin `torch==2.4.1`, `torchvision==0.19.1` |
| System nvcc 11.5 | nvcc 11.5 can't parse GCC 11's `std_function.h` (`parameter packs not expanded`) — JIT build of `diff-surfel-rasterization` fails | Install `cuda-nvcc==12.1` via pixi; set `CUDA_HOME` |
| Omniverse RTX requires driver ≥ 535.129 | This machine has 535.104; `HydraEngine rtx failed creating scene renderer`; camera annotators return empty buffers | Lower the blocked range in `driver-requirements.json` |

## Setup steps

### 1. Patch `pyproject.toml`

Edit two locations.

**Torch index URL** (around line 59):

```toml
[[tool.uv.index]]
name = "torch"
url = "https://download.pytorch.org/whl/cu121"  # was cu130
explicit = true
```

**Torch version pins** in `[tool.uv].override-dependencies` (around lines 29-30):

```toml
override-dependencies = [
    "pywin32==306; sys_platform == 'win32'",
    "torch==2.4.1",
    "torchvision==0.19.1",
]
```

### 2. Sync the venv

```bash
uv sync
```

Verify:

```bash
source .venv/bin/activate
python -c "import torch; print(torch.__version__)"
# expected: 2.4.1+cu121
```

### 3. Install CUDA 12.1 nvcc (for JIT compile of CUDA extensions)

The system `/usr/bin/nvcc` is CUDA 11.5 and is incompatible with GCC 11. Use pixi to install a newer nvcc into a private env:

```bash
pixi global install "cuda-nvcc==12.1.*"
```

This installs nvcc at `~/.pixi/envs/cuda-nvcc/bin/nvcc`. Verify:

```bash
~/.pixi/envs/cuda-nvcc/bin/nvcc --version
# expected: Cuda compilation tools, release 12.1, V12.1.105
```

### 4. Lower the Omniverse driver-version block

Edit `.venv/lib/python3.11/site-packages/isaacsim/kit/driver-requirements.json`.

Under `rtx.linux-x86_64`, find the entry with `"message": "The minimum Omniverse RTX requirement on Linux"` and lower the `max` block from `535.129.3` to a value ≤ this machine's driver (e.g. `535.100.0`):

```json
{
    "message": "The minimum Omniverse RTX requirement on Linux",
    "category": [],
    "blocked": true,
    "recommended": false,
    "min": { "major": 0, "minor": 0, "patch": 0, "build": 0 },
    "max": { "major": 535, "minor": 100, "patch": 0, "build": 0 }
}
```

Do the same for the `iray.linux-x86_64` entry with the same message text.

> Note: this only bypasses the version *check*. If driver 535.104 actually has runtime bugs Omniverse cares about, expect rendering glitches. In practice it works on this machine.

### 5. (Optional) Clear stale JIT build cache

If a previous run failed to build `diff-surfel-rasterization`, the cached failure can persist:

```bash
rm -rf ~/.cache/torch_extensions/diff_surfel_rasterization_* ~/.cache/torch_extensions/simple_knn_*
```

## Running the evaluation

### Terminal 1 — policy server

```bash
cd third_party/openpi
CUDA_VISIBLE_DEVICES=0 XLA_PYTHON_CLIENT_MEM_FRACTION=0.35 uv run scripts/serve_policy.py \
  --port 8000 policy:checkpoint \
  --policy.config pi05_droid_jointpos_polaris \
  --policy.dir gs://openpi-assets/checkpoints/polaris/pi05_droid_jointpos_polaris
```

### Terminal 2 — eval

```bash
source .venv/bin/activate
CUDA_HOME=~/.pixi/envs/cuda-nvcc CUDA_VISIBLE_DEVICES=1 python scripts/eval.py \
  --environment DROID-FoodBussing \
  --policy.port 8000 \
  --run-folder runs/test
```

First launch JIT-compiles the CUDA extensions (`diff_surfel_rasterization`, `simple_knn`) — takes 2-5 minutes. Subsequent runs reuse the cache at `~/.cache/torch_extensions/`.

Outputs land in `runs/test/`:
- `episode_*.mp4` (one per rollout, 100 by default)
- `eval_results.csv` (episode, length, success, progress)

## Smoke test

```bash
source .venv/bin/activate
python -c "import polaris, isaaclab, torch; print('torch', torch.__version__, 'cuda', torch.cuda.is_available())"
```

Expected:

```
torch 2.4.1+cu121 cuda True
```

## Notes for future driver upgrades

If/when the system driver is updated to ≥ 535.161.07, the `driver-requirements.json` patch becomes unnecessary and can be reverted. The torch index, version pin, and `CUDA_HOME` workaround should also be revisited — with a newer driver you may be able to use `cu124`/`cu126` torch wheels and skip the pixi nvcc.
