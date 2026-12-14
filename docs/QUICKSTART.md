# Decoder Lab: 5-minute quickstart

This is the shortest path from a checkout to a working run. It uses CPU and a
small offline demo. PyTorch downloads can take longer than five minutes; the
time estimate is for the steps after the required tools and packages are
available.

For CUDA setup and the complete workflow, continue to the [guide](GUIDE.md).

## 1. Create a Python environment

Run commands from the project root. Python 3.10 or newer is declared.

**Windows PowerShell:**

```powershell
py -3 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

If PowerShell blocks activation, use `.\.venv\Scripts\python.exe` in place of
`python` below; changing the system execution policy is not required.

**Windows Command Prompt:**

```bat
py -3 -m venv .venv
.venv\Scripts\activate.bat
```

**Linux, macOS or WSL2 (Bash/Zsh):**

```bash
python3 -m venv .venv
source .venv/bin/activate
```

In WSL2, run the Linux commands inside the distribution and create a separate
Linux environment; do not reuse a Windows `.venv`.

## 2. Install PyTorch and Decoder Lab

On Windows, Linux or WSL2, install the CPU PyTorch wheel:

```sh
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
```

On macOS, install the standard PyTorch package:

```sh
python -m pip install torch
```

Then install the project:

```sh
python -m pip install -e .
```

## 3. Verify and run the demo

```sh
python scripts/check_environment.py --device cpu
decoderlab-demo --output-dir runs/demo
```

The environment check runs a small CPU computation. The demo creates its
artifacts under `runs/demo`; choose a new output directory for another run.

## If something goes wrong

- If `decoderlab-demo` is not found, confirm the virtual environment is active
  and that `python -m pip install -e .` completed in that same environment.
- If `python` resolves to another installation, use the virtual environment's
  Python executable explicitly.
- If your goal is CUDA rather than the CPU demo, follow the
  [CUDA setup](GUIDE.md#choose-a-compute-backend).

The demo is an educational pipeline using repeated synthetic text and a tiny
model. It demonstrates setup and saved artifacts, not model quality. For
experiment results and tested environments, see [Results](RESULTS.md).
