# Phase 4: Learn vLLM as an inference engine

Prepared on 1 December 2026. Previous: [Phase 3](phase-03-inference-foundations.md). Next: [Phase 5](phase-05-kv-cache.md).

## What you will understand

vLLM is an inference and serving engine for trained models. It tokenizes inputs, schedules model work, manages KV memory, runs model computations, and returns generated tokens. This phase follows one request through that machinery and then introduces a small competing workload.

An HTTP request does not own a dedicated GPU for its entire lifetime. The scheduler can select work from several requests at each iteration. A waiting request, a scheduled request, a model execution, and an HTTP stream are different objects. Continuous batching changes the set of participating requests as work completes and new work becomes eligible.

```mermaid
flowchart LR
  C[Client] --> A[API and tokenizer]
  A --> Q[Request queue]
  Q --> S[Scheduler and KV allocation]
  S --> W[Worker and model runner]
  W --> K[Attention and other kernels]
  K --> T[Sample next token]
  T --> S
  T --> O[Detokenize and stream]
  O --> C
```

The loop produces new tokens. Reusing KV state avoids repeating some work for earlier tokens. It does not eliminate model execution for the new output.

## Execution lanes and evidence boundary

- **Mac lane:** the current official vLLM documentation links to the community-maintained **vLLM Metal** plugin, using MLX and Metal. Its current installer requires Apple Silicon and macOS 15 or later. We check your actual OS below. CUDA flags and kernel behavior do not automatically apply to this lane. [Official installation](https://docs.vllm.ai/projects/vllm-metal/en/latest/installation/)
- **Linux GPU extension:** use a supported Linux accelerator environment. This is optional for the local-first curriculum and is not an instruction to rent or modify a remote machine.
- **Code-study lane:** if either runtime preflight fails, complete the source and queue-model exercises, mark runtime labs deferred, and continue reading. Do not label those labs executed.

The measurements below cover native Metal and separate Linux ARM64 CPU runs. Keep their results separate when interpreting latency. The [experiment record](EXPERIMENTS.md) groups the saved measurements by platform.

Budget: start with a 0.5B model, context 2,048, maximum four active sequences, output at most 256 tokens, and a 256 MiB KV pool. These are teaching limits, not a production configuration. Dependencies can occupy multiple GiB; reserve at least 12 GiB of free disk before installation. The model helper refuses a repository larger than 2 GiB. Quantized model weights are only part of process memory.

## Guided checkpoint 4.1: from a generation loop to an engine

Phase 3 let us implement and inspect one request ourselves: tokenize, run
prefill, retain KV, select tokens and decode. The support application now needs
those operations packaged into a service that can accept requests, schedule
work, manage memory across requests and return results. This is the inference
engine layer we will study next.

```mermaid
flowchart LR
    C[Application requests] --> A[API and request preparation]
    A --> S[Queue and scheduler]
    S --> R[Model runner: prefill and decode]
    R --> T[Token selection and output]
    T --> S
    T --> O[Response or stream]
```

The present checkpoint checks the Mac and retrieves source. The current
[vLLM Metal installation guide](https://docs.vllm.ai/projects/vllm-metal/en/latest/installation/)
requires Apple Silicon/macOS15+ and documents an installer with a custom venv.
The [plugin repository](https://github.com/vllm-project/vllm-metal) identifies
upstream vLLM as supplying the API, scheduler and block manager, with Metal/MLX
handling the Apple execution path. We will distinguish this backend from CUDA
when discussing performance or kernel internals. These primary pages were
checked on 17 December 2026. The device probe and generation each have their own evidence below.

First create the independent workspace and collect the hardware facts that
will guide the later installation and model size:

```bash
export ENGINE_LAB="$HOME/Projects/learning/inference-lab/engine-lab"
mkdir -p "$ENGINE_LAB/src" "$ENGINE_LAB/evidence"
uname -m
sw_vers -productVersion
system_profiler SPHardwareDataType | grep -E 'Model Name:|Chip:|Memory:'
df -h "$ENGINE_LAB"
```

Next retrieve the core engine and Apple plugin. Cloning retrieves source for
study; it does not install or launch either runtime. The guards preserve an
existing checkout. If a target exists but is not a Git checkout, the SHA command
will fail visibly rather than replacing the directory.

```bash
if [ ! -e "$ENGINE_LAB/src/vllm" ]; then
  git clone --filter=blob:none https://github.com/vllm-project/vllm.git "$ENGINE_LAB/src/vllm"
fi
if [ ! -e "$ENGINE_LAB/src/vllm-metal" ]; then
  git clone --filter=blob:none https://github.com/vllm-project/vllm-metal.git "$ENGINE_LAB/src/vllm-metal"
fi
git -C "$ENGINE_LAB/src/vllm" rev-parse HEAD \
  | tee "$ENGINE_LAB/evidence/vllm-study-sha.txt"
git -C "$ENGINE_LAB/src/vllm-metal" rev-parse HEAD \
  | tee "$ENGINE_LAB/evidence/metal-study-sha.txt"
```

Keep these two source revisions with the runtime version. A cloned repository can differ from the code in an installed wheel. The following checkpoints distinguish source inspection, a small device test and actual model serving.

## 4.1a: What vLLM does in our application

vLLM provides model inference and serving that applications can call. A loaded
model receives token inputs and produces scores. The engine manages the larger
request lifecycle: preparing input, scheduling token work, allocating KV state,
executing model workers, applying selection/stopping rules, and returning output.
It can be used through a Python interface or an API server.

The product map for this phase is:

```mermaid
flowchart LR
    A[Application request] --> P[API and input preparation]
    P --> S[Request queue and scheduler]
    S --> K[KV memory management]
    K --> R[Model runner and hardware execution]
    R --> T[Token selection and request-state update]
    T --> S
    T --> O[Generated output or stream]
```

Begin with vLLM itself. For a wider view, see [how the engine fits into a service](assets/phase-04/ecosystem-placement-reference.md).

The Mac inventory reports Apple M4 Pro, 48 GB RAM, arm64, macOS 26.7.1
and 318 GiB free at inspection. Both source HEADs were independently read:
vLLM 57fde4f96e41f5f6139b168a713f55d8b842bb1a and
Metal plugin a83db87d6868f71cd8db1282f0856088c62f3781. These identify study
snapshots, not the installed release. Use the installation and generation records below to identify the runtime.

On this Mac, the Metal plugin supplies Apple-specific model execution through
its worker/runner. The core engine supplies serving, scheduling and KV management.
Our first runtime milestone is one request returning generated output; then we
will introduce competing requests and inspect scheduling/memory behavior.

## 4.1b: Release versions, hardware targets and plugins

A release number such as 0.35.0 identifies a software release. A name such as
vllm-metal identifies a hardware-adaptation plugin. They are different axes:
core vLLM and a hardware plugin can each have their own release versions.
Build labels and dependencies introduce further version numbers.

Examples of execution paths include NVIDIA GPUs through CUDA, AMD GPUs through
ROCm, CPUs through the CPU installation path, Apple GPUs through the Metal
plugin, and Google TPUs through a TPU/JAX stack. Not every path is a separately
named package, and features/install methods vary. Choose the path for the
hardware being used; installing every target is unnecessary.
[GPU installation](https://docs.vllm.ai/en/latest/getting_started/installation/gpu/),
[CPU installation](https://docs.vllm.ai/en/latest/getting_started/installation/cpu/),
[TPU/JAX installation](https://docs.vllm.ai/projects/vllm-jax/en/latest/getting_started/installation/).

For our M4 Pro, the intended stack is vLLM core plus the Apple Metal plugin and
its MLX execution stack. The installed core's +cpu wheel suffix alone does not
establish the selected runtime device. Installed source registers a Metal
platform plugin and keeps some PyTorch-facing fields CPU-compatible; MLX's
execution device is selected separately. Runtime registration and a GPU operation
need direct checks, followed by model loading and generation.

## 4.1c: Software packages and operating-system processes

The common vLLM engine supplies serving, request queues, scheduling and KV block
allocation. Hardware execution is specialized. The core repository also contains
hardware-specific implementations, so calling the entire core hardware-independent
would be too broad. On this Mac, vllm-metal provides the Apple-specific platform,
worker and model runner, using MLX and Metal for the selected execution path.

Two installed packages do not imply two services. vLLM discovers the installed
plugin through Python package entry-point metadata. The installed Metal wheel
registers metal = vllm_metal:register in vllm.platform_plugins; registration returns
vllm_metal.platform.MetalPlatform when available. The engine then imports and
calls the selected implementations. This integration needs no separate Metal
HTTP service or port. See the [plugin design](https://docs.vllm.ai/en/latest/design/plugin_system/)
and [Metal project documentation](https://docs.vllm.ai/projects/vllm-metal/en/latest/).

For the installed 0.35.0 core/plugin pair, a single-device setup with default
executor settings selects uni. Its worker is an object in the engine process.
The standard serving frontend and engine communicate across a process boundary
using ZeroMQ messages. The diagram follows the installed source. The
[two-process observation](assets/phase-04/first-chat-and-ipc.md) connects
the diagram to the running Mac lab.

```mermaid
flowchart TB
    C[Application] -->|HTTP request| A
    subgraph P1[API server process]
        A[API handling and input preparation]
    end
    A <-->|Local IPC via ZeroMQ| S
    subgraph P2[Engine process: default single-device executor]
        S[Core scheduler and KV block manager]
        S -->|Python method calls through executor| W[Metal plugin worker and model runner]
        W --> M[MLX execution]
    end
    M <-->|Metal GPU commands and results| G[Apple GPU]
```

Scheduler output describes work such as which requests and token positions to
process. The executor passes that work to the worker/runner; execution results
return to the engine for request-state updates and onward output. Metal/MLX
handles the actual device operations. A multi-worker or distributed executor
can introduce additional process boundaries and communication mechanisms.

Installed source anchors inspected without importing a model:
vllm_metal/platform.py selects MetalWorker and the default uni executor;
vllm/v1/executor/uniproc_executor.py constructs WorkerWrapperBase and invokes
worker methods in-process; vllm_metal/v1/worker.py constructs MetalModelRunner
and delegates execute_model to it. The engine-client ZMQ boundary is described
in the [architecture overview](https://docs.vllm.ai/en/latest/design/arch_overview/).
The core source and installed plugin were checked on 17 December 2026. Actual
serving-process inspection follows in section 4.5.

## 4.1d: Who provides MLX, and why Python can coordinate fast inference

Follow-up discussion, 19 December 2026: MLX is a separate array and machine
learning framework from Apple machine learning research. It is not authored by
vLLM as a private GPU adapter. The Metal plugin uses its array operations,
execution facilities and Apple GPU backend. MLX also has CPU execution, so it
is more than a GPU driver. A hardware family needs compatible execution
backends and kernels; a new library is not necessarily required for each
individual GPU model. [MLX project](https://github.com/ml-explore/mlx).

The installed distributions are separate software packages:

| Installed distribution | Relevant responsibilities in this lesson |
| --- | --- |
| vllm | Engine, scheduler and KV allocation bookkeeping |
| vllm-metal | Platform integration, Metal worker and model runner |
| mlx | Array framework, native execution and device operations |

The first two expose the Python packages vllm and vllm_metal respectively;
MLX is imported through mlx. A package is a way to distribute code. A process
is a running program with its own address space. In the previously inspected
default uni setup, code from these packages participates in the same engine
process. Scheduler-to-worker calls and the transition into a native library
do not inherently send IPC messages. The separate API frontend still uses
ZeroMQ IPC with EngineCore. Parallel/distributed configurations can differ.

KV management has two complementary layers. Core bookkeeping tracks which
request owns which logical/physical cache blocks and what can be reused or
freed. The execution backend allocates/accesses array storage and computes,
writes and reads the actual K/V values. Core allocation bookkeeping is not
the numerical implementation of every cache operation.

The entire inference stack is not interpreted Python. In the inspected Metal
package, model_runner.py imports mlx.core and submits model operations;
metal/mlx_bindings.cpp exposes native functions with nanobind, and
metal/kernels_v2/pagedattention.metal contains GPU arithmetic. These files
establish implementation structure, not that our not-yet-started model used a
particular kernel. A Python call into native code is a language boundary inside
a process; GPU command submission is a device-execution boundary. Neither is
the same thing as API-to-engine IPC.

```mermaid
flowchart LR
    P[Python scheduling and model orchestration]
    N[Compiled native runtime and bindings]
    G[GPU kernels]
    P -->|Function calls within engine process| N
    N -->|Metal command submission| G
```

The [vLLM Rust frontend proposal](https://github.com/vllm-project/vllm/issues/40846)
gives two reasons for the project's emphasis on Python. It lets more
contributors work on the code and gives them access to libraries such as
PyTorch and Triton. The [original vLLM paper, section 5](https://arxiv.org/pdf/2309.06180#page=9)
describes Python scheduling and block management alongside compiled GPU code.

A client in Go, Rust or Java can call the [HTTP chat endpoint](https://docs.vllm.ai/en/latest/serving/online_serving/openai_compatible_server/)
when the server is reachable. Our curl call already demonstrated this
language-independent interface. A deployment bound to 127.0.0.1 accepts
local connections. In the offline lab the Python program instead calls
`LLM.chat()` directly. The [Rust frontend roadmap](https://github.com/vllm-project/vllm/issues/44280)
describes how the project can replace the HTTP frontend while keeping the
engine interface. An offline Python call bypasses that HTTP frontend.

Python overhead still matters. Small decode steps, many concurrent requests,
serialization, allocation and repeated dispatch can make CPU coordination a
bottleneck. Profile the actual workload before estimating the benefit of a
rewrite. No Python-versus-Rust/Go benchmark was run here. The tiny GPU
probe checked matrix multiplication. Section 4.5 records the subsequent
model load and successful chat response.

## 4.1 Prepare a separate workspace and inventory

The scripts travel with the book. The model and installation live in a separate workspace. We need both paths, and a new terminal won't remember the first one's exports.

**Repeat this first block in each new terminal.** Start in the extracted book folder containing `lab`, the lab folder containing `inference-learning-workbook`, or the workbook itself. If you already ran this check in the chapter, keep the values it printed.

```bash
if [ -f "$PWD/lab/inference-learning-workbook/assets/engine-labs/model_snapshot.py" ]; then
  export WORKBOOK="$PWD/lab/inference-learning-workbook"
elif [ -f "$PWD/inference-learning-workbook/assets/engine-labs/model_snapshot.py" ]; then
  export WORKBOOK="$PWD/inference-learning-workbook"
elif [ -f "$PWD/assets/engine-labs/model_snapshot.py" ]; then
  export WORKBOOK="$PWD"
else
  unset WORKBOOK SR_BOOK
  printf '%s\n' 'Open the extracted book or lab folder and run this check again.' >&2
fi
if [ -n "${WORKBOOK:-}" ]; then
  export SR_BOOK="$WORKBOOK"
  ls "$WORKBOOK/assets/engine-labs/model_snapshot.py"
fi
```

Continue once the check prints the path to `model_snapshot.py`. `WORKBOOK` and `SR_BOOK` are two names for that workbook. Keep the directory in place while you work through this chapter.

Now create the workspace for the engine. These commands leave the router stack alone.

```bash
export LEARN_ROOT="$HOME/Projects/learning/inference-lab"
export ENGINE_LAB="$LEARN_ROOT/engine-lab"
mkdir -p "$ENGINE_LAB/src" "$ENGINE_LAB/models" "$ENGINE_LAB/evidence"
uname -m
sw_vers -productVersion
df -h "$LEARN_ROOT"
```

Expected on your Mac: `arm64`, an actual macOS version, and enough free disk. If macOS is below 15, stop the Metal installation branch. Upgrading your OS is a separate decision. The small CPU exercises in Phase 3 remain available.

## 4.2 Clone and pin the source you will study

Cloning code does not install the engine. The first clone selects the repository's current default branch; recording and detaching its SHA makes that particular source reading reproducible. No later command here pulls a new revision automatically.

```bash
if [ ! -d "$ENGINE_LAB/src/vllm/.git" ]; then
  git clone --filter=blob:none https://github.com/vllm-project/vllm.git "$ENGINE_LAB/src/vllm"
fi
if [ ! -d "$ENGINE_LAB/src/vllm-metal/.git" ]; then
  git clone --filter=blob:none https://github.com/vllm-project/vllm-metal.git "$ENGINE_LAB/src/vllm-metal"
fi
git -C "$ENGINE_LAB/src/vllm" rev-parse HEAD > "$ENGINE_LAB/evidence/vllm-study-sha.txt"
git -C "$ENGINE_LAB/src/vllm-metal" rev-parse HEAD > "$ENGINE_LAB/evidence/metal-installer-sha.txt"
git -C "$ENGINE_LAB/src/vllm" switch --detach "$(cat "$ENGINE_LAB/evidence/vllm-study-sha.txt")"
git -C "$ENGINE_LAB/src/vllm-metal" switch --detach "$(cat "$ENGINE_LAB/evidence/metal-installer-sha.txt")"
```

Map current files by searching instead of trusting old paths:

```bash
grep -rnE 'class Scheduler|class .*ModelRunner|class EngineCore' "$ENGINE_LAB/src/vllm/vllm/v1" > "$ENGINE_LAB/evidence/vllm-code-map.txt"
grep -rnE 'def create_chat_completion|class OpenAIServing' "$ENGINE_LAB/src/vllm/vllm/entrypoints" >> "$ENGINE_LAB/evidence/vllm-code-map.txt"
grep -rnE 'block_table|KVCacheManager|allocate_slots' "$ENGINE_LAB/src/vllm/vllm/v1" > "$ENGINE_LAB/evidence/vllm-kv-map.txt"
```

Open one hit per layer. Write down the input and output of API handling, scheduler selection, KV allocation, and model execution. Search nearby tests for each symbol. A source hit identifies code to investigate; it does not establish that your eventual runtime selected that implementation.

## 4.3 Install the native Mac lane in its own environment

This checkpoint installs the runtime and records what actually resolved. Model
download and generation are the following checkpoint. The current official
[installation guide](https://docs.vllm.ai/projects/vllm-metal/en/latest/installation/)
and [v0.35.0 release](https://github.com/vllm-project/vllm-metal/releases/tag/v0.35.0)
were checked on 17 December. That stable release publishes Python 3.13 macOS
arm64 wheels and declares its compatible vLLM core release. The --stable flag
resolves the latest stable at execution time, so record the actual installed
versions rather than assuming they will still be 0.35.0.

Use the Python 3.13 family in a dedicated .venv-metal313, recording the exact
patch selected. The official plugin supports this minor version. For future
performance work, our helper checks the core repository's baseline of
Python 3.13.13 or newer within that family. The earlier exact 3.13.18 command
was too restrictive for the installed uv download catalogue. The
subsequent installer requested 3.13 and selected 3.13.16; the existing environment
should be retained rather than recreated to match an unavailable patch pin.
The Phase 3 environment remains a separate interpreter and package set.

An installer behavior matters here: the pinned checkout's install.sh detects
an adjacent scripts/lib.sh and chooses editable source installation/native
building, even when --stable was passed. To select the release-wheel branch,
copy only install.sh to a standalone directory without scripts/lib.sh.
The installer fetches its shared helper from upstream main on that branch;
copying the pinned script does not fully pin that helper or transitive packages.
We preserve the installer digest and resolved environment as evidence.

If you arrived here from another page, [start at section 4.1](#41-prepare-a-separate-workspace-and-inventory). Section 4.2 supplies the `install.sh` file that the next step copies.

### A. Prepare the environment and standalone installer

```bash
export ENGINE_LAB="$HOME/Projects/learning/inference-lab/engine-lab"
uv --version
mkdir -p "$ENGINE_LAB/release-installer" "$ENGINE_LAB/evidence"
cp "$ENGINE_LAB/src/vllm-metal/install.sh" "$ENGINE_LAB/release-installer/install.sh"
shasum -a 256 "$ENGINE_LAB/release-installer/install.sh" \
  > "$ENGINE_LAB/evidence/metal-installer-sha256.txt"
if [ ! -d "$ENGINE_LAB/.venv-metal313" ]; then
  uv venv --python 3.13 --seed "$ENGINE_LAB/.venv-metal313"
fi
"$ENGINE_LAB/.venv-metal313/bin/python" --version
```

The helper environment's minor version must be 3.13; its patch should meet the
recorded baseline. Do not delete an existing environment merely to activate it.
If a preparation command fails, retain the error before proceeding.

### B. Install the stable core/plugin pair

```bash
(
  set -e
  set -o pipefail
  command -v uv >/dev/null
  test ! -e "$ENGINE_LAB/release-installer/scripts/lib.sh"
  VLLM_METAL_PYTHON=3.13 \
  VLLM_METAL_VENV="$ENGINE_LAB/.venv-metal313" \
    bash "$ENGINE_LAB/release-installer/install.sh" --stable \
    2>&1 | tee "$ENGINE_LAB/evidence/metal-install.log"
)
```

The subshell keeps failure-handling settings local, and pipefail preserves an
installer failure through tee. The installer activates the target venv in its
child shell; it does not activate it in your parent terminal. We therefore use
full executable paths afterward. The selected core/plugin wheels are prebuilt;
that does not guarantee every transitive dependency will avoid a source build.
Failed installs can leave a partly populated target venv and a useful log.

### C. Record versions and check the CLI

After the installer reports completion:

```bash
VLLM_PYTHON="$ENGINE_LAB/.venv-metal313/bin/python"
"$ENGINE_LAB/.venv-metal313/bin/vllm" --version
uv pip freeze --python "$VLLM_PYTHON" \
  > "$ENGINE_LAB/evidence/metal-environment.txt"
"$VLLM_PYTHON" "$WORKBOOK/assets/engine-labs/inspect_runtime.py" \
  --output "$ENGINE_LAB/evidence/metal-runtime.json"
"$ENGINE_LAB/.venv-metal313/bin/vllm" serve --help \
  > "$ENGINE_LAB/evidence/metal-serve-help.txt"
```

The metadata helper reads installed distribution information without importing
a model or executing inference. A successful CLI/metadata check establishes
those surfaces only. Model loading, Metal execution and an actual generated
response remain to be tested in the next checkpoint. Preserve errors and logs
if setup fails. The source checkouts remain code-study snapshots; their SHAs
are distinct from the installed release's runtime metadata.

### Observed installation result

The saved metadata, timestamped 17 December 2026 at 15:24:33.625339 UTC,
was read without importing the engine or executing a model. It records native
arm64 Python 3.13.16, vLLM 0.35.0+cpu, Metal 0.35.0, MLX 0.32.5,
mlx-lm 0.32.3.dev12+g4cfc64784 (commit 4cfc6478473b0668ede3eb0cc93f2a9181a15052),
Torch 2.16.0.dev20261130 and Transformers 5.25.1.
[Preserved runtime metadata](assets/phase-04/installed-runtime.json).

The installer log confirms that it created the 3.13.16 environment after the
initial exact 3.13.18 creation failed. It later installed the core and plugin,
then applied the plugin's own requirements-torch.txt. That installed file
explicitly pins nightly Torch, torchvision and torchaudio for MPS submission
improvements. A stable core/plugin release can therefore intentionally depend
on development builds of another library.

A read-only uv pip check found one actual incompatibility among 182 packages:
core metadata requires Torch 2.14.0 on Darwin, while the plugin requests the
installed 2.16 nightly. This is a real static constraint mismatch, despite the
intentional override. It is not a clean dependency check, and it does not by
itself establish a runtime failure. Do not silently downgrade Torch to satisfy
core metadata while ignoring the plugin's own requirements.
[Recorded dependency result](assets/phase-04/dependency-check.txt).

The saved serve-help file contains valid CLI help. The reported Triton warning
comes from Torch catching an ImportError while inspecting Triton kernels,
logging the condition and returning an empty list. That exact site is nonfatal
by itself. It neither requires installing Triton for this Mac exercise nor
proves that every later engine path works. At this checkpoint we had only inspected the installation.

### D. Check platform selection and a tiny Metal GPU operation

This next probe imports the platform, prints its actual class,
checks Metal availability, and explicitly executes a 2x2 MLX matrix product on
the GPU. It does not download weights, load a model or start a server.

```bash
"$ENGINE_LAB/.venv-metal313/bin/python" \
  "$WORKBOOK/assets/engine-labs/check_metal_runtime.py" \
  --output "$ENGINE_LAB/evidence/metal-device-check.json"
```

If you switched terminals, repeat the workbook check in section 4.1 first.
The expected matrix product is [[7,10],[15,22]]. Look for the selected class
vllm_metal.platform.MetalPlatform and the actual operation result. A passing result establishes platform registration and one GPU operation. Actual model generation is tested separately.

Observed result at 15:54:51.291306 UTC on 17 December 2026: platform
vllm_metal.platform.MetalPlatform was selected, MLX reported Metal available,
and the explicitly requested GPU matrix product returned [[7,10],[15,22]].
See the [saved device probe](assets/phase-04/metal-device-check.json). Platform registration and this tiny GPU operation
passed. The subsequent model run tested generation and API serving separately. The
earlier Torch dependency metadata conflict remains recorded separately.

## 4.4 Pin and download a small model

The tiny GPU probe established that one numerical operation worked. We now
ask the larger question: can the installed engine load actual weights,
prepare a prompt, run prefill/decode and return generated text over HTTP?
The [24 December run](assets/phase-04/first-chat-and-ipc.md) shows the first request that successfully generated text.

Use `mlx-community/Qwen2.5-0.5B-Instruct-4bit`, an MLX quantization of the Qwen2.5 model. It is a small teaching model; do not judge engine quality from its answers. The model card identifies its MLX conversion, and the Metal documentation lists the Qwen2.5 family. Its exact repository size and revision are checked before downloading. [Model repository](https://huggingface.co/mlx-community/Qwen2.5-0.5B-Instruct-4bit), [supported model families](https://docs.vllm.ai/projects/vllm-metal/en/latest/supported_models/).

The suffix 4bit describes weight quantization, not the KV cache dtype. The
download creates files on disk; only the later serve command loads them into
the inference runtime. Restore terminal variables without reinstalling:

```bash
export ENGINE_LAB="$HOME/Projects/learning/inference-lab/engine-lab"
VLLM_PYTHON="$ENGINE_LAB/.venv-metal313/bin/python"
export MODEL_DIR="$ENGINE_LAB/models/qwen05-mlx"
mkdir -p "$ENGINE_LAB/models" "$ENGINE_LAB/evidence"
"$VLLM_PYTHON" --version

"$VLLM_PYTHON" "$WORKBOOK/assets/engine-labs/model_snapshot.py" \
  --repo mlx-community/Qwen2.5-0.5B-Instruct-4bit \
  --revision a5339a4131f135d0fdc6a5c8b5bbed2753bbe0f3 \
  --output "$MODEL_DIR" \
  --manifest "$ENGINE_LAB/evidence/qwen05-mlx-model.json"
```

The helper resolves the model commit, checks file sizes, and downloads that exact commit without an HF token. It records download completion separately from successful model loading. If rerunning later, pass `--revision` with the recorded revision; the default `main` may have moved. A receipt naming a different commit causes a stop instead of silently mixing revisions.

## 4.5 Start one model, with bounded memory

**Online generation passed on 24 December.** See [the queue request, two processes and their Unix sockets](assets/phase-04/first-chat-and-ipc.md).
The [distributed walkthrough](assets/phase-04/distributed-request.md) follows
the same question through replicas, a remote engine and a split model.
The [download receipt](assets/phase-04/qwen05-mlx-model.json)
records revision `a5339a4131f135d0fdc6a5c8b5bbed2753bbe0f3`. All five flags
appeared in the saved help. The [first launch log](assets/phase-04/first-startup.txt)
shows why the initial requests timed out. Startup began at 21:59:53 and the
chat headers file was empty at 22:00:41. The engine loaded Qwen at 22:01:08,
completed warm-up at 22:01:10 and announced the server at 22:01:11. Then
Uvicorn logged `Application startup complete.` The API process (66221) was
subsequently observed listening on 127.0.0.1:8010. The engine process (66278)
selected MLX GPU 0 and initialized 1,365 blocks of 16 tokens each.

The minute between Gloo's loopback warning and the next log entry is visible.
Its cause is unknown. The model loader's reported 0.09 seconds measures only
one step of the roughly 78-second launch. The client subsequently received
HTTP 200 and 57 generated tokens through the chat endpoint.

During `serve --help=all`, [PyTorch's Triton discovery function](https://github.com/pytorch/pytorch/blob/main/torch/_library/triton.py)
caught an import error and returned an empty list. That list concerns Triton
kernels only. It says nothing about whether MLX can use the Apple GPU.
The [Metal plugin](https://docs.vllm.ai/projects/vllm-metal/en/latest/) uses MLX
for this lab. Leave dependencies unchanged and check actual startup next.

Use **Terminal A**, and leave it in the foreground so `Ctrl-C` stops exactly the server you launched. First verify the flags exist in your installed help:

```bash
"$ENGINE_LAB/.venv-metal313/bin/vllm" serve --help=all \
  > "$ENGINE_LAB/evidence/metal-serve-help-all.txt"
grep -E -- '--max-model-len|--max-num-seqs|--max-num-batched-tokens|--kv-cache-memory-bytes|--enable-prefix-caching' \
  "$ENGINE_LAB/evidence/metal-serve-help-all.txt"
lsof -nP -iTCP:8010 -sTCP:LISTEN
```

The earlier serve --help receipt is abbreviated and cannot establish absence
of flags. The full help command above is the appropriate check. No listener
output on 8010 is the desired starting state; lsof then normally exits 1.
If occupied, identify its owner; do not kill it blindly. Choose another explicit
port and update every client command if necessary. If the download failed or
the flag check has no matches, stop before launching and inspect that error.

```bash
(
  set -o pipefail
  unset VLLM_PYTHON
  VLLM_METAL_BACKEND=mlx VLLM_MLX_DEVICE=gpu HF_HUB_OFFLINE=1 \
    "$ENGINE_LAB/.venv-metal313/bin/vllm" serve "$MODEL_DIR" \
      --host 127.0.0.1 --port 8010 --served-model-name lab-engine \
      --max-model-len 2048 --max-num-seqs 4 --max-num-batched-tokens 512 \
      --kv-cache-memory-bytes 268435456 --enable-prefix-caching \
      2>&1 | tee "$ENGINE_LAB/evidence/vllm-metal-server.log"
)
```

The server binds only to this Mac's loopback interface. The client-visible
model alias is lab-engine. The 2,048-token limit covers the prompt and output;
four sequences bounds active requests, and 512 limits the scheduler's per-step
token budget, allowing a longer prompt to be chunked. The explicit byte budget
is 256 MiB for KV storage, not a cap on total process memory. Weights,
activations and workspace need additional memory. Prefix caching is declared
explicitly for later lessons; one generated response does not prove a prefix
hit. The environment variables select the intended MLX/GPU path and make
Hugging Face loading use local files after the successful download.

Wait for `Application startup complete.` in Terminal A. Keep it running.
The launch subshell unsets the workbook's helper variable `VLLM_PYTHON` to
avoid passing it to vLLM as an unknown setting. This leaves the parent shell
alone. Use **Terminal B** for the checks below. Metal's current
documentation describes the KV controls; installed help/source and actual
startup determine this run. [Metal memory configuration](https://docs.vllm.ai/projects/vllm-metal/en/latest/configuration/)

```bash
export ENGINE_LAB="$HOME/Projects/learning/inference-lab/engine-lab"
VLLM_PYTHON="$ENGINE_LAB/.venv-metal313/bin/python"
(
  set -e
  curl --noproxy '*' --fail --silent --show-error --max-time 10 \
    --output /dev/null --write-out 'Health HTTP %{http_code}\n' \
    http://127.0.0.1:8010/health
  curl --noproxy '*' --fail --silent --show-error --max-time 10 \
    --output "$ENGINE_LAB/evidence/vllm-models.json" \
    http://127.0.0.1:8010/v1/models
  "$VLLM_PYTHON" -m json.tool "$ENGINE_LAB/evidence/vllm-models.json"
)
```

Continue only when health returns 200 and the model list includes `lab-engine`.
If curl reports 000, no HTTP status arrived. Check `lsof -nP -iTCP:8010 -sTCP:LISTEN`
and the last lines of the launch log. An empty input or a missing output file
can cause a secondary Python error. The subshell above stops at a failed request.

```bash
if curl --noproxy '*' --fail-with-body --silent --show-error --connect-timeout 5 --max-time 120 \
  --dump-header "$ENGINE_LAB/evidence/vllm-first.headers.txt" \
  --output "$ENGINE_LAB/evidence/vllm-first.response.json" \
  --write-out 'HTTP %{http_code}\nTotal seconds: %{time_total}\n' \
  -H 'Content-Type: application/json' \
  --data-binary @- \
  http://127.0.0.1:8010/v1/chat/completions <<'JSON'
{
  "model": "lab-engine",
  "messages": [{"role": "user", "content": "Explain a queue in two sentences."}],
  "temperature": 0,
  "max_tokens": 96,
  "stream": false
}
JSON
then
  "$VLLM_PYTHON" -m json.tool "$ENGINE_LAB/evidence/vllm-first.response.json"
fi
```

Success requires HTTP 200 and actual nonempty generated message content.
Inspect usage and finish_reason: stop means a stopping condition was reached;
length means the token cap was reached and is not by itself a server failure.
Do not claim a benchmark from this first request. If startup fails, preserve
the server log and its traceback before changing packages. The previously
recorded Torch metadata conflict has not been repaired or dismissed.

At the later streaming checkpoint, the existing helper can make an additional
request and record client timing. It is separate from the first nonstreaming
request above:

```bash
python3 "$WORKBOOK/assets/engine-labs/http_probe.py" \
  --base-url http://127.0.0.1:8010 --model lab-engine \
  --prompt 'Explain a queue in two sentences.' --max-tokens 48 \
  --label vllm-metal-first --output "$ENGINE_LAB/evidence/vllm-first.jsonl"
```

Success requires an actual generated response in the JSONL file with no recorded error. Health and a listed model do not prove generation. Read the saved output, usage, finish reason, and timings.

### Compare with offline generation

Can the same model answer the same question while the HTTP server is stopped?
An evaluation job that already has its questions in Python can call vLLM
directly. The script owns the engine for the duration of the job. Using
`LLM.chat()` preserves the chat template, unlike passing a bare string to
`LLM.generate()`. [vLLM offline inference](https://docs.vllm.ai/en/latest/serving/offline_inference/)

```text
Online    curl  -> HTTP :8010 -> vLLM API  -> EngineCore -> MLX -> Qwen
Offline   Python script       -> LLM.chat  -> EngineCore -> MLX -> Qwen
```

If the lab server is still running, press Control-C once in its original
terminal. Wait for the prompt to return so the two model copies do not
compete for memory. Check the port before starting the script.

```bash
export ENGINE_LAB="$HOME/Projects/learning/inference-lab/engine-lab"
export VLLM_PYTHON="$ENGINE_LAB/.venv-metal313/bin/python"
lsof -nP -iTCP:8010 -sTCP:LISTEN
```

Expect no listener. If a process is listed, identify it before continuing.
Read [offline_chat.py](assets/engine-labs/offline_chat.py) and run it as a
file so the macOS worker can safely import it. The environment settings
below apply only to this invocation. `HF_HUB_OFFLINE=1` disables Hub access
separately from the choice to invoke the model through Python.

```bash
cat "$SR_BOOK/assets/engine-labs/offline_chat.py"
env -u VLLM_PYTHON HF_HUB_OFFLINE=1 VLLM_METAL_BACKEND=mlx VLLM_MLX_DEVICE=gpu \
  "$VLLM_PYTHON" "$SR_BOOK/assets/engine-labs/offline_chat.py" --lab "$ENGINE_LAB"
```

Look for a nonempty answer and a timestamped JSON file in the lab's
`evidence` directory. Compare the prompt count with the HTTP run's 37.
If it differs, inspect chat templating and tokenizer settings first.
The two earlier HTTP examples both had 57 completion tokens but differed
in the final phrase. Exact wording is not a pass criterion.

In the installed vLLM source, `SyncMPClient` uses synchronous calls to a
separate EngineCore over ZeroMQ. `InprocClient` places EngineCore inside
the caller's process. Check the reported value. Removing HTTP still
allows internal IPC. Engine initialization and one chat call are timed
separately. Neither is a controlled estimate of HTTP overhead.

#### What the offline run showed

The 28 December 2026 run produced a complete answer through `LLM.chat()`.
The Python program was the caller. EngineCore still ran in its own process.

```mermaid
sequenceDiagram
    participant P as Python script (6024)
    participant E as EngineCore (6046)
    P->>E: Initialize the engine and warm up the Metal worker
    P->>E: SyncMPClient sends the prepared queue question via ZeroMQ
    E-->>P: Generated token IDs and finish information
    P->>P: Return the answer and save the result
    P->>E: Process manager sends SIGTERM during cleanup
    E->>E: Metal worker shuts down
```

The PIDs and shutdown order come from the local log. The message path
follows the [engine client implementation](https://docs.vllm.ai/en/latest/api/vllm/v1/engine/core_client/).
We did not capture the offline socket traffic.

| Measurement | Observation |
| --- | --- |
| Engine initialization | 71.2188 s for the Python `LLM(...)` constructor |
| Model loading | 0.08 s reported for the MLX-LM load step within startup |
| Chat call | 0.2848 s after initialization |
| Result | 37 prompt tokens, 57 generated tokens, finish reason `stop` |

The offline text matched the saved HTTP response in `vllm-first.response.json`.
The separate 205 ms curl example ended with a different phrase. These
individual timings cannot isolate HTTP overhead. The useful lesson for
batch jobs is to create the engine once and reuse it across questions.

About a minute elapsed between a Gloo hostname warning and the next rank
log. The timestamps show where the gap occurred, without identifying the
cause. The worker selected MLX GPU 0 and loaded native Metal attention
kernels. The later shutdown line `mode=abort` describes the policy for
unfinished work. The completed answer had already been saved.

Leave the server stopped for the source walkthrough. Restart it before
the online concurrency experiments.

## 4.6 Trace the exact runtime Python package

Our queue experiment had two Python calls. The first, `llm = LLM(...)`,
prepared an engine. The second, `llm.chat(...)`, asked it a question.
If you ask another question using the same object, which parts repeat?

```text
Once per LLM object    LLM(...) -> LLMEngine -> choose a client

For each question      llm.chat(...) -> prepare input -> submit request
                                                           |
                                              SyncMPClient | ZeroMQ
                                                           v
Inside EngineCore      schedule -> execute -> update request state
                           ^                         |
                           +----- unfinished --------+
```

Keep the server stopped. Use the installed vLLM 0.35.0 and Metal packages
from the lab environment. A source clone can be at a different revision.
The commands only read files. The line ranges refer to these builds.

### A. Where did SyncMPClient come from?

```bash
export ENGINE_LAB="$HOME/Projects/learning/inference-lab/engine-lab"
site_dir="$ENGINE_LAB/.venv-metal313/lib/python3.13/site-packages"
vllm_dir="$site_dir/vllm"
metal_dir="$site_dir/vllm_metal"

grep -nF 'LLMEngine.from_engine_args' "$vllm_dir/entrypoints/llm.py"
grep -nE 'make_client\(|asyncio_mode=False|VLLM_ENABLE_V1_MULTIPROCESSING' "$vllm_dir/v1/engine/llm_engine.py"
sed -n '142,150p' "$vllm_dir/v1/engine/core_client.py"
```

Follow `multiprocess_mode and not asyncio_mode`. This is the branch that
returns the client seen in the offline log. The attribute called
`self.engine_core` on `LLMEngine` holds the client in this configuration.
The engine runs in a separate process.

### B. How does one question cross the process boundary?

Start with the queue question. Where did the 37 input tokens enter the
engine? How did 57 generated tokens make their way back to a Python string?
The numbers come from our run. The code below explains the path.

```mermaid
sequenceDiagram
    participant P as Python caller
    participant C as SyncMPClient
    participant E as EngineCore
    P->>P: Render chat and tokenize
    P->>C: Submit the prepared request
    C->>E: ADD over ZeroMQ
    loop Until complete
        par Receiver thread
            E-->>C: Output over ZeroMQ
            C->>C: Queue the output
        and Calling thread
            P->>C: get_output waits for an available result
        end
        C-->>P: Engine output
        P->>P: Process output and check completion
    end
```

**Follow the send path.** The `LLM` class inherits `_run_chat` from
`OfflineInferenceMixin`. The renderer prepares the conversation, then
the engine client sends the request.

```bash
vllm_dir="$HOME/Projects/learning/inference-lab/engine-lab/.venv-metal313/lib/python3.13/site-packages/vllm"
grep -nE 'def chat\(|return self\._run_chat\(' "$vllm_dir/entrypoints/llm.py"
grep -nE 'renderer\.render_chat\(|self\._add_chat_requests\(|self\.llm_engine\.add_request\(' "$vllm_dir/entrypoints/common/offline.py"
sed -n '1551,1575p' "$vllm_dir/renderers/base.py" | grep -E 'render_messages|tokenize_prompts|process_for_engine'
grep -nF 'self.engine_core.add_request(request)' "$vllm_dir/v1/engine/llm_engine.py"
sed -n '1102,1105p' "$vllm_dir/v1/engine/core_client.py"
sed -n '1082,1089p' "$vllm_dir/v1/engine/core_client.py"
```

Read the two client methods in call order. `add_request` passes an `ADD`
message to `_send_input`, which encodes it and calls `send_multipart`.
The prepared request can include token IDs, a request ID and sampling
settings. The original client HTTP JSON plays no role in this offline call.

**Follow the return path.** Look for a receiver thread writing to a queue
and the synchronous caller reading from it.

```bash
sed -n '1030,1079p' "$vllm_dir/v1/engine/core_client.py" | grep -E 'recv_multipart|put_nowait\(outputs\)|Thread\(|outputs_queue.get\('
grep -nE 'engine_core\.get_output\(|output_processor\.process_outputs\(' "$vllm_dir/v1/engine/llm_engine.py"
sed -n '610,615p' "$vllm_dir/entrypoints/common/offline.py"
```

The caller's `LLMEngine.step()` collects and processes outputs. EngineCore
has its own scheduling loop. The caller can wait for the completed answer
while a separate thread receives messages. The 57 completion tokens alone
cannot tell us how many messages crossed the socket.

### C. Who chooses work and who performs it?

In 4.6B the Python caller sent one `ADD` message. How could that one
message lead to a 57-token answer? EngineCore keeps the request alive
and revisits it over multiple scheduling steps.

```mermaid
flowchart TD
    A[ZeroMQ ADD] --> B[Receiver thread decodes the message]
    B --> C[EngineCore input queue]
    C --> D[Engine loop dispatches ADD]
    D --> E[Scheduler waiting queue]
    E --> F[Choose requests and token counts]
    F --> G[Reserve KV slots and form SchedulerOutput]
    G --> H[Executor and worker wrapper]
    H --> I[MetalWorker calls MetalModelRunner]
    I --> J[Forward pass and sampling]
    J --> K[Scheduler updates request state]
    K -->|Unfinished work| F
    K -->|Available results| L[Output queue to ZeroMQ client]
```

**Read the installed code in call order.** These ranges refer to the
vLLM and Metal 0.35.0 files in the Mac lab. The helper adds line numbers
and selects the requested excerpts. It reads the source with the server
stopped. The diagram describes source paths, not a recorded execution trace.

```bash
site_dir="$HOME/Projects/learning/inference-lab/engine-lab/.venv-metal313/lib/python3.13/site-packages"
v1="$site_dir/vllm/v1"
core="$v1/engine/core.py"
sched="$v1/core/sched/scheduler.py"
metal="$site_dir/vllm_metal/v1"
vllm_lines() { nl -ba "$1" | sed -n "$2"; }
```

**1. Follow the two queues.** The socket thread decodes a message and
puts it into the input queue. The loop dispatches the request to the
scheduler. The scheduler's ordinary waiting queue holds work awaiting
admission. A message can have arrived while the request is still waiting
for capacity.

```bash
vllm_lines "$core" '2310p;2316p;2320,2323p;2355,2356p'
vllm_lines "$core" '1860,1868p;1906,1907p;2042,2046p'
vllm_lines "$core" '601p'
vllm_lines "$sched" '3203p;3224,3225p'
vllm_lines "$sched" '2917p;2931,2932p'
```

#### Queue ownership and scheduling

The input queue hands work between threads. The scheduler's queues
track which requests can make progress. Each iteration, the scheduler
chooses the token positions that fit in the next batch given the available
KV space.

| Job in the offline lab | Implementation in the installed version |
| --- | --- |
| Move messages between the Python caller and EngineCore | ZeroMQ sockets |
| Hand messages between threads inside EngineCore | Python's thread-safe `queue.Queue` |
| Order ordinary waiting requests | vLLM's `FCFSRequestQueue` uses Python's `deque`. Its priority alternative uses `heapq`. |
| Track request state | vLLM maintains a dictionary keyed by request ID and a list of running requests. |
| Choose token counts, reserve KV slots and update each request | vLLM scheduler and KV cache manager |

```bash
vllm_lines "$core" '1391,1392p'
vllm_lines "$sched" '244p;247p;258p;269p'
vllm_lines "$v1/core/sched/request_queue.py" '76,85p;141,152p;258,264p'
```

The first-come, first-served queue calls `append` and `popleft`. The
order in which requests start can differ from the order in which they
finish. A request stays active as generation progresses. The caller sends
one request and the scheduler can revisit it many times.

Imagine a 37-token prompt A followed by a 12-token prompt B. With ordinary
decode, enough KV space, no prefix hits and both requests still active,
one possible schedule is 37 positions for A, then 1 for A alongside 12 for
B, then 1 each. This illustrates continuous batching. The earlier lab
had only A, so the example is a prediction for a different workload.

The internal queues live in process memory. Applications that need durable
retries can retain their jobs separately.
See [Python thread queues](https://docs.python.org/3/library/queue.html)
and [vLLM's request queues](https://docs.vllm.ai/en/latest/api/vllm/v1/core/sched/request_queue/).

**2. Find the unit of work.** Read the comment at the start of
`schedule()`. The scheduler counts positions still needing computation.
The 37 prompt tokens in our example could fit in the 512-token batch
budget. With no prefix reuse or competing work, processing the 37 prompt
positions can produce the first output token. Ordinary decode then has
one more position to process. The logged 57 completion tokens tell us
how long the answer was, not the exact number of scheduler iterations.

```bash
vllm_lines "$sched" '735,746p;759,761p'
vllm_lines "$sched" '1521,1524p;1629,1631p;1653,1656p;1795,1799p'
```

For a newly admitted request, look for `allocate_slots`, the move to
`running` and the count in `num_scheduled_tokens`. Reserving KV slots
assigns storage. The model execution fills that storage with keys and
values. The scheduler passes the work plan in `SchedulerOutput`.

**3. Cross from vLLM core into Metal.** Read the simple `step()` first.
Line 275 selects between it and the queued variant. Both contain the same
major operations. Having two definitions does not imply two forward passes.

```bash
vllm_lines "$core" '274,276p;720,728p;734,736p'
vllm_lines "$v1/executor/uniproc_executor.py" '119,127p'
grep -nF 'run_method(self.driver_worker' "$v1/executor/uniproc_executor.py"
grep -nF 'return self.worker.execute_model' "$v1/worker/worker_base.py"
vllm_lines "$metal/worker.py" '346,348p;357,363p'
```

The single-device `uni` executor uses a local method call to a worker
wrapper. The wrapper calls `MetalWorker`, which forwards the work to
`MetalModelRunner`. The name `collective_rpc` in this executor does not
imply another network connection. For the queued alternative, inspect
`core.py` lines 799 to 803, 825 to 827 and 867 to 869.

**4. Find where scores become tokens.** In the paged text-generation
path, the runner starts the forward pass. The `None` on line 3257 signals
that sampling is pending. The second call selects tokens from the same
forward pass. Some steps can defer synchronization.

```bash
vllm_lines "$metal/model_runner.py" '3244,3257p;3280,3293p'
vllm_lines "$sched" '2563,2568p'
vllm_lines "$core" '1933,1936p;2393p;2416,2419p'
```

The scheduler updates the request with the new IDs and checks stopping
conditions. EngineCore queues available outputs for the sending thread.
That completes the path back to the receiver thread we read in 4.6B.

Before moving to concurrency, predict where a second question could join
the first in a batch. The scheduler gets to make that choice each iteration.

## 4.7 Concurrency creates queues

### 4.7A Watch a request join a running batch

In 4.6 we followed one request through the engine. Now imagine a long
answer is already streaming when a second user asks a short question.
Can the engine start the second answer while the first is still growing?

**Continuous batching** lets the scheduler reconsider the batch at every
step. The default scheduler uses explicit rules. The inputs to those rules
change as requests arrive, generate tokens and finish. In this lab, vLLM
considers eligible running work first, then checks waiting requests in
ordinary arrival order. It checks remaining token budget, sequence capacity
and KV space. With chunked prefill, part of a prompt can fit in a step
alongside decoding. [Scheduling and chunked prefill](https://docs.vllm.ai/en/latest/configuration/optimization/)

For example, a step could contain one new position for A and 30 uncached
prompt positions for B. That consumes 31 of the 512 token positions and
two of the four sequence slots allowed here. The limit of four is a
ceiling. A can start immediately even if the other three slots are empty.

**Predict the shape.** This is an illustrative sequence, with repeated
steps collapsed. A is the long request and B is the short one.

```text
Time moves right       1          2          3          4          5
A                   prefill    decode     decode     decode     decode ...
B                     .          .        prefill    decode       done
Prefill requests      1          0          1          0          0
Decode requests       0          1          1          2          1
```

**Terminal 1.** Use the same local model and limits as in 4.5. Start with
port 8010 free. If your earlier server owns the port, stop it in its own
terminal with Control-C. Leave unrelated listeners alone.

```bash
export ENGINE_LAB="$HOME/Projects/learning/inference-lab/engine-lab"
lsof -nP -iTCP:8010 -sTCP:LISTEN
```

With no listener, start the instrumented server. The new
[iteration logging option](https://docs.vllm.ai/en/latest/cli/serve/#--enable-logging-iteration-details)
records the number of context (prefill) and generation (decode) requests
per step. The log is append-only for this exercise.

```bash
(
  set -o pipefail
  unset VLLM_PYTHON
  HF_HUB_OFFLINE=1 VLLM_METAL_BACKEND=mlx VLLM_MLX_DEVICE=gpu PYTHONUNBUFFERED=1 \
    "$ENGINE_LAB/.venv-metal313/bin/vllm" serve "$ENGINE_LAB/models/qwen05-mlx" \
      --host 127.0.0.1 --port 8010 --served-model-name lab-engine \
      --max-model-len 2048 --max-num-seqs 4 --max-num-batched-tokens 512 \
      --kv-cache-memory-bytes 268435456 --enable-prefix-caching \
      --enable-logging-iteration-details 2>&1 | tee -a "$ENGINE_LAB/evidence/phase47-server.log"
)
```

Wait for `Application startup complete.` and keep this terminal running.

**Terminal 2.** Keep the server free of other traffic. The
[two-request client](assets/engine-labs/continuous_batching.py) checks
health and the model alias. It starts A, then sends B on a second
connection after seeing A's first nonempty text. A role-only stream event
does not trigger B. The caps are 256 and 24 output tokens. Ignoring the
end-of-sequence token helps maintain this length difference for the demo.
Read the schedule, regardless of the quality of the generated text.

```bash
export ENGINE_LAB="$HOME/Projects/learning/inference-lab/engine-lab"
"$ENGINE_LAB/.venv-metal313/bin/python" \
  "$SR_BOOK/assets/engine-labs/continuous_batching.py" --lab "$ENGINE_LAB"
```

Read two kinds of evidence in the timestamped `evidence/phase47-batching-*.json`.

1. The client timestamps show when A first produced text and when B was
   sent. A client can receive overlapping streams even if the engine
   executes them separately.
2. The engine table groups consecutive log entries with the same counts.
   A row with one prefill and one decode shows mixed work in one step.
   A row with two decodes shows both answers advancing together. A later
   single decode is consistent with one answer finishing. The counts are
   aggregate. Use the isolated run and client completion order to infer
   which request remained.

If there is no mixed row, report only the steps captured. Two decodes
still demonstrate a shared step. If no steps appear, verify the flag and
the log path in Terminal 1. The helper reads only newly appended lines
and ignores dummy steps. The trace measures batch composition. Detailed
logging can also affect timing.

#### What the measured batch did

In the 29 December two-request run, the client received A's first text at
74.011 ms and sent B at 74.251 ms. B finished at 217.736 ms and A at
808.452 ms. These times share one client clock. The engine records work
by iteration, so a client timestamp cannot pinpoint a scheduler step.

The server logged two chat requests. All 256 consecutive iterations
matched the saved trace. Each row below groups steps with the same mix.
The engine reports counts. The A and B labels and output token numbers
are reconstructed from the arrival order, single-token decoding and
observed output lengths.

| Iterations | Request A | Request B | Prefills / decodes per step |
| --- | --- | --- | --- |
| 0 | Prefill 38 positions, predict token 1 | Not yet scheduled | 1 / 0 |
| 1 to 4 | Predict tokens 2 to 5 | Not yet scheduled | 0 / 1 |
| **5** | **Predict token 6** | **Prefill 20 positions, predict token 1** | **1 / 1** |
| 6 to 28 | Predict tokens 7 to 29 | Predict tokens 2 to 24 | 0 / 2 |
| 29 to 255 | Predict tokens 30 to 256 | Finished | 0 / 1 |

The decisive change came at step 5. The scheduler kept one decode
position for A and admitted 20 prompt positions for B in the same step.
Both requests then decoded for 23 steps together. The first output token
for each request came from the end of prefill, so B produced 24 tokens.
The two responses reached their length limits. The final 227 steps show
A alone, which explains why a log excerpt from the end misses the overlap.

Continuous batching is visible in the change from one active sequence to
two and back to one within A's lifetime. Across this run, 278 decode
positions plus two first predictions account for 280 output tokens. A
separate comparison is needed to quantify any speedup.

### 4.7B Compare client concurrency

The previous trace showed two requests advancing in one step. Now ask
how quickly one server can complete the same eight requests, and how
long each caller waits. Predict whether these measures will move together.

Keep the server's four sequence slots unchanged. Change only how many
requests the client can keep in flight. At concurrency 2, two requests
start, then the next starts whenever either finishes. Each run drains
after all eight finish. A client thread measures its own request from
dispatch. Work waiting for a free client thread contributes to total wall
time, but does not count toward that request's measured latency.

**Terminal 1.** Stop the 4.7A server with Control-C. Restart it without
the cost of printing a line for every step. Keep the server running
through all three measurements and avoid other traffic.

```bash
export ENGINE_LAB="$HOME/Projects/learning/inference-lab/engine-lab"
(
  set -o pipefail
  unset VLLM_PYTHON
  HF_HUB_OFFLINE=1 VLLM_METAL_BACKEND=mlx VLLM_MLX_DEVICE=gpu \
    "$ENGINE_LAB/.venv-metal313/bin/vllm" serve "$ENGINE_LAB/models/qwen05-mlx" \
      --host 127.0.0.1 --port 8010 --served-model-name lab-engine \
      --max-model-len 2048 --max-num-seqs 4 --max-num-batched-tokens 512 \
      --kv-cache-memory-bytes 268435456 --enable-prefix-caching \
      --disable-logging-iteration-details 2>&1 | tee -a "$ENGINE_LAB/evidence/phase47b-server.log"
)
```

**Terminal 2.** Wait for `Application startup complete.` The health
check should report HTTP 200.

```bash
export ENGINE_LAB="$HOME/Projects/learning/inference-lab/engine-lab"
curl -fsS --max-time 10 -o /dev/null -w 'Health HTTP %{http_code}\n' http://127.0.0.1:8010/health
```

Run the [comparison](assets/engine-labs/compare_concurrency.py) once.
It calls the [streaming client](assets/engine-labs/http_probe.py) with
one prompt, temperature zero and a 64-token output cap. Each level first
gets one warm-up request per client. This produces seven warm-ups and
24 measured requests in total. The repeated prompt permits prefix reuse.
This experiment represents a warm, repetitive workload.

```bash
"$ENGINE_LAB/.venv-metal313/bin/python" \
  "$WORKBOOK/assets/engine-labs/compare_concurrency.py" \
  --lab "$ENGINE_LAB" --concurrency 1 2 4 --requests 8 --max-tokens 64
```

Check for eight successes per row, then compare these measurements.

| Column | Meaning |
| --- | --- |
| Wall s | Elapsed client time for all eight requests, including client overhead |
| Req/s | Successful requests divided by wall time |
| Output tokens | Sum of actual completion lengths when all usage records exist |
| Tokens/s | Aggregate output tokens divided by wall time |
| First ms | Median wait until the first nonempty text fragment reaches the client |
| Full ms | Median wait until a response stream finishes |

The first text fragment can contain several tokens. Network and client
buffering contribute to this timing. The server's own measurements have
different boundaries. See [vLLM metrics](https://docs.vllm.ai/en/latest/design/metrics/).
This small sample illustrates a tradeoff. Its nearest-rank p95 is just
the slowest of eight. A difference in latency alone cannot identify
the cause or establish server queue time.

Each run saves a new `evidence/phase47b-*/comparison.json` with measured
summaries and separate raw response files. Compare output lengths before
interpreting requests per second. If differences are small, repeat with
`--concurrency 4 2 1` to see whether the trend survives a change of order.

#### How eight answers finished sooner while one answer took longer

The 29 December 2026 comparison used the same 42-token prompt throughout.
All 24 measured streams reached the 64-token limit. Each row therefore
represents eight successful requests and 512 output tokens. Seven warm-up
requests were excluded.

| Concurrent clients | Time for all eight | Requests/s | Output tokens/s | Median first text | Median full response |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 1.421 s | 5.63 | 360.3 | 12.4 ms | 168.0 ms |
| 2 | 0.719 s | 11.12 | 711.6 | 18.4 ms | 177.7 ms |
| 4 | 0.438 s | 18.28 | 1,169.7 | 26.6 ms | 216.7 ms |

With one client, the next request waits until the previous one finishes.
With two, one request can advance while another remains active. Throughput
rose 97.5% while the median full response grew by only 9.6 ms. Moving from
two to four lifted throughput another 64.4%, with a larger 39.1 ms
increase in median response time.

**Where did the extra time go?** Subtract time to first text from total
time for each request, then take the median of those differences. The
remaining stream took 155.5, 158.9 and 190.8 ms respectively. Two clients
added little time once streaming began. At four clients, the extra wait
continued after the first text. These are client timings, including
buffering and transport.

**Check the overlap.** At four clients, adding the eight request durations
gives 1.742 seconds of accumulated waiting. Only 0.438 seconds elapsed on
the clock. Dividing the sum by elapsed time gives 3.98 requests in flight
on average at the client. The same calculation gives 1.00 and 1.99 for
the other runs. This explains how a group can finish sooner while each
caller waits longer. The previous trace showed how vLLM can advance
multiple sequences per step. This run did not record per-step batch sizes
or GPU utilization.

The first measured single-client request took 88.0 ms to first text
and 244.0 ms overall. The other seven reached first text in 12.0 to
12.8 ms. That slow start reduced baseline throughput. Its cause is
unknown. The server reported a 73.7% prefix cache hit rate across the
workload including warm-ups. This short, repeated-prompt comparison cannot
establish a production concurrency limit or isolate the effect of caching.

## 4.8 Long prompts compete with decoding

In 4.7A the second prompt fit in a single step. In 4.7B, increasing
concurrency raised throughput and the wait for each answer. Now follow
one caller who is already reading an answer. A second caller submits a
long document. How much of that document can vLLM process before the
first caller sees another piece of text?

### What a chunk means

**Prefill** processes a prompt and builds per-layer keys and values.
The last prompt position supplies scores for the first output token.
**Decode** advances an existing sequence, ordinarily one position per step
in this lab. Both draw on the same scheduling budget. A large prefill can
make a step take longer, even when that step also advances an answer.

**Chunked prefill** lets one prompt span several scheduler steps.
The next chunk can attend to earlier chunks through the same request's
KV cache. The client submits one request. The model retains one context
and starts answering once the full prompt has been processed.
[How vLLM budgets prefill and decode](https://docs.vllm.ai/en/latest/configuration/optimization/)

Hold the context limit at 2,048 per sequence. For the next step imagine
that A needs one decode position and B still has all 1,400 prompt positions
left. Assuming no other work, no reuse of previously processed prompts
and no further scheduling limits, we can predict the split.

| Shared budget | Step | A decode | B prompt | B prompt left |
| ---: | ---: | ---: | ---: | ---: |
| 512 | 1 | 1 | 511 | 889 |
| 512 | 2 | 1 | 511 | 378 |
| 512 | 3 | 1 | 378 | 0 |
| 1,024 | 1 | 1 | 1,023 | 377 |
| 1,024 | 2 | 1 | 377 | 0 |

Step numbers here start when B joins. The actual trace uses the server's
iteration numbers. We need client timestamps to determine elapsed time.
A smaller budget may keep A's stream smoother. A larger budget may let B
start answering sooner. The client timings test both predictions.

### Terminal 1. Start the first server

Stop the earlier lab server with Control-C. Define the following function
once. Both runs enable chunked prefill and capture per-step counts.
Disabling cross-request prefix caching prevents warm-ups from skipping
B's prefill. A and B still have their own KV state during generation.
The final grep keeps the terminal quiet. The log retains every iteration.

```bash
export ENGINE_LAB="$HOME/Projects/learning/inference-lab/engine-lab"

phase48_serve() {
  env -u VLLM_PYTHON HF_HUB_OFFLINE=1 VLLM_METAL_BACKEND=mlx VLLM_MLX_DEVICE=gpu \
    PYTHONUNBUFFERED=1 "$ENGINE_LAB/.venv-metal313/bin/vllm" serve \
    "$ENGINE_LAB/models/qwen05-mlx" \
    --host 127.0.0.1 --port 8010 --served-model-name lab-engine \
    --max-model-len 2048 --max-num-seqs 4 --max-num-batched-tokens "$1" \
    --kv-cache-memory-bytes 268435456 --enable-chunked-prefill \
    --disable-prefix-caching --enable-logging-iteration-details \
    2>&1 | tee -a "$ENGINE_LAB/evidence/phase48-$1.log" | grep -vF 'Iteration('
}

phase48_serve 512
```

### Terminal 2. Measure the first budget

Wait for `Application startup complete.` and keep the server free of
other traffic. The [probe](assets/engine-labs/chunked_prefill.py)
checks the local server and sizes a synthetic prompt using `/tokenize`,
including the chat template. It warms up with one pair, then performs
three trials. Each trial measures A alone, then repeats A and sends B
after A's first nonempty text fragment. A generates 128 tokens and B
generates eight. The output caps and ignored end token keep the experiment
bounded and repeatable. The text itself is incidental.

```bash
export ENGINE_LAB="$HOME/Projects/learning/inference-lab/engine-lab"

phase48_probe() {
  "$ENGINE_LAB/.venv-metal313/bin/python" \
    "$WORKBOOK/assets/engine-labs/chunked_prefill.py" \
    --lab "$ENGINE_LAB" --budget "$1"
}

phase48_probe 512
```

### Repeat with a larger budget

Once the first summary is saved, stop the server in Terminal 1 with
Control-C. In the same Terminal 1, run the following.

```bash
phase48_serve 1024
```

After startup completes, use the same Terminal 2.

```bash
phase48_probe 1024
```

### Read the traces

1. Check that B's prompt positions sum to 1,400. Multiple prefill steps
   establish that B was chunked. A nonzero decode count alongside B's
   prefill establishes shared work in that step. The server reports
   aggregate counts, so this reconstruction requires the isolated run.
2. Compare `solo_longest_gap_ms` with `a_longest_gap_ms`. Each is the
   median of three per-stream maximum gaps between successive nonempty
   text fragments. A gap can include client buffering. Its maximum can
   occur outside B's prefill window.
3. Compare `b_first_text_ms` between budgets. This is the median time
   from B's own submission to its first text. A step count alone cannot
   tell which run was quicker.
4. Check the trial spread in `evidence/phase48-*/summary.json`. Each
   trial file preserves the individual arrivals and engine iterations.
   Logging adds overhead. Treat this as a small scheduling demonstration.

With this arrival order, A is already decoding when B arrives,
so we can directly observe the competition without timing two terminals
by hand. These measurements cannot establish priority for a new short
request waiting behind a long prompt.

### What the 512-position trace showed

The 29 December runs at 512 both produced the same split across three
measured trials each. In the first trial of the later run, A's prompt
took 38 positions at iteration 1152. A then decoded alone for four steps.
The client sent B after receiving A's first text. These are the next
steps from the engine log.

| Iteration | A | B | Prompt positions remaining for B |
| --- | --- | --- | ---: |
| 1157 | Decode one position | Prefill 511 | 889 |
| 1158 | Decode one position | Prefill 511 | 378 |
| 1159 | Decode one position | Prefill 378 and predict the first token | 0 |
| 1160 to 1166 | Decode one position per step | Decode seven more positions | 0 |
| 1167 to 1279 | Finish the 128-token response | Finished | 0 |

Each mixed step reserved one position for A, leaving up to 511 for B.
The final chunk fit with room to spare. The engine counts are aggregate.
The isolated workload and the completion lengths identify the streams.

**A's experience.** Across the later run's three trials, the median
longest gap between text fragments rose from 3.36 ms alone to 73.17 ms
with B present. Median time to finish rose from 339.73 ms to 554.62 ms.
The scheduler kept A moving, but each shared step also processed hundreds
of prompt positions for B. A position in a step guarantees no fixed
delivery interval.

**B's experience.** Median time from sending B to its first text was
217.12 ms, and median time to finish was 235.99 ms. B needed the full
prompt before the first prediction. The remaining seven decode positions
were relatively quick. These trials did not measure B alone.

In trial 1, the client sent B at 30.062 ms and saw its first text at
247.179 ms on the shared clock. A's three longest gaps in that trial
fell entirely within this window.

| A text fragments | Start (ms) | End (ms) | Gap (ms) |
| --- | ---: | ---: | ---: |
| 4 to 5 | 38.492 | 109.240 | 70.748 |
| 5 to 6 | 109.240 | 182.001 | 72.761 |
| 6 to 7 | 182.001 | 242.825 | 60.824 |

This pattern repeated across the other two trials. The timing supports
the explanation that prefill work slowed the stream. Client buffering
and the server log's one-second timestamps prevent assigning each pause
to a specific kernel or iteration.

### Replay both budgets under the same conditions

What happens if we give B larger pieces of the same textbook to read? A may wait through a longer piece before its next word arrives. B still has to read all 1,400 positions.

The previous result came from the Mac Metal engine. For the comparison below both runs used the **same Linux ARM64 CPU path** with BF16 Qwen2.5-0.5B-Instruct, vLLM 0.35.0, prefix caching off and a 256 MiB KV budget. The client triggered B after the first nonempty fragment of A. Each series excluded one warm-up pair, then paired each trial with a solo control. All three measured trials per budget showed the same chunk sizes.

| Budget | B prefill sizes | A solo longest gap | A paired longest gap | B first text |
|---|---|---:|---:|---:|
| [512](../inference-results/phase04/cpu-512.json) | 511 + 511 + 378 | 55.8 ms | 1,332.0 ms | 3,546.6 ms |
| [1,024](../inference-results/phase04/cpu-1024.json) | 1,023 + 377 | 59.7 ms | 2,389.0 ms | 3,512.6 ms |

Read the first row as three scheduling opportunities. One position per step goes to A, leaving B up to 511. The final step needs only 378 of those positions. With the larger budget, one decode position leaves 1,023 for B, followed by the remaining 377.

**Whose experience changed?** A's median longest pause grew by about 1.06 seconds. B's median first visible text moved earlier by about 34 milliseconds. The B ranges overlap. Three trials, CPU load and client buffering leave that small difference inconclusive. A long pause for an existing reader was the more visible tradeoff here. These are gaps between text fragments and client first-text measurements. They cannot identify GPU kernel duration or prove a generally optimal batch budget.

For a replay, use the model setup from [the Phase 5 CPU branch](phase-05-kv-cache.md) and two terminals. Keep both budgets on that same backend. Set the same `BUDGET`, `TOOLS` and `CHUNKS` in both terminals. Use a new empty directory for the logs. The server terminal also needs `CPU_MODEL`.

```bash
export BUDGET=512
export TOOLS="$WORKBOOK/assets/engine-labs"
export CHUNKS="$HOME/Projects/learning/inference-lab/cpu-chunks"
mkdir -p "$CHUNKS/evidence"
```

In terminal A start a fresh server. The iteration logging flag is required by the trace reader.

```bash
CPU_BATCH_BUDGET="$BUDGET" PHASE54_PORT=18010 sh "$TOOLS/cpu_engine.sh" off \
  2>&1 | tee "$CHUNKS/evidence/phase48-$BUDGET.log"
```

Once ready, run the probe from terminal B. Wait for the summary. Stop A and repeat the same setup with `BUDGET=1024` in both terminals. Keep the logs separate.

```bash
BATCH_PORT=18010 python3 "$TOOLS/chunked_prefill.py" --lab "$CHUNKS" --budget "$BUDGET"
```


## 4.9 Failure, cancellation, and recovery

In 4.8 a stream continued to use scheduler capacity while a second
prompt was processed. Now imagine the first reader closes the chat.
Does the engine keep spending those slots on an answer nobody will read?
Follow one invalid request, one early disconnect and a fresh generation
on the same server. This exercise covers request-level recovery. Leave
the server process running until the optional shutdown at the end.

```text
Unknown model   → API rejects the request before generation
Valid request   → stream starts → client closes its connection
                                  ↓
                            frontend abort
                                  ↓
                         EngineCore and scheduler
                                  ↓
                 release KV references when safe
                                  ↓
Fresh request   → completed answer on the same server
```

### 4.9A Verify the local endpoint

Leave the 512-budget server in Terminal 1 running. Use Terminal 2 for
the rest of the lab. Keep other clients off this endpoint so the engine
iteration counts can be attributed to one request at a time.

```bash
export ENGINE_LAB="$HOME/Projects/learning/inference-lab/engine-lab"
export PY49="$ENGINE_LAB/.venv-metal313/bin/python"
export BASE49="http://127.0.0.1:8010"
export RUN49="$(mktemp -d "$ENGINE_LAB/evidence/phase49-XXXXXX")"
echo "$RUN49"
curl -fsS --max-time 10 -o /dev/null -w 'Health HTTP %{http_code}\n' "$BASE49/health"
curl -fsS --max-time 10 "$BASE49/v1/models" | "$PY49" -m json.tool
```

Expect HTTP 200 and the alias `lab-engine`. If either is missing, pause
here. A missing listener can be restored with the 512 launch from 4.8.
Check the terminal that owns port 8010 before starting another process.

### 4.9B Reject an invalid model and try a valid one

Change only the model alias. Allow curl to preserve the error response.
The bad request should return a model-specific HTTP 404. A generic
route error is insufficient. The next request should return HTTP 200
with assistant text and a finish reason.

```bash
phase49_chat() {
  curl -sS --max-time 60 -H 'Content-Type: application/json' \
    -D "$RUN49/$1.headers" -o "$RUN49/$1.json" \
    -w 'HTTP %{http_code}\n' --data-binary @- \
    "$BASE49/v1/chat/completions" <<JSON
{"model":"$1","messages":[{"role":"user","content":"What is 2 + 2?"}],"temperature":0,"max_tokens":32,"stream":false}
JSON
  "$PY49" -m json.tool "$RUN49/$1.json"
}

phase49_chat does-not-exist
phase49_chat lab-engine
```

A rejected name exercises the API's validation path. A valid answer
afterward demonstrates that serving still works. An HTTP 000 means the
client received no HTTP response, so it cannot establish model rejection.

### 4.9C Close a live stream and test recovery

The [cancellation probe](assets/engine-labs/cancel_recovery.py) uses
Python's standard library and the existing stream and trace readers.
It checks the model, reads a full control response, sends the same request
again and closes only the second HTTP connection after 32 nonempty text
fragments. One fragment can contain multiple tokens. The control asks for
1,024 output tokens with `ignore_eos` enabled to avoid an early natural end.
This is an output limit per request. The step budget remains 512.
Keep Terminal 1 running. The probe handles the disconnect itself.

```bash
"$PY49" "$WORKBOOK/assets/engine-labs/cancel_recovery.py" \
  --out "$RUN49" --log "$ENGINE_LAB/evidence/phase48-512.log"
```

The probe reads only newly appended iterations. It samples the metrics
during each stream, checks for continuing work after disconnect, then
checks health and the model list and submits a fresh question. Each
run uses a new evidence directory. If repeating, create a new `RUN49`
as in 4.9A. An absent or stale log makes the iteration evidence inconclusive.

### 4.9D Interpret the evidence

```bash
cat "$RUN49/cancellation/summary.json"
cat "$RUN49/cancellation/disconnect.json"
"$PY49" -m json.tool "$RUN49/cancellation/recovery.json"
```

| Signal | Interpretation |
| --- | --- |
| Control | In this single-sequence lab, one prefill and 1,023 decode positions should yield 1,024 output tokens and a length finish. |
| Client close | The second stream should have `closed_early` true. Missing final usage or finish reason is normal for a disconnected reader. |
| Engine iterations | A stable count well below the full control supports early stopping. A few extra steps can occur while a disconnect travels through the frontend or device work completes. |
| Scheduler | Compare running and waiting counts before, during, after and after recovery. Look for an idle return. A snapshot may lag or miss a short transition. |
| KV pool | Compare the active block fraction with baseline. Returning to baseline is consistent with reusable capacity. It does not measure physical memory returned to the OS. |
| Recovery | A new HTTP 200 with nonempty assistant text and a finish reason demonstrates that the engine can serve again. It does not alone prove cancellation. |

The [vLLM metrics guide](https://docs.vllm.ai/en/latest/design/metrics/)
describes the gauges. In this installed version the frontend can remove
request state before a final engine output reaches normal statistics
processing. Consequently the abort counter may stay flat. A client
disconnect alone is also insufficient. Use the trace together with
the metrics, control and fresh generation. Missing samples remain unknown.

### 4.9E Follow the abort in the installed source

These optional read-only excerpts match the 0.35.0 installation.

```bash
v49="$ENGINE_LAB/.venv-metal313/lib/python3.13/site-packages/vllm"
sed -n '51,63p' "$v49/entrypoints/openai/models/serving.py"
sed -n '831,839p;980,991p' "$v49/v1/engine/async_llm.py"
sed -n '1386,1389p' "$v49/v1/engine/core_client.py"
sed -n '607,612p;731,737p' "$v49/v1/engine/core.py"
sed -n '3284,3306p;3369,3379p;3391,3404p' "$v49/v1/core/sched/scheduler.py"
```

Trace the disconnect from the HTTP stream to the asynchronous frontend.
It cancels the request through the engine client. EngineCore marks the
request aborted. The scheduler removes the request and releases KV block
references, deferring reuse when an in-flight step could still write to
those blocks. A disconnected client may never see a final event.

### 4.9F Optional shutdown

Once evidence has been saved, leave the server running for further checks
or stop only your lab server with Control-C in Terminal 1. After shutdown,
check from Terminal 2.

```bash
lsof -nP -iTCP:8010 -sTCP:LISTEN
```

No listener output is expected after shutdown. Keep model files, the
environment and all run evidence for Phase 5.

### What the cancellation trace showed

Closing a stream makes text disappear from the screen. To see whether
the engine also stopped working, compare two runs of the same prompt.
In this single-client vLLM 0.35.0 run, both used a 1,024-token output
limit and ignored EOS. The scheduler budget stayed at 512 positions.

| Request | Engine iterations | What the trace shows |
|---|---|---|
| Unknown model | None observed | The API returned a model-specific 404. |
| Valid model | 1792 to 1823 | The same server generated 32 tokens. |
| Full stream | 1824 to 2847 | One 38-token prefill and 1,023 decode steps reached the output limit. |
| Interrupted stream | 2848 to 2883 | One 38-token prefill and 35 decode steps. The count stayed at 36 through all three checks. |
| Recovery | 2884 to 2915 | A new 37-token prefill started a fresh response. It produced 32 tokens and ended at its length limit. |

Three counts describe the interrupted request. The client read 32 text
fragments. The frontend counted 33 generated tokens. The engine logged
36 iterations. These sample different stages. The client also took a
metrics snapshot before closing, and some scheduled work can still be
in flight. Subtracting 32 from 36 cannot tell us how many tokens were
generated after the connection closed. The abort counter stayed at zero.
The frontend can remove a request before normal finish accounting.

The KV gauge gives an independent check. The pool had 1,365 blocks,
including one reserved null block. The installed `BlockPool.get_usage()`
uses 1,364 usable blocks as its denominator. Just before the close, the
fraction 0.00366569 implies five active blocks. At 0.265, 1.265 and
4.015 seconds after the close, usage was zero, both queues were empty
and the generation counter stayed at 2,945. Capacity was available for
reuse by the first sample. The samples cannot identify the exact instant
of release or tell us whether the OS reclaimed memory.

The recovery response returned HTTP 200 and took the counter to 2,977.
It ran out of output tokens before giving the arithmetic result. This
check measures serving availability. Answer quality needs its own test.
[Phase 5](phase-05-kv-cache.md) examines what a KV block holds and when
another request can use the work inside it.

## Optional Linux CUDA lane

Run this branch only on a Linux NVIDIA GPU machine you are authorized to use, with an appropriate driver and no competing GPU workloads. Check actual hardware and current [GPU requirements](https://docs.vllm.ai/en/latest/getting_started/installation/gpu/). A Mac Docker VM does not turn an Apple GPU into CUDA. Copy this workbook bundle onto that host first, set `WORKBOOK` to its actual absolute directory there, and repeat the `LEARN_ROOT`/`ENGINE_LAB` directory setup using that host's home. The Mac's `home-directory` workbook path will not exist on Linux automatically.

```bash
nvidia-smi
uv venv --python 3.12 "$ENGINE_LAB/.venv-cuda"
uv pip install --python "$ENGINE_LAB/.venv-cuda/bin/python" vllm
export VLLM_PYTHON="$ENGINE_LAB/.venv-cuda/bin/python"
uv pip freeze --python "$VLLM_PYTHON" > "$ENGINE_LAB/evidence/cuda-environment.txt"
"$VLLM_PYTHON" "$WORKBOOK/assets/engine-labs/model_snapshot.py" --repo Qwen/Qwen2.5-0.5B-Instruct --output "$ENGINE_LAB/models/qwen05-hf" --manifest "$ENGINE_LAB/evidence/qwen05-hf-model.json"
export MODEL_DIR="$ENGINE_LAB/models/qwen05-hf"
"$ENGINE_LAB/.venv-cuda/bin/vllm" serve "$MODEL_DIR" --host 127.0.0.1 --port 8010 --served-model-name lab-engine --max-model-len 2048 --max-num-seqs 4 --max-num-batched-tokens 512 --kv-cache-memory-bytes 268435456 --enable-prefix-caching
```

The model's FP16 weights are approximately 1 GiB by parameter-count arithmetic; the helper checks the actual complete repository download. Runtime overhead is additional. Confirm supported dtype and GPU capability at your installed version; do not increase memory limits simply to hide an incompatibility. Follow the same probes and evidence checks as the Mac lane. A CUDA result and an MLX quantized result are separate environments, not an engine-only performance comparison.

## If something fails

- **Unknown flag:** save installed `serve --help` and package versions. Stop that variant and report the exact flag; do not substitute an unrelated blog's flag.
- **Metal unavailable:** confirm actual macOS/architecture and the native environment. Docker is not the Metal installation lane.
- **Model load fails:** check the recorded revision, configuration format, and model-family support. A successful download is not load success.
- **Memory pressure or swap:** stop Terminal A. Close only your own unnecessary lab processes. Keep the small context and KV budget; do not run two engines simultaneously.
- **No first text chunk:** inspect the row's HTTP status/error/finish reason. A reasoning-only or empty response is not a measured visible-text TTFC.
- **Client times out:** the helper records failure and does not retry. Verify cancellation and server recovery before the next request.

## Completion checkpoint

- [ ] I can distinguish API, tokenizer, scheduler, worker, model runner, and kernel work.
- [ ] I recorded model revision, installed runtime tuple, source-study SHA, and launch command.
- [ ] I generated real text and inspected its saved response, not just `/health`.
- [ ] I ran bounded concurrency and explained TTFC versus server TTFT and token latency.
- [ ] I compared long-input competition with controlled limits, or clearly marked that runtime variant deferred.
- [ ] I recovered an API error and stopped only my own server.

Article notes: draw a request that waits before it generates, explain what changed when concurrency rose, and include the evidence that limits your conclusion. Proceed to [Phase 5](phase-05-kv-cache.md) with the same model and runtime manifest.
