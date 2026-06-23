# LumiMatte

Real-time portrait matting IPC worker based on
[RobustVideoMatting (RVM)](https://github.com/PeterL1n/RobustVideoMatting).

LumiMatte runs RVM inference in a **separate process** and exchanges frames and
alpha mattes with a host application through **shared-memory IPC**. It is split
out as a standalone worker so the host application communicates with the
GPL-licensed RVM engine only at arm's length (shared memory + events), never by
linking RVM code directly.

[한국어 README](README.ko.md)

## Overview

- **Input:** a BGRA video frame (written by the host into shared memory)
- **Output:** a per-frame alpha matte (float, written back into shared memory)
- **Inference:** RVM MobileNetV3 ONNX via ONNX Runtime + DirectML (GPU)
- **IPC:** named shared memory + named events. The host creates the channel and
  spawns this worker; the worker attaches, processes each frame on request, and
  signals completion. On `shutdown` it exits.

## Usage

The host launches the worker with the IPC base name and model path as
command-line arguments:

```
LumiMatte.exe <shm_base> <model_path> <use_dml:0|1> <infer_long> <downsample>
```

- `shm_base` — base name of the shared-memory/event objects (e.g. `Local\lumi_matte_1234`)
- `model_path` — path to `rvm_mobilenetv3_fp16.onnx`
- `use_dml` — `1` for DirectML (GPU), `0` for CPU
- `infer_long` — inference input long side in pixels (e.g. `512`)
- `downsample` — RVM downsample ratio (e.g. `0.5`)

It is normally launched automatically by the host application, not run directly.

## Build

Requires onnxruntime-directml (1.24.4) headers and libs.

```
cmake -S . -B build -DONNXRUNTIME_DIR=<path-to-onnxruntime-directml>
cmake --build build --config Release
```

`ONNXRUNTIME_DIR` must contain `include/` and `lib/` (onnxruntime.lib,
onnxruntime.dll). DirectML.dll is provided by the system (Windows 11).

## License

**GPL-3.0.** This worker links RVM, which is licensed under GPL-3.0, so the
entire program is GPL-3.0. See [LICENSE](LICENSE).

The pretrained model `rvm_mobilenetv3_fp16.onnx` (provided in Releases) is from
the RVM project and is also GPL-3.0.
