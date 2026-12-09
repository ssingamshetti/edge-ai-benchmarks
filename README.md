# Edge AI Benchmarks

A small, reproducible benchmark suite for exploring ResNet-18 inference across CPU, CUDA, ONNX Runtime, TensorRT, and reduced-precision formats. The scripts compare latency and, where supported, model accuracy and artifact size.

## What’s included

- PyTorch CPU and CUDA latency benchmarks at batch sizes 1, 8, and 32.
- ONNX export with a numerical comparison against PyTorch.
- FP32 and FP16 GPU accuracy and latency evaluation.
- Static INT8 ONNX quantization and CPU evaluation using Imagenette calibration and validation data.
- TensorRT engine build and latency comparison.
- A Docker image for CPU-based INT8 ONNX Runtime inference.

## Requirements

- Python 3 and PyTorch/torchvision.
- ONNX, ONNX Runtime, and NumPy for ONNX workflows.
- An NVIDIA GPU, CUDA-enabled PyTorch, and a compatible TensorRT installation for CUDA/TensorRT scripts.
- Imagenette 160 data for accuracy evaluation and INT8 calibration.
- Docker for the containerized inference example.

Install the general Python dependencies in an environment compatible with your platform and CUDA setup:

```bash
python -m venv .venv
source .venv/bin/activate
pip install torch torchvision onnx onnxruntime numpy
```

Install a CUDA-enabled PyTorch build and TensorRT separately according to the versions supported by your system; requirements differ by GPU, driver, CUDA, and Python version.

### Dataset

Download and extract Imagenette 160 so the repository contains these directories:

```text
imagenette2-160/
├── train/
└── val/
```

The scripts expect the directory to be named `imagenette2-160` in the repository root. The validation and calibration code maps Imagenette's ten classes to their corresponding ImageNet-1k class indices.

## Run the benchmarks

Run commands from the repository root.

### 1. PyTorch CPU versus CUDA

```bash
python bench.py
```

Compares CPU and CUDA latency for ResNet-18 at batch sizes 1, 8, and 32. A CUDA-capable GPU is required because the script always runs the CUDA benchmark.

### 2. Export and validate ONNX

```bash
python export_onnx.py
```

Exports `resnet18.onnx`, checks the model, compares PyTorch and ONNX Runtime outputs, and reports CPU latency. The script also requires the `onnx` and `onnxruntime` Python packages.

### 3. Evaluate FP32 and FP16 on CUDA

```bash
python eval_fp.py
```

Evaluates ResNet-18 accuracy on Imagenette's validation set and reports CUDA latency and approximate parameter size for FP32 and FP16. Requires Imagenette data and a CUDA-enabled PyTorch installation.

### 4. Quantize ONNX to INT8

First run `export_onnx.py` to create `resnet18.onnx`. Then run:

```bash
python quant_int8.py
```

Uses a seeded sample of the Imagenette training set for calibration, writes `resnet18_fp32.onnx` and `resnet18_int8.onnx`, and compares their validation accuracy, CPU latency, and file size. This step requires both `train/` and `val/` data.

### 5. Build and benchmark TensorRT engines

With a compatible TensorRT and CUDA setup, first run `export_onnx.py`, then:

```bash
python build_trt.py
python bench_trt.py
```

The build script writes an FP16 ONNX export and TensorRT engine files. The benchmark compares PyTorch and TensorRT execution and checks output differences/top-1 agreement. TensorRT engines are hardware- and software-version dependent; build and run them in a compatible environment.

### 6. Run INT8 inference in Docker

Run `quant_int8.py` first to generate `resnet18_int8.onnx`. The Dockerfile copies that model and `infer_int8.py` into the image, so both files must be in the Docker build context.

```bash
docker build -t edge-ai-int8 .
docker run --rm edge-ai-int8
```

Limit container resources or set the ONNX Runtime intra-op thread count with:

```bash
docker run --rm --cpus=2 --memory=512m -e THREADS=2 edge-ai-int8
```

`THREADS` defaults to `0`, which leaves the ONNX Runtime thread count at its default. The script reports median and p95 latency plus peak process RSS.

## Scripts

| File | Description |
| --- | --- |
| `bench.py` | PyTorch CPU/CUDA latency at multiple batch sizes |
| `export_onnx.py` | ONNX export, correctness check, and CPU timing |
| `eval_fp.py` | Imagenette accuracy and CUDA latency for FP32/FP16 |
| `quant_int8.py` | Static INT8 quantization and FP32/INT8 evaluation |
| `build_trt.py` | FP16 ONNX export and TensorRT engine building |
| `bench_trt.py` | PyTorch/TensorRT latency and output comparison |
| `infer_int8.py` | CPU INT8 inference latency and memory measurement |
| `Dockerfile` | Container image for `infer_int8.py` |

## Generated files

Running the scripts may create model artifacts and TensorRT engines in the repository root, including:

```text
resnet18.onnx
resnet18_fp32.onnx
resnet18_fp16.onnx
resnet18_int8.onnx
resnet18_fp32.engine
resnet18_fp16.engine
```

These are generated outputs and are not needed until the corresponding workflow is run. TensorRT engine files should be treated as specific to the environment where they were built.

## Interpreting results

Measurements depend on the CPU/GPU, driver and runtime versions, power and thermal state, and—in Docker—resource limits and thread configuration. Compare results on the same machine and report the environment alongside measurements. The scripts use different warm-up and timing procedures, so compare results within each script's intended workflow.

## License

No license is currently specified. Add a license file before redistributing or reusing this project.
