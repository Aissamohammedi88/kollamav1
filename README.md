<div align="center">

# ⚡ KOLLAMA (v2.0)
### The Universal, High-Performance Local AI Engine & Model Orchestrator

[![License: Apache 2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Python Version](https://img.shields.io/badge/python-3.10%2B-blue)](https://www.python.org/)
[![Status](https://img.shields.io/badge/status-production_ready-brightgreen.svg)]()
[![Backends](https://img.shields.io/badge/backends-12%2B_engines-orange.svg)]()
[![Commands](https://img.shields.io/badge/CLI-149_Services-purple.svg)]()

**Kollama is the next-generation unified runtime for Large Language Models and Generative AI.**  
Built for extreme speed, cross-architecture compatibility, and full lifecycle orchestration — from parallel multi-stream downloads to on-the-fly quantization and enterprise production serving.

[Quick Start](#-quick-start) • [Features](#-key-features) • [149 Services](#-service-matrix-149-commands) • [Architecture](#-architecture--comparison) • [Contributing](#-contributing)

</div>

---

## 🚀 Why Kollama?

Traditional local model runners lock you into a single format and a constrained CLI. **Kollama breaks every wall**:

- **8x Faster Ingestion**: Native HTTP/2 parallel chunked downloads with automatic resume.
- **12+ Native Backends**: Automatic model detection (safetensors, GGUF, ONNX, TensorRT, PyTorch, JAX, HuggingFace).
- **149 Deep Services**: Complete coverage across 10 specialized domains (Serving, Quantization, Monitoring, Training, RAG).
- **Zero-Friction Ingestion**: Magic-byte inspection guarantees zero-config execution on CPU, CUDA, ROCm, Metal, and OneAPI.

---

## ⚡ Comparison: Kollama vs Standard Ollama

| Feature | Standard Ollama | ⚡ **Kollama** |
| :--- | :--- | :--- |
| **Available CLI Services** | ~10 commands | **149 Full Services** |
| **Model Registry Support** | Ollama Library | **HuggingFace + Ollama Hub + Direct URLs** |
| **Download Pipeline** | Single stream | **HTTP/2 Parallel (8 Workers + Auto-Resume)** |
| **Execution Engines** | llama.cpp only | **12+ Engines (vLLM, ONNX, TensorRT, HF, etc.)** |
| **On-the-Fly Quantization** | Manual / CLI tools | **Native INT4, INT8, FP8, AWQ, GPTQ, BnB** |
| **KV Cache & Memory** | Standard cache | **Paged Attention + Persistent KV Cache + mmap** |
| **Fine-Tuning / LoRA** | ❌ Not supported | **✅ Native LoRA, QLoRA, DPO, PPO, SFT** |
| **Production Server** | Basic HTTP API | **REST + gRPC + WebSockets + Docker/K8s** |

---

## 📦 149 Services Breakdown

Kollama provides 10 dedicated domains directly from the terminal (`kollama plan`):

```
┌─────────────────────────────────────────────────────────────┐
│                 KOLLAMA SERVICE SUITE (v2.0)                │
├────────────────────┬──────────┬─────────────────────────────┤
│ Domain             │ Services │ Highlights                  │
├────────────────────┼──────────┼─────────────────────────────┤
│ 1. Models          │ 19       │ pull, run, inspect, trending│
│ 2. Inference       │ 19       │ stream, batch, parallel, rag│
│ 3. Quantization    │ 15       │ awq, gptq, bnb, fp8, int4   │
│ 4. Conversion      │ 15       │ to-gguf, to-onnx, to-trt    │
│ 5. Server          │ 15       │ serve, grpc, ws, k8s, docker│
│ 6. Training        │ 15       │ lora, qlora, dpo, rlhf, sft │
│ 7. Monitoring      │ 15       │ benchmark, gpu-stats, logs  │
│ 8. System          │ 16       │ doctor, init, env, shell    │
│ 9. Workflows       │ 10       │ dag, chain, agent, vision   │
│ 10. Plugins        │ 10       │ adapter, registry, hooks    │
└────────────────────┴──────────┴─────────────────────────────┘
```

---

## 💻 Installation

### Quick Install (Automated)

```bash
git clone https://github.com/Aissamohammedi88/kollamav1.git
cd kollama
chmod +x install.sh
./install.sh
```

### Manual Install via Pip

```bash
cd kollama
pip install -e .
```

---

## ⚡ Quick Start

### 1. System Self-Check
```bash
kollama doctor
```
Diagnoses hardware acceleration (CUDA/ROCm/Metal), memory availability, and backend dependencies.

### 2. High-Speed Download (8 Parallel Workers)
```bash
kollama pull mistralai/Mistral-7B-Instruct-v0.3
```

### 3. Interactive Run & Chat
```bash
kollama run mistralai/Mistral-7B-Instruct-v0.3
```

### 4. Dynamic INT4 Quantization
```bash
kollama quantize --format int4 --model mistralai/Mistral-7B-Instruct-v0.3
```

### 5. Production API Server
```bash
kollama serve --port 11434 --host 0.0.0.0 --workers 4
```

---

## 🛠️ Supported Backends & Engines

Kollama dynamically routes inference to the optimal local engine:
- **HuggingFace Transformers / Accelerate**
- **llama.cpp / GGUF**
- **ONNX Runtime (Graph-optimized)**
- **NVIDIA TensorRT-LLM**
- **PyTorch Native (Flash Attention 2)**
- **JAX / Flax**
- **Safetensors Native Loader**

---

## 📜 License

Licensed under the **Apache License 2.0**. See [LICENSE](LICENSE) for details.
