#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Setup pour installer kollama en tant que commande systeme.
Apres installation : `kollama plan`, `kollama run <model>`, etc.

Usage :
    pip install -e .          # mode developpement
    pip install .             # mode production
"""

from setuptools import setup

setup(
    name="kollama",
    version="2.0.0",
    description="Lanceur universel de modeles IA - inspire d'Ollama, 150+ services",
    long_description=(
        "KOLLAMA - Lanceur universel de modeles IA.\n\n"
        "Support : HuggingFace, PyTorch, TensorFlow, ONNX, TensorRT, JAX, GGUF,\n"
        "TFLite, CoreML, OpenVINO, Safetensors, Bark, MLC.\n\n"
        "GPU : CUDA, ROCm, Metal, OneAPI, CPU.\n\n"
        "150+ services en 10 categories - voir `kollama plan`."
    ),
    author="Aissa Mohammedi",
    license="MIT",
    python_requires=">=3.8",
    py_modules=["kollama"],
    entry_points={
        "console_scripts": [
            "kollama=kollama:cli_entry",
        ],
    },
    classifiers=[
        "Programming Language :: Python :: 3",
        "Operating System :: OS Independent",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
        "License :: OSI Approved :: MIT License",
    ],
)
