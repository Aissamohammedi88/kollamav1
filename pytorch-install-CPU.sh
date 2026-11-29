# 1. Installation de PyTorch version CPU (rapide et légère)
pip3 install --user --break-system-packages torch --index-url https://download.pytorch.org/whl/cpu

# 2. Installation de Transformers, HuggingFace Hub, Accelerate et ONNX Runtime
pip3 install --user --break-system-packages transformers huggingface_hub accelerate onnxruntime

# 3. Vérification immédiate que tout est bien chargé
python3 -c "import torch, transformers, onnxruntime; print('✓ Torch:', torch.__version__, '| Transformers:', transformers.__version__, '| ONNX:', onnxruntime.__version__)"
