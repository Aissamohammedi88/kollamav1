python3 - << 'EOF'
import pathlib

p = pathlib.Path("/home/nexus/Téléchargements/kollama.py")
code = p.read_text(encoding="utf-8")

# Invariant absolu : détection immédiate de safetensors avant la boucle récursive
old_target = "if path.is_dir():"
new_code = """if path.is_dir():
            # [INVARIANT SILICIUM] Priorité absolue si Safetensors présent à la racine
            if any(f.suffix == '.safetensors' for f in path.glob('*.safetensors')):
                return 'safetensors', 1.0"""

if "[INVARIANT SILICIUM]" not in code:
    code = code.replace(old_target, new_code, 1)
    p.write_text(code, encoding="utf-8")
    print("\033[1;32m[✓] Patch appliqué avec succès au silicium dans kollama.py !\033[0m")
else:
    print("[i] Patch déjà présent.")
EOF
