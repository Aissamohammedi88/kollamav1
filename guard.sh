python3 - << 'EOF'
import pathlib

p = pathlib.Path("/home/nexus/Téléchargements/kollama.py")
code = p.read_text(encoding="utf-8")

guard_silicium_v2 = """if path.is_dir():
            # [INVARIANT SILICIUM O(1) - KERNEL GETDENTS + 9-BYTE HEADER]
            import os, struct
            try:
                with os.scandir(path) as entries:
                    for entry in entries:
                        if entry.is_file(follow_symlinks=False) and entry.name.endswith('.safetensors'):
                            with open(entry.path, 'rb') as f:
                                hdr = f.read(9)
                            if len(hdr) == 9 and struct.unpack('<Q', hdr[:8])[0] > 0 and hdr[8] == 0x7B:
                                return 'safetensors', 1.0
            except Exception:
                pass"""

if "[INVARIANT SILICIUM O(1)" not in code:
    if "[INVARIANT SILICIUM]" in code:
        # Remplacer la v1
        idx = code.find("if path.is_dir():")
        end_idx = code.find("return 'safetensors', 1.0", idx) + len("return 'safetensors', 1.0")
        code = code[:idx] + guard_silicium_v2 + code[end_idx:]
    else:
        code = code.replace("if path.is_dir():", guard_silicium_v2, 1)
        
    p.write_text(code, encoding="utf-8")
    print("\033[1;32m[✓] Garde-fou O(1) (os.scandir + 9 octets 0x7B) greffé dans le noyau de Kollama !\033[0m")
else:
    print("[i] Garde-fou déjà actif.")
EOF
