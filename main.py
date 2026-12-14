"""Model egitimini tek komutla baslatan proje giris noktasi."""
from pathlib import Path
import runpy

if __name__ == "__main__":
    script = Path(__file__).resolve().parent / "python" / "model_egitimi_v2.py"
    runpy.run_path(str(script), run_name="__main__")
