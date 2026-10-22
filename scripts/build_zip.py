"""Собирает dist/solution.zip из solution/*.py + solution/requirements.txt (плоско, без папок).

Запуск: python scripts/build_zip.py
"""
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
# необязательные аргументы: каталог с исходниками и путь к выходному ZIP (для диагностических сборок)
SRC = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else ROOT / "solution"
DIST = ROOT / "dist"
OUT = Path(sys.argv[2]).resolve() if len(sys.argv) > 2 else DIST / "solution.zip"

FORBIDDEN_SUBSTRINGS = ("sk-", "OPENAI_API_KEY=", "api_key=", "Bearer ")


def main() -> int:
    DIST.mkdir(exist_ok=True)
    files = sorted(p for p in SRC.glob("*.py")) + [SRC / "requirements.txt" if (SRC / "requirements.txt").exists() else ROOT / "solution" / "requirements.txt"]
    missing = [p for p in files if not p.exists()]
    if missing:
        print("Нет файлов:", missing)
        return 1
    if not (SRC / "solution.py").exists():
        print("Нет solution/solution.py")
        return 1
    # проверка на секреты
    for p in files:
        text = p.read_text(encoding="utf-8", errors="ignore")
        for bad in FORBIDDEN_SUBSTRINGS:
            if bad in text and p.suffix == ".py":
                # допускаем упоминание имени переменной окружения, но не значения
                for line in text.splitlines():
                    if bad in line and "os.getenv" not in line and "os.environ" not in line and not line.strip().startswith("#"):
                        print(f"ПОДОЗРЕНИЕ НА СЕКРЕТ в {p.name}: {line.strip()[:80]}")
                        return 1
    if OUT.exists():
        OUT.unlink()
    # в архив кладём код без комментариев и docstring'ов (в репозитории они остаются)
    sys.path.insert(0, str(ROOT / "scripts"))
    from strip_comments import clean

    clean_dir = DIST / "clean"
    clean_dir.mkdir(exist_ok=True)
    with zipfile.ZipFile(OUT, "w", zipfile.ZIP_DEFLATED) as zf:
        for p in files:
            if p.suffix == ".py":
                code = clean(p.read_text(encoding="utf-8"))
                (clean_dir / p.name).write_text(code, encoding="utf-8")
                zf.writestr(p.name, code)  # плоско, только имя файла
            else:
                zf.write(p, arcname=p.name)
    size = OUT.stat().st_size
    print(f"OK: {OUT} ({size/1024:.1f} KB)")
    with zipfile.ZipFile(OUT) as zf:
        for info in zf.infolist():
            assert "/" not in info.filename, info.filename
            print("  ", info.filename, info.file_size)
    return 0


if __name__ == "__main__":
    sys.exit(main())
