"""Снимает проверку версии Python в PyCaret 3.3.2.

PyCaret 3.3.2 отказывается работать на Python 3.12: в pycaret/__init__.py стоит
явная проверка sys.version_info >= (3, 12) с требованием понизить версию.
Код библиотеки на 3.12 работает (проверено установкой зависимостей и запуском
setup), поэтому проверка отключается патчем.

Запускать после установки зависимостей:
    python tools/patch_pycaret.py [путь к .pylibs]
"""
from __future__ import annotations

import sys
from pathlib import Path

MARKER = "elif sys.version_info >= (3, 12):"
PATCHED = "elif False:  # патч проекта: Python 3.12 разрешен"


def main() -> int:
    libs = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent.parent / ".pylibs"
    init = libs / "pycaret" / "__init__.py"
    if not init.exists():
        print(f"не найден {init}. Сначала установите зависимости: pip install --target .pylibs -r requirements.txt")
        return 1

    text = init.read_text(encoding="utf-8")
    if MARKER not in text:
        if PATCHED in text:
            print("патч уже применен")
            return 0
        print("проверка версии не найдена, версия PyCaret отличается. Патч не нужен или требуется доработка")
        return 2

    init.write_text(text.replace(MARKER, PATCHED), encoding="utf-8", newline="\n")
    print(f"патч применен: {init}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
