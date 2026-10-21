"""Удаляет комментарии и docstring'и из Python-файла, не меняя поведение кода.

Используется build_zip.py: в архив уходит «чистый» код, в репозитории комментарии остаются.
Запуск вручную: python scripts/strip_comments.py in.py out.py
"""
import ast
import sys


def strip_docstrings(source: str) -> str:
    tree = ast.parse(source)
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            body = node.body
            if body and isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant) \
                    and isinstance(body[0].value.value, str):
                body.pop(0)
                if not body:
                    body.append(ast.Pass())
    return ast.unparse(tree)


def clean(source: str) -> str:
    # ast.unparse сам не печатает комментарии; docstring'и убираем явно
    code = strip_docstrings(source)
    # ast.unparse может оставить пустые строки; нормализуем и проверяем компилируемость
    compile(code, "<clean>", "exec")
    return code + "\n"


def main() -> int:
    src, dst = sys.argv[1], sys.argv[2]
    with open(src, encoding="utf-8") as f:
        code = clean(f.read())
    with open(dst, "w", encoding="utf-8") as f:
        f.write(code)
    return 0


if __name__ == "__main__":
    sys.exit(main())
