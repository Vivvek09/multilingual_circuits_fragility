"""Builds kaggle/kaggle_cell.py: ONE self-contained notebook cell that embeds every source file verbatim.

    python build_kaggle_cell.py
"""
import ast
import os

ROOT = os.path.dirname(os.path.abspath(__file__))
SOURCES = sorted(os.path.join("mlfrag", f) for f in os.listdir(os.path.join(ROOT, "mlfrag")) if f.endswith(".py"))
SOURCES += [os.path.join("tests", "test_units.py")]


def literal(text: str) -> str:
    if "'''" not in text and not text.endswith("\\"):
        lit = "r'''" + text + "'''"
        try:
            if ast.literal_eval(lit) == text:
                return lit
        except Exception:
            pass
    return repr(text)


def main():
    parts = ["{"]
    for rel in SOURCES:
        with open(os.path.join(ROOT, rel), encoding="utf-8") as f:
            text = f.read()
        key = rel.replace(os.sep, "/")
        parts.append(f"\n# {'=' * 30} {key} {'=' * 30}\n{key!r}: {literal(text)},")
    parts.append("\n}")
    with open(os.path.join(ROOT, "kaggle", "cell_template.py"), encoding="utf-8") as f:
        tpl = f.read()
    cell = tpl.replace("FILES = __FILES__", "FILES = " + "".join(parts))
    compile(cell, "kaggle_cell.py", "exec")
    out = os.path.join(ROOT, "kaggle", "kaggle_cell.py")
    with open(out, "w", encoding="utf-8") as f:
        f.write(cell)
    print(f"wrote {out}: {len(cell.splitlines())} lines, {len(SOURCES)} embedded files")


if __name__ == "__main__":
    main()
