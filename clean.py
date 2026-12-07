from pathlib import Path
import io
import tokenize
import sys
import re


def remove_comments_from_python(source: str) -> str:
    out = []
    tokgen = tokenize.generate_tokens(io.StringIO(source).readline)

    for tok in tokgen:
        tok_type, tok_string, start, end, line = tok
        if tok_type == tokenize.COMMENT:
            continue
        out.append(tok)

    text = tokenize.untokenize(out)

    # 删掉纯空白行里的尾随空格
    text = "\n".join(line.rstrip() for line in text.splitlines())

    # 连续 3 个及以上空行压成 1 个空行
    text = re.sub(r"\n{3,}", "\n\n", text)

    if not text.endswith("\n"):
        text += "\n"

    return text


def main():
    if len(sys.argv) < 2:
        print("Usage: python remove_comments.py file1.py [file2.py ...]")
        sys.exit(1)

    for file_path in sys.argv[1:]:
        path = Path(file_path)
        original = path.read_text(encoding="utf-8")
        cleaned = remove_comments_from_python(original)

        backup_path = path.with_suffix(path.suffix + ".bak")
        backup_path.write_text(original, encoding="utf-8")
        path.write_text(cleaned, encoding="utf-8")

        print(f"Processed: {path}")
        print(f"Backup saved: {backup_path}")


if __name__ == "__main__":
    main()