#!/usr/bin/env python3
"""把单行 $$...$$ 公式块改写为围栏式（$$ 独占行），使其成为 display math。
remark-math v6 要求 display 公式的定界符独占一行（同代码块语义），
写成 $$formula$$ 单行会被解析为行内公式，\\tag 等 display 专属命令即报错。
用法：python3 scripts/fix-display-math.py
"""
import re, glob, os

ROOT = os.path.join(os.path.dirname(__file__), "..", "src", "content", "docs")
# 普通段落里的单行 $$...$$（允许前后空白）；不匹配已独占行的 $$
INLINE_BLOCK = re.compile(r'^(\s*)\$\$(.+?)\$\$\s*$')
# 引用块内的单行公式（定义/命题环境）
QUOTE_BLOCK = re.compile(r'^(>\s?)\$\$(.+?)\$\$\s*$')

changed_files = 0
changed_lines = 0
for path in glob.glob(f"{ROOT}/**/*.md", recursive=True):
    with open(path) as f:
        lines = f.read().split("\n")
    out = []
    touched = False
    for line in lines:
        m = QUOTE_BLOCK.match(line)
        if m:
            prefix, formula = m.group(1), m.group(2).strip()
            out += [f"{prefix}$$", f"{prefix}{formula}", f"{prefix}$$"]
            touched = True
            changed_lines += 1
            continue
        m = INLINE_BLOCK.match(line)
        if m:
            indent, formula = m.group(1), m.group(2).strip()
            out += [f"{indent}$$", f"{indent}{formula}", f"{indent}$$"]
            touched = True
            changed_lines += 1
            continue
        out.append(line)
    if touched:
        with open(path, "w") as f:
            f.write("\n".join(out))
        changed_files += 1

print(f"修正 {changed_files} 个文件 / {changed_lines} 处 display 公式")
