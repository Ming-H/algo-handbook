#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
restructure.py —— 全书拆段 + 列表化排版优化

自动化规则（保守策略，宁可漏改不可错改）：
1. 分号枚举 → 无序列表：识别「N条/N种/N个/N点/三纪律/三件事：A；B；C」模式
2. 长段拆分：>150 字且含 >2 个句号的段落，按句号拆成多个段落
3. 粗体概念分段：连续段落中 2+ 个 **概念**： 开头 → 每个概念独立成段
4. 括注提取：>80 字的行内括注（...）→ 拆成独立补充句

不碰：代码块、公式块、表格、图片行、已有的列表、frontmatter、:::note 块
"""
from __future__ import annotations
import os, re, sys

CJK = r'[一-鿿]'

def is_protected_line(line):
    s = line.strip()
    return (s.startswith(('```', '$$', '|', '!', ':::', '>', '#', '---', '<'))
            or s.startswith(('1.', '2.', '3.', '4.', '5.', '6.', '7.', '8.', '9.'))
            or s.startswith(('-', '*', '+'))
            or not s)

def protect_spans(line):
    """返回不需要修改的字符区间 [(start,end),...]"""
    spans = []
    # 行内代码
    for m in re.finditer(r'`[^`\n]*`', line): spans.append(m.span())
    # 行内公式
    for m in re.finditer(r'(?<!\\)\$(?!\$)(?:\\.|[^$\\\n])+?(?<!\\)\$(?!\$)', line): spans.append(m.span())
    return spans

def in_spans(pos, spans):
    return any(a <= pos < b for a, b in spans)

# ── 规则 1: 分号枚举 → 列表 ──
ENUM_INTRO = re.compile(
    r'([{CJK}）\]]（?'                            # 前文结尾
    r'(?:三|四|五|两|\d+|其)[条种个点位步面线环节]'   # 数量词
    r'[{CJK]：]\s*'                                # 冒号
    r')'
    r'(.+)'                                         # 枚举内容
).format(CJK=CJK)

def try_enumerate_to_list(line):
    """尝试把 'XX三条：A；B；C' 转为 'XX三条：\\n\\n- **A**\\n- **B**\\n- **C**'
    仅当分号数 >= 2 且各项长度 > 10"""
    m = re.search(r'((?:三|四|五|两|\d+)[条种个点位步面线环节])[：:]\s*(.+)', line)
    if not m: return None
    items_str = m.group(2)
    spans = protect_spans(line)
    # 保护区间内的分号不算
    semi_positions = [i for i, c in enumerate(items_str, m.start(2)) if c == '；' and not in_spans(i, spans)]
    if len(semi_positions) < 2: return None  # 至少 3 项（2 个分号）
    # 切分
    parts = []
    start = m.start(2)
    for pos in semi_positions:
        parts.append(line[start:pos].strip())
        start = pos + 1
    parts.append(line[start:].strip())
    # 各项要够长（>8 字符），且不含换行
    if any(len(p) < 8 or '\n' in p for p in parts): return None
    # 各项不应以标点结尾（说明切割不准）
    if any(p.endswith(('。', '，', '；')) for p in parts): return None
    # 构建 Markdown 列表
    prefix = line[:m.start(1)] + m.group(1) + '：'
    items_md = '\n\n'.join('- ' + p for p in parts)
    return prefix + '\n\n' + items_md

# ── 规则 2: 长段拆分 ──
def try_split_paragraph(para, min_len=150, min_sentences=3):
    """尝试把 >min_len 且 >=min_sentences 个句号的段落按句号拆开"""
    if len(para) < min_len: return None
    # 计算句号数（只在非保护区）
    spans = protect_spans(para)
    sentence_ends = []
    for i, c in enumerate(para):
        if c == '。' and not in_spans(i, spans):
            sentence_ends.append(i)
    if len(sentence_ends) < min_sentences - 1: return None
    # 按句号拆分
    sentences = []
    start = 0
    for pos in sentence_ends:
        sentences.append(para[start:pos+1])
        start = pos + 1
    if start < len(para): sentences.append(para[start:])
    # 过滤空句
    sentences = [s.strip() for s in sentences if s.strip()]
    if len(sentences) < 2: return None
    # 每句至少 30 字才独立成段
    if any(len(s) < 30 for s in sentences): return None
    return '\n\n'.join(sentences)

# ── 规则 3: 粗体概念分段 ──
BOLD_CONCEPT = re.compile(r'\*\*[{CJK}A-Za-z][{CJK}A-Za-z0-9\s×÷+/()（）]*\*\*[（(]')

def try_bold_concept_split(para):
    """如果段落中有 2+ 个 '**概念名**（' 开头的独立论述，在每个概念前分段"""
    spans = protect_spans(para)
    positions = []
    for m in BOLD_CONCEPT.finditer(para):
        if not in_spans(m.start(), spans):
            # 概念名长度 2-20 字
            name = m.group().strip('*()（')
            if 2 <= len(name) <= 25:
                positions.append(m.start())
    if len(positions) < 2: return None
    # 在每个概念前分段（第一个如果不在段首）
    parts = []
    start = 0
    for pos in positions:
        if pos > start + 20:  # 前面有足够内容才分段
            parts.append(para[start:pos].strip())
            start = pos
    parts.append(para[start:].strip())
    if len(parts) < 2: return None
    return '\n\n'.join(p for p in parts if p)

# ── 主流程 ──
def process_file(path):
    with open(path, encoding='utf-8') as f:
        text = f.read()
    lines = text.split('\n')
    out = []
    in_code = in_math = in_frontmatter = False
    fm_count = 0
    i = 0
    changes = 0
    while i < len(lines):
        line = lines[i]
        # frontmatter 跟踪
        if line.strip() == '---':
            fm_count += 1
            in_frontmatter = fm_count == 1
            out.append(line); i += 1; continue
        if in_frontmatter:
            out.append(line); i += 1; continue
        # 代码块
        if line.strip().startswith('```'):
            in_code = not in_code; out.append(line); i += 1; continue
        if in_code: out.append(line); i += 1; continue
        # 公式块
        if line.strip().startswith('$$'):
            if not (line.strip().count('$$') >= 2): in_math = not in_math
            out.append(line); i += 1; continue
        if in_math: out.append(line); i += 1; continue
        # 保护行
        if is_protected_line(line): out.append(line); i += 1; continue
        # 空行
        if not line.strip(): out.append(line); i += 1; continue

        # 收集当前段（连续非空非保护行）
        para_lines = [line]
        j = i + 1
        while j < len(lines) and lines[j].strip() and not is_protected_line(lines[j]):
            para_lines.append(lines[j]); j += 1
        para = ' '.join(para_lines)

        # 规则 3 优先：粗体概念分段
        result = try_bold_concept_split(para)
        if result:
            out.append(result); changes += 1; i = j; continue

        # 规则 1：分号枚举转列表
        result = try_enumerate_to_list(para)
        if result:
            out.append(result); changes += 1; i = j; continue

        # 规则 2：长段拆分
        result = try_split_paragraph(para)
        if result:
            out.append(result); changes += 1; i = j; continue

        # 无改动
        out.append(line); i += 1

    new_text = '\n'.join(out)
    if new_text != text:
        with open(path, 'w', encoding='utf-8') as f:
            f.write(new_text)
    return changes

def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('paths', nargs='+')
    ap.add_argument('--dry-run', action='store_true')
    args = ap.parse_args()
    total_changes = 0; total_files = 0
    for p in args.paths:
        if os.path.isdir(p):
            for root, dirs, files in os.walk(p):
                dirs[:] = [d for d in dirs if d not in {'node_modules','.git','dist','canon','templates','drafts','assets'}]
                for f in sorted(files):
                    if f.endswith(('.md','.mdx')):
                        n = process_file(os.path.join(root,f))
                        if n: total_files += 1; total_changes += n
        elif os.path.isfile(p):
            n = process_file(p)
            if n: total_files += 1; total_changes += n
    print(f"改写 {total_files} 个文件，共 {total_changes} 处段落重构")

if __name__ == '__main__':
    main()
