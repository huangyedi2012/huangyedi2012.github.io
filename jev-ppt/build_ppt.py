#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
生成《Jev：System One 决策模型》内部分享 PPT（22 页，16:9）。

用法：python3 build_ppt.py      → 同目录生成 Jev模型介绍.pptx
改内容：直接改下面各 slide_xx() 函数里的文案，重新运行即可。
"""
from __future__ import annotations

import math
import re
from pathlib import Path

from PIL import Image as PILImage
from lxml import etree
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_CONNECTOR, MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, MSO_AUTO_SIZE, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.util import Inches, Pt

# ------------------------------------------------------------------ 基本参数
HERE = Path(__file__).resolve().parent
OUT = HERE / "Jev模型介绍.pptx"
TOTAL = 22
HIDDEN_PAGES = {8, 9}          # 隐藏页码：文件里保留，但放映时跳过
SW, SH = 13.333, 7.5           # 幻灯片尺寸（英寸）
ML, MR = 0.6, 0.6              # 左右页边距
CW = SW - ML - MR              # 内容宽度 12.133
TOP = 1.4                      # 标题栏下方内容起始 y
BOTTOM = 6.9                   # 内容底线

FONT = "Arial"                 # 西文；中文交给系统默认（Mac 为苹方，Windows 为雅黑/等线）
FONT_CODE = "Consolas"

# ------------------------------------------------------------------ 配色
def C(h: str) -> RGBColor:
    return RGBColor.from_string(h)

NAVY = C("0B3D91")     # 标题
BLUE = C("1F6FEB")     # 主强调色
BLUE_L = C("DDF0FF")   # 主强调色浅底
BLUE_M = C("9CC3F5")   # 概率条次色
TEXT = C("1F2328")
MUTED = C("5B636B")
CARD = C("F6F8FA")
BORDER = C("D0D7DE")
WHITE = C("FFFFFF")
GREEN = C("1A7F37")
GREEN_L = C("DAFBE1")
AMBER_T = C("7D4E00")
AMBER_L = C("FFF8C5")
AMBER_B = C("D4A72C")
GRAY_T = C("57606A")
GRAY_L = C("EAEEF2")
TEAL = C("1B7C83")
PURPLE = C("8250DF")
ORANGE = C("BC4C00")
CODE_BG = C("F6F8FA")
CODE_TEXT = C("24292E")
CODE_CMT = C("6A737D")
CODE_KEY = C("0550AE")     # JSON 键
CODE_STR = C("116329")     # 字符串值
CODE_NUM = C("953800")     # 数字
CODE_PUNCT = C("6E7781")   # 括号、逗号

# ------------------------------------------------------------------ 基础工具


def style_run(run, size=14, bold=False, color=TEXT, latin=FONT, italic=False):
    f = run.font
    f.size = Pt(size)
    f.bold = bold
    f.italic = italic
    f.color.rgb = color
    f.name = latin


def textbox(slide, x, y, w, h, anchor=MSO_ANCHOR.TOP, wrap=True):
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = wrap
    tf.auto_size = MSO_AUTO_SIZE.NONE
    tf.vertical_anchor = anchor
    tf.margin_left = tf.margin_right = Inches(0.08)
    tf.margin_top = tf.margin_bottom = Inches(0.04)
    return tb, tf


def ls_pt(size, k=1.2):
    """固定行距（磅）。用固定值而不是倍数，行高才不会随中文字体变化。"""
    return Pt(size * k)


def para(tf, text="", size=14, bold=False, color=TEXT, align=PP_ALIGN.LEFT,
         space_after=4, space_before=0, first=False, latin=FONT,
         line_spacing=1.15):
    p = tf.paragraphs[0] if first else tf.add_paragraph()
    p.alignment = align
    p.space_after = Pt(space_after)
    p.space_before = Pt(space_before)
    p.line_spacing = ls_pt(size, line_spacing)
    if text:
        r = p.add_run()
        r.text = text
        style_run(r, size, bold, color, latin)
    return p


def rect(slide, x, y, w, h, fill=CARD, line=BORDER, line_w=0.75,
         shape=MSO_SHAPE.ROUNDED_RECTANGLE, adj=0.08):
    s = slide.shapes.add_shape(shape, Inches(x), Inches(y), Inches(w), Inches(h))
    if shape == MSO_SHAPE.ROUNDED_RECTANGLE:
        s.adjustments[0] = adj
    if fill is None:
        s.fill.background()
    else:
        s.fill.solid(); s.fill.fore_color.rgb = fill
    if line is None:
        s.line.fill.background()
    else:
        s.line.color.rgb = line; s.line.width = Pt(line_w)
    s.shadow.inherit = False
    return s


def shape_text(shape, lines, anchor=MSO_ANCHOR.MIDDLE, align=PP_ALIGN.CENTER, margins=0.06):
    """lines: list of dict(text, size, bold, color, latin)；text 里的 \n 会拆成多段"""
    tf = shape.text_frame
    tf.word_wrap = True
    tf.auto_size = MSO_AUTO_SIZE.NONE
    tf.vertical_anchor = anchor
    tf.margin_left = tf.margin_right = Inches(margins)
    tf.margin_top = tf.margin_bottom = Inches(0.03)
    flat = []
    for ln in lines:
        for part in ln["text"].split("\n"):
            d = dict(ln); d["text"] = part
            flat.append(d)
    for i, ln in enumerate(flat):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = align
        p.space_after = Pt(0)
        p.line_spacing = ls_pt(ln.get("size", 14))
        r = p.add_run(); r.text = ln["text"]
        style_run(r, ln.get("size", 14), ln.get("bold", False), ln.get("color", TEXT), ln.get("latin", FONT))
    return tf


def arrow(slide, x1, y1, x2, y2, color=BLUE, w=1.75):
    c = slide.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, Inches(x1), Inches(y1), Inches(x2), Inches(y2))
    c.line.color.rgb = color
    c.line.width = Pt(w)
    ln = c.line._get_or_add_ln()
    tail = etree.SubElement(ln, qn("a:tailEnd"))
    tail.set("type", "triangle"); tail.set("w", "med"); tail.set("len", "med")


def table(slide, x, y, w, col_widths, rows, row_h=0.42, size=12, header_fill=NAVY,
          header_fills=None, first_col_fill=None, zebra=True, mono_rows=()):
    """rows 里的单元格可以是 str，或 (粗体, 正文) 组合。首行是表头，首列是行标题。
    mono_rows 里的行（除首列外）用等宽字体。"""
    n_rows, n_cols = len(rows), len(rows[0])
    shp = slide.shapes.add_table(n_rows, n_cols, Inches(x), Inches(y), Inches(w), Inches(row_h * n_rows))
    tbl = shp.table
    tbl.first_row = True
    tbl.horz_banding = False
    for i, cw in enumerate(col_widths):
        tbl.columns[i].width = Inches(cw)
    for r in range(n_rows):
        tbl.rows[r].height = Inches(row_h)
    for r, row in enumerate(rows):
        for c, val in enumerate(row):
            cell = tbl.cell(r, c)
            cell.margin_left = cell.margin_right = Inches(0.1)
            cell.margin_top = cell.margin_bottom = Inches(0.04)
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            tf = cell.text_frame
            tf.word_wrap = True
            p = tf.paragraphs[0]
            p.line_spacing = ls_pt(size)
            if r == 0 or (c == 0 and val != ""):
                parts = val if isinstance(val, tuple) else (val,)
                bold, color = (True, WHITE) if r == 0 else (True, NAVY)
                for part in parts:
                    r_ = p.add_run(); r_.text = str(part); style_run(r_, size, bold, color)
            elif isinstance(val, tuple):
                mono = r in mono_rows and c > 0
                latin = FONT_CODE if mono else FONT
                r_ = p.add_run(); r_.text = str(val[0]); style_run(r_, size - (0.5 if mono else 0), True, TEXT, latin)
                r_ = p.add_run(); r_.text = str(val[1]); style_run(r_, size - (0.5 if mono else 0), False, TEXT, latin)
            else:
                mono = r in mono_rows and c > 0
                latin = FONT_CODE if mono else FONT
                r_ = p.add_run(); r_.text = str(val); style_run(r_, size - (0.5 if mono else 0), False, TEXT, latin)
            cell.fill.solid()
            if r == 0:
                cell.fill.fore_color.rgb = (header_fills[c] if header_fills else header_fill)
            elif c == 0 and first_col_fill is not None and val != "":
                cell.fill.fore_color.rgb = first_col_fill
            else:
                cell.fill.fore_color.rgb = (CARD if (r % 2 == 0 and zebra) else WHITE)
    return tbl


JSON_RE = re.compile(r'("(?:[^"\\]|\\.)*")(\s*:)?|(-?\d+(?:\.\d+)?)|([{}\[\],:])|(\s+)|(.)')


def code_block(slide, x, y, w, lines, size=10.5, json_mode=False, lh_k=1.35):
    """代码框。json_mode=True 时按键 / 字符串 / 数字 / 符号分别着色；lh_k = 行高系数。"""
    lh = size * lh_k / 72
    h = len(lines) * lh + 0.18
    rect(slide, x, y, w, h, fill=CODE_BG, line=BORDER, adj=0.04)
    tb, tf = textbox(slide, x + 0.06, y + 0.07, w - 0.12, h - 0.14, wrap=False)
    tf.margin_left = tf.margin_right = Inches(0.04)
    for i, ln in enumerate(lines):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.line_spacing = Pt(size * lh_k)
        p.space_after = Pt(0)
        if json_mode:
            segs = []
            for m in JSON_RE.finditer(ln):
                s, colon, num, punct = m.group(1), m.group(2), m.group(3), m.group(4)
                if s is not None:
                    segs.append((m.group(0), CODE_KEY if colon else CODE_STR))
                elif num is not None:
                    segs.append((num, CODE_NUM))
                elif punct is not None:
                    segs.append((punct, CODE_PUNCT))
                else:
                    segs.append((m.group(0), CODE_TEXT))
            if segs and segs[0][0].isspace():          # 行首缩进用不换行空格保留
                segs[0] = ("\u00a0" * len(segs[0][0]), segs[0][1])
            for text, color in segs:
                r = p.add_run(); r.text = text; style_run(r, size, False, color, FONT_CODE)
            if not segs:
                r = p.add_run(); r.text = " "; style_run(r, size, False, CODE_TEXT, FONT_CODE)
            continue
        stripped = ln.lstrip()
        indent = len(ln) - len(stripped)
        pad = "\u00a0" * indent
        if not stripped:
            r = p.add_run(); r.text = " "; style_run(r, size, False, CODE_TEXT, FONT_CODE)
            continue
        if stripped.startswith("#"):
            r = p.add_run(); r.text = pad + stripped; style_run(r, size, False, CODE_CMT, FONT_CODE)
            continue
        code, comment = (stripped.split("#", 1) + [""])[:2]
        if code.strip().startswith('"') and '":' in code:      # JSON 键高亮
            k_end = code.index('":') + 1
            r = p.add_run(); r.text = pad + code[:k_end]; style_run(r, size, False, CODE_KEY, FONT_CODE)
            r = p.add_run(); r.text = code[k_end:].rstrip(); style_run(r, size, False, CODE_TEXT, FONT_CODE)
        else:
            r = p.add_run(); r.text = pad + code.rstrip(); style_run(r, size, False, CODE_TEXT, FONT_CODE)
        if comment.strip():
            r = p.add_run(); r.text = "   # " + comment.strip(); style_run(r, size, False, CODE_CMT, FONT_CODE)
    return h


def notes(slide, text):
    slide.notes_slide.notes_text_frame.text = text


def hide_slide(slide):
    """给幻灯片打上“隐藏”标记（等价于 PPT 里右键 → 隐藏幻灯片），放映时自动跳过。"""
    slide._element.set("show", "0")


def footer(slide, prs, source=None):
    tb, tf = textbox(slide, SW - MR - 1.2, 7.0, 1.2, 0.3)
    para(tf, f"{len(prs.slides)} / {TOTAL}", 10, False, MUTED, align=PP_ALIGN.RIGHT, first=True)
    if source:
        tb, tf = textbox(slide, ML, 7.0, CW - 1.4, 0.3)
        para(tf, source, 9, False, MUTED, first=True)


def new_slide(prs, title, section, source=None):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    rect(s, ML, 0.42, 0.09, 0.62, fill=BLUE, line=None, shape=MSO_SHAPE.RECTANGLE)
    tb, tf = textbox(s, ML + 0.22, 0.3, 9.3, 0.85, anchor=MSO_ANCHOR.MIDDLE)
    para(tf, title, 24, True, NAVY, first=True, line_spacing=1.05)
    tb, tf = textbox(s, SW - MR - 3.2, 0.3, 3.2, 0.85, anchor=MSO_ANCHOR.MIDDLE)
    para(tf, section, 12, False, MUTED, align=PP_ALIGN.RIGHT, first=True)
    rect(s, ML, 1.2, CW, 0.012, fill=BORDER, line=None, shape=MSO_SHAPE.RECTANGLE)
    footer(s, prs, source)
    return s


def pill(slide, x, y, text, fill, w=None, h=0.28, size=10.5, color=WHITE, bold=True):
    w = w or (0.085 * len(text) + 0.3)
    s = rect(slide, x, y, w, h, fill=fill, line=None, adj=0.5)
    shape_text(s, [dict(text=text, size=size, bold=bold, color=color)], margins=0.03)
    return w


def mini_box(slide, x, y, w, h, text, fill=WHITE, line=BORDER, color=TEXT, size=10, bold=False, latin=FONT):
    b = rect(slide, x, y, w, h, fill=fill, line=line, adj=0.15)
    shape_text(b, [dict(text=text, size=size, bold=bold, color=color, latin=latin)], margins=0.04)
    return b


def label_box(slide, x, y, w, h, text, size=10, color=MUTED, bold=False, align=PP_ALIGN.LEFT):
    tb, tf = textbox(slide, x, y, w, h, anchor=MSO_ANCHOR.MIDDLE)
    para(tf, text, size, bold, color, align=align, first=True, space_after=0)
    return tb


def fmt_p(p):
    s = f"{p:.2f}"
    if s.endswith("0") and not s.endswith(".0"):
        s = s[:-1]
    return s


def prob_bar(slide, x, y, w, items, h=0.2):
    total = sum(p for _, p in items) or 1.0
    pmax = max(p for _, p in items)
    cx = x
    for label, p in items:
        if p <= 0:
            continue
        seg = w * p / total
        rect(slide, cx, y, seg, h, fill=(BLUE if p == pmax else BLUE_M), line=WHITE, line_w=0.5,
             shape=MSO_SHAPE.RECTANGLE)
        if seg > 0.5:
            tb, tf = textbox(slide, cx - 0.3, y + h, seg + 0.6, 0.2)
            tf.margin_top = tf.margin_bottom = Inches(0)
            para(tf, f"{label} {fmt_p(p)}", 10, False, MUTED, align=PP_ALIGN.CENTER, first=True, space_after=0)
        cx += seg


def bottom_strip(slide, text, y=6.28, h=0.55, fill=BLUE_L, color=NAVY, size=13, bold=True):
    s = rect(slide, ML, y, CW, h, fill=fill, line=None)
    shape_text(s, [dict(text=text, size=size, bold=bold, color=color)], align=PP_ALIGN.LEFT, margins=0.16)
    return s


def flow(slide, x, y, boxes, h=0.5, gap=0.28, size=10.5):
    """一行小流程图。boxes: [(文字, 宽, 类型)]，类型：jev / llm / plain / out"""
    cx = x
    style = {"jev": (BLUE, WHITE, True), "llm": (GRAY_T, WHITE, True),
             "plain": (CARD, TEXT, False), "out": (BLUE_L, NAVY, False)}
    for i, (text, w, kind) in enumerate(boxes):
        fill, fg, bold = style[kind]
        b = rect(slide, cx, y, w, h, fill=fill, line=(BORDER if kind == "plain" else None), adj=0.15)
        shape_text(b, [dict(text=text, size=size, bold=bold, color=fg)], margins=0.04)
        cx += w
        if i < len(boxes) - 1:
            arrow(slide, cx + 0.04, y + h / 2, cx + gap - 0.04, y + h / 2, color=MUTED, w=1.25)
            cx += gap
    return cx


def hline(slide, x, y, w):
    rect(slide, x, y, w, 0.012, fill=BORDER, line=None, shape=MSO_SHAPE.RECTANGLE)


# ================================================================== 各页
def slide_cover(prs):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    rect(s, 0, 0, 0.35, SH, fill=NAVY, line=None, shape=MSO_SHAPE.RECTANGLE)
    rect(s, 0.9, 2.8, 0.9, 0.08, fill=BLUE, line=None, shape=MSO_SHAPE.RECTANGLE)
    tb, tf = textbox(s, 0.9, 3.05, 11.6, 1.0)
    para(tf, "Jev：System One 决策模型", 44, True, NAVY, first=True)
    tb, tf = textbox(s, 0.9, 4.15, 11.6, 0.55)
    para(tf, "不生成文本，只对类型化问题返回带校准概率的决策", 22, False, BLUE, first=True)
    notes(s, "【约 30 秒】开场：今天介绍 Jev，一个 System One 决策模型。它和 LLM 不是一类东西——不生成文本，只对类型化问题返回概率。"
             "今天讲两件事：它是什么、怎么用，以及开源生态里有哪些可替代的方案。")


def slide_toc(prs):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    footer(s, prs)
    tb, tf = textbox(s, ML, 2.75, 3.2, 0.9)
    para(tf, "目录", 40, True, NAVY, first=True, space_after=0)
    rect(s, ML, 3.72, 0.9, 0.07, fill=BLUE, line=None, shape=MSO_SHAPE.RECTANGLE)
    tb, tf = textbox(s, ML, 3.92, 3.2, 0.4)
    para(tf, "CONTENTS", 14, False, MUTED, first=True, space_after=0)
    items = [
        ("01", "它是什么、怎么用", BLUE, "成本 · 定义 · 原语与例子 · 适用边界 · 设计原则与案例 · 与 LLM 配合", "03"),
        ("02", "开源生态", PURPLE, "四条训练路线 · 7 个模型逐页拆解 · 选型速查", "10"),
        ("03", "总结与下一步", ORANGE, "三句话回顾 · 行动建议 · Q&A", "22"),
    ]
    x0, w = 4.4, SW - MR - 4.4
    for i, (num, title, color, sub, page) in enumerate(items):
        y = 1.85 + i * 1.5
        tb, tf = textbox(s, x0, y, 0.95, 0.6, anchor=MSO_ANCHOR.MIDDLE)
        para(tf, num, 28, True, color, first=True, space_after=0)
        tb, tf = textbox(s, x0 + 1.05, y - 0.02, w - 2.3, 0.5)
        para(tf, title, 20, True, NAVY, first=True, space_after=0)
        tb, tf = textbox(s, x0 + 1.05, y + 0.5, w - 2.3, 0.36)
        para(tf, sub, 12, False, MUTED, first=True, space_after=0)
        tb, tf = textbox(s, x0 + w - 1.0, y, 1.0, 0.6, anchor=MSO_ANCHOR.MIDDLE)
        para(tf, page, 16, True, color, align=PP_ALIGN.RIGHT, first=True, space_after=0)
        hline(s, x0, y + 1.04, w)
    notes(s, "【约 30 秒】三个部分：先讲它是什么、怎么用，再看开源生态，最后给行动建议。全程约 25 分钟。")


def section_page(prs, num, title, tagline, color, items, note):
    """章节页：左侧大号编号 + 本节标题，右侧本节子目录。items: [(标题, 页码)]"""
    s = prs.slides.add_slide(prs.slide_layouts[6])
    rect(s, 0, 0, 4.9, SH, fill=color, line=None, shape=MSO_SHAPE.RECTANGLE)
    tb, tf = textbox(s, 0.9, 2.0, 3.6, 0.4)
    para(tf, "PART", 14, True, WHITE, first=True, space_after=0)
    tb, tf = textbox(s, 0.85, 2.4, 3.8, 1.25)
    para(tf, num, 66, True, WHITE, first=True, space_after=0, line_spacing=1.0)
    tb, tf = textbox(s, 0.9, 3.8, 3.7, 0.7)
    para(tf, title, 32 if len(title) <= 7 else 27, True, WHITE, first=True, space_after=0)
    rect(s, 0.9, 4.65, 0.9, 0.07, fill=WHITE, line=None, shape=MSO_SHAPE.RECTANGLE)
    tb, tf = textbox(s, 0.9, 4.9, 3.5, 0.9)
    para(tf, tagline, 14, False, WHITE, first=True, line_spacing=1.3)
    footer(s, prs)
    x, w = 5.7, SW - MR - 5.7
    label_box(s, x, 1.5, w, 0.35, "本节目录", size=13, bold=True)
    dense = len(items) > 6
    y0 = 1.95 if dense else 2.15 + (4 - len(items)) * 0.1
    dy = 0.5 if dense else (0.95 if len(items) <= 4 else 0.75)
    row_h = 0.46 if dense else 0.6
    tsize = 14.5 if dense else 18
    for i, (t, page) in enumerate(items):
        y = y0 + i * dy
        n = rect(s, x, y + (row_h - 0.34) / 2, 0.34, 0.34, fill=color, line=None, shape=MSO_SHAPE.OVAL)
        shape_text(n, [dict(text=str(i + 1), size=10.5 if dense else 11.5, bold=True, color=WHITE)], margins=0)
        tb, tf = textbox(s, x + 0.55, y, w - 1.7, row_h, anchor=MSO_ANCHOR.MIDDLE)
        para(tf, t, tsize, True, NAVY, first=True, space_after=0)
        tb, tf = textbox(s, x + w - 1.1, y, 1.1, row_h, anchor=MSO_ANCHOR.MIDDLE)
        para(tf, page, 14 if dense else 16, True, color, align=PP_ALIGN.RIGHT, first=True, space_after=0)
        hline(s, x, y + row_h - 0.02, w)
    notes(s, note)


def slide_pain(prs):
    s = new_slide(prs, "让 LLM 在软件里做判断，成本很高", "Part 1 · 它是什么、怎么用")
    label_box(s, ML, 1.3, 6, 0.26, "LLM 的标准做法", size=11.5, bold=True)
    steps = ["写提示词", "自回归生成（逐 token）", "解析", "校验", "失败就重试"]
    bw, gap = 2.05, 0.45
    x0 = ML + (CW - (len(steps) * bw + (len(steps) - 1) * gap)) / 2
    for i, st in enumerate(steps):
        x = x0 + i * (bw + gap)
        last = i == len(steps) - 1
        box = rect(s, x, 1.6, bw, 0.5, fill=(AMBER_L if last else CARD), line=(AMBER_B if last else BORDER))
        shape_text(box, [dict(text=st, size=12.5, bold=True, color=(AMBER_T if last else TEXT))])
        if not last:
            arrow(s, x + bw + 0.05, 1.85, x + bw + gap - 0.05, 1.85, color=MUTED, w=1.5)
    # 展开“自回归生成”：每写一个 token 跑一次前向，输入 = 提示词 + 已生成的 token
    label_box(s, ML, 2.24, 9.7, 0.24,
              "展开“自回归生成”：每写一个 token 跑一次前向，输入 = 提示词 + 已生成的全部 token", size=10.5, bold=True)
    cw3, cgap, cy, ch = 2.95, 0.2, 2.52, 0.72
    step_info = [
        ("第 1 次前向", "提示词", "{"),
        ("第 2 次前向", "提示词 + {", '"department'),
        ("第 9 次前向", "提示词 + 前 8 个 token", "}"),
    ]
    for i, (step, inp, tok) in enumerate(step_info):
        bx = ML + i * (cw3 + cgap)
        rect(s, bx, cy, cw3, ch, fill=CARD, line=BORDER)
        label_box(s, bx + 0.1, cy + 0.04, 1.6, 0.2, step, size=8.2, color=BLUE, bold=True)
        dbox(s, bx + 0.1, cy + 0.26, 1.44, 0.38, inp, size=8.2)
        arrow(s, bx + 1.56, cy + 0.45, bx + 1.82, cy + 0.45, color=MUTED, w=1.25)
        dbox(s, bx + 1.84, cy + 0.26, 1.01, 0.38, tok, size=8.4, latin=FONT_CODE)
    sx = ML + 3 * cw3 + 3 * cgap
    sb = rect(s, sx, cy, SW - MR - sx, ch, fill=BLUE_L, line=None, adj=0.12)
    shape_text(sb, [dict(text="9 个 token = 9 次前向", size=11.5, bold=True, color=NAVY),
                    dict(text="每一次的输入都在变长；KV cache 只缓存前缀，解码仍逐 token 串行",
                         size=8.0, bold=False, color=NAVY)], margins=0.08)
    label_box(s, ML, 3.27, 11.2, 0.22,
              "注：实际推理会用 KV cache 缓存提示词等前缀、避免重复计算；但每个输出 token 仍要一次前向，解码是串行的。",
              size=8.5, color=MUTED)
    rows = [
        ["成本", "具体表现", "对照"],
        ["慢", "每出一个 token 都要跑一次前向，前后 token 串行依赖", "前沿模型的时延约 3–329 秒"],
        ["贵", "按输入输出 token 计费，一次判断往往消耗成百上千个 token", "输入约 $0.20–$10 / 百万 token，输出更贵"],
        ["不牢靠", "格式可能出错；模型嘴上说“置信度 90%”，并不代表它真有九成把握",
         "所谓 90%，只是生成出来的一串文字，不是校准过的概率"],
    ]
    table(s, ML, 3.54, CW, [1.4, 5.6, 5.133], rows, row_h=0.47, size=12)
    bottom_strip(s, "Jev 的思路：把候选答案在提问时就定死，模型只负责在候选上分配概率——不需要逐 token 地写答案，下一页展开。",
                 y=5.62, h=0.62, size=13.5)
    notes(s, "【约 1.5 分钟】今天让 LLM 在软件里做一个判断，标准路径是上面这五步。重点展开第二步："
             "LLM 是自回归生成的——一个 token 接一个 token 地写，每写一个 token 就要跑一次前向，输入是提示词加上已生成的全部 token。"
             "示例这 9 个 token 就是 9 次前向，答案再短也是几十上百次。实际推理会用 KV cache 缓存前缀、避免重复计算，"
             "但解码仍然只能逐 token 串行，所以慢和贵省不掉。表格是三个固有成本，注意第三行：模型自报的置信度不可信。"
             "最下面是 Jev 的做法：一次前向，全部答案并行给出。")


def rich_line(slide, x, y, w, h, runs, anchor=MSO_ANCHOR.MIDDLE, align=PP_ALIGN.LEFT):
    """单段多 run 富文本行。runs: [(text, size, bold, color, latin)]；行距取最大字号。"""
    tb, tf = textbox(slide, x, y, w, h, anchor=anchor)
    tf.margin_left = tf.margin_right = Inches(0.04)
    p = tf.paragraphs[0]
    p.alignment = align
    p.space_after = Pt(0)
    p.line_spacing = ls_pt(max(r[1] for r in runs), 1.15)
    for text, size, bold, color, latin in runs:
        r_ = p.add_run(); r_.text = text
        style_run(r_, size, bold, color, latin)
    return tb


def _mbar(slide, x, y, w, h, items):
    """紧凑概率条（不画标签，标签单独一行写在下面）。"""
    total = sum(p for _, p in items) or 1.0
    pmax = max(p for _, p in items)
    cx = x
    for _, p in items:
        if p <= 0:
            continue
        seg = w * p / total
        rect(slide, cx, y, seg, h, fill=(BLUE if p == pmax else BLUE_M), line=WHITE, line_w=0.5,
             shape=MSO_SHAPE.RECTANGLE)
        cx += seg


def slide_define(prs):
    s = new_slide(prs, "Jev 是什么：一个只做判断的决策模型", "Part 1 · 它是什么、怎么用")
    # 第一行：一句话定义 + 为什么叫 System One
    lw = 6.55
    rx = ML + lw + 0.23
    rw = SW - MR - rx
    rect(s, ML, TOP, lw, 1.55, fill=BLUE_L, line=None)
    tb, tf = textbox(s, ML + 0.2, TOP, lw - 0.4, 1.55, anchor=MSO_ANCHOR.MIDDLE)
    para(tf, "Jev 是只做判断的决策模型，官方称之为第一个 System One 模型。", 12.5, True, NAVY, first=True, space_after=4)
    para(tf, "TypeSafe AI 于 2026 年 9 月 15 日发布：你把待判断的内容和几个类型化问题交给它，"
             "它返回每个问题的答案和概率——不生成任何文本。", 11.5, False, TEXT, space_after=0, line_spacing=1.22)
    rect(s, rx, TOP, rw, 1.55, fill=CARD, line=BORDER)
    tb, tf = textbox(s, rx + 0.2, TOP, rw - 0.4, 1.55, anchor=MSO_ANCHOR.MIDDLE)
    para(tf, "为什么叫 System One", 13.5, True, NAVY, first=True, space_after=3)
    para(tf, "借用心理学“System 1 / System 2”：System 1 快、直觉、一次到位；System 2 慢而刻意地推理。",
         10.5, False, TEXT, space_after=3, line_spacing=1.2)
    para(tf, "Jev 做 System 1 的活，LLM 更像 System 2——两者是配合关系，不是替代。",
         10.5, True, NAVY, space_after=0, line_spacing=1.2)

    # 第二行：输入 → 1 次前向 → 输出
    fy, fh = 3.15, 2.5
    iw, bw = 3.3, 2.6
    bx = ML + iw + 0.42
    ox = bx + bw + 0.42
    ow = SW - MR - ox
    # 输入
    rect(s, ML, fy, iw, fh, fill=CARD, line=BORDER)
    tb, tf = textbox(s, ML + 0.14, fy + 0.05, iw - 0.28, fh - 0.1)
    para(tf, "输入", 12.5, True, BLUE, first=True, space_after=3)
    p = para(tf, "", 10, False, TEXT, space_after=2, line_spacing=1.2)
    r_ = p.add_run(); r_.text = "state"; style_run(r_, 10, True, TEXT, FONT_CODE)
    r_ = p.add_run(); r_.text = "：要判断的内容（文本或结构化数据）"; style_run(r_, 10, False, TEXT)
    p = para(tf, "", 10, False, TEXT, space_after=0, line_spacing=1.2)
    r_ = p.add_run(); r_.text = "questions"; style_run(r_, 10, True, TEXT, FONT_CODE)
    r_ = p.add_run(); r_.text = "：一次可以问多个类型化问题"; style_run(r_, 10, False, TEXT)
    cx = ML + 0.14
    for color, name in [(BLUE, "Choice"), (TEAL, "Score"), (PURPLE, "Noul")]:
        pw = pill(s, cx, fy + 1.30, name, color, h=0.27, size=9.5)
        cx += pw + 0.1
    label_box(s, ML + 0.14, fy + 1.66, iw - 0.28, 0.72,
              "每个问题只看 state、彼此互不可见；一次请求可以混用三种原语", size=9, color=MUTED)
    # 箭头：输入 → 模型
    arrow(s, ML + iw + 0.06, fy + 1.25, bx - 0.06, fy + 1.25, w=2)
    # 中间：只跑 1 次前向
    rect(s, bx, fy, bw, fh, fill=NAVY, line=None)
    tb, tf = textbox(s, bx + 0.12, fy + 0.06, bw - 0.24, fh - 0.12, anchor=MSO_ANCHOR.MIDDLE)
    para(tf, "Jev", 12.5, True, BLUE_M, align=PP_ALIGN.CENTER, first=True, space_after=1, line_spacing=1.1)
    para(tf, "只跑 1 次前向", 18, True, WHITE, align=PP_ALIGN.CENTER, space_after=5, line_spacing=1.1)
    para(tf, "把 state 和全部问题一起读一遍，直接算出每个问题的答案。",
         10.5, False, WHITE, align=PP_ALIGN.CENTER, space_after=4, line_spacing=1.25)
    para(tf, "不逐 token 写文本", 10.5, True, WHITE, align=PP_ALIGN.CENTER, space_after=8, line_spacing=1.2)
    para(tf, "对照上一页：9 个 token = 9 次前向", 8.5, False, BLUE_M,
         align=PP_ALIGN.CENTER, space_after=0, line_spacing=1.2)
    # 箭头：模型 → 输出
    arrow(s, bx + bw + 0.06, fy + 1.25, ox - 0.06, fy + 1.25, w=2)
    # 输出：三个具体答案
    rect(s, ox, fy, ow, fh, fill=BLUE_L, line=None)
    label_box(s, ox + 0.14, fy + 0.05, ow - 0.28, 0.3,
              "输出：每个问题一个答案对象（一次全部给出）", size=11, color=NAVY, bold=True)
    ans = [
        (BLUE, "Choice", "department", "technical",
         "概率 billing 0.02 · technical 0.96 · sales 0.02    confidence 0.94"),
        (TEAL, "Score", "frustration", "0.59",
         "概率 0: 0.41 · 1: 0.59 · 2: 0.0    confidence 0.38"),
        (PURPLE, "Noul", "is_urgent", "0.99",
         "noul 本身就是“命题为真”的概率；没有 confidence 字段"),
    ]
    ry0, rh, rgap = fy + 0.42, 0.63, 0.045
    for i, (color, tag, name, val, sub) in enumerate(ans):
        ry = ry0 + i * (rh + rgap)
        rx0, rw0 = ox + 0.12, ow - 0.24
        rect(s, rx0, ry, rw0, rh, fill=WHITE, line=None, adj=0.1)
        pill(s, rx0 + 0.1, ry + 0.06, tag, color, w=0.82, h=0.22, size=8.8)
        rich_line(s, rx0 + 0.98, ry + 0.03, rw0 - 1.06, 0.27,
                  [(name, 10, True, TEXT, FONT_CODE), ("  →  ", 10, False, MUTED, FONT),
                   (val, 12.5, True, BLUE, FONT)])
        tb, tf = textbox(s, rx0 + 0.1, ry + 0.32, rw0 - 0.2, 0.27, anchor=MSO_ANCHOR.MIDDLE)
        para(tf, sub, 8.3, False, MUTED, first=True, space_after=0, line_spacing=1.15)

    # 第三行：三个直接好处
    by, bh = 5.83, 1.03
    bw3, bgap = (CW - 2 * 0.23) / 3, 0.23
    benefits = [
        (BLUE, "不会出格式或类型错误", ["候选答案预先给定，模型编不出不合法的值"]),
        (TEAL, "概率是校准的", ["给 0.8 的一批判断约八成成真；", "按阈值决定自动执行还是转人工"]),
        (PURPLE, "又快又便宜", ["一次并行算出全部答案，多数调用约 100 毫秒；", "只按输入 token 计费"]),
    ]
    for i, (acc, t, dl) in enumerate(benefits):
        bx3 = ML + i * (bw3 + bgap)
        rect(s, bx3, by, bw3, bh, fill=CARD, line=BORDER)
        rect(s, bx3, by, 0.07, bh, fill=acc, line=None, shape=MSO_SHAPE.RECTANGLE)
        tb, tf = textbox(s, bx3 + 0.17, by + 0.05, bw3 - 0.25, 0.3)
        para(tf, t, 12.5, True, NAVY, first=True, space_after=0)
        tb, tf = textbox(s, bx3 + 0.17, by + 0.37, bw3 - 0.25, 0.62)
        for j, ln in enumerate(dl):
            para(tf, ln, 10.3, False, TEXT, first=(j == 0), space_after=0, line_spacing=1.22)
    notes(s, "【约 2 分钟】一句话：Jev 是一个只做判断的决策模型。中间这条链路是重点：输入是待判断的 state 加几个类型化问题"
             "（Choice / Score / Noul 三种原语），Jev 只跑一次前向——把 state 和全部问题一起读一遍，就直接算出每个问题的答案，"
             "不逐 token 生成文本。对比上一页：LLM 示例里的 9 个 token 要 9 次前向，Jev 三个问题只要 1 次。"
             "右边是具体返回的三个答案（数值为示意）：类型化的值 + 完整概率分布 + confidence，一次全部给出。"
             "右上解释名字：System One 借用心理学里 System 1 / System 2 的区分，Jev 做 System 1 的活，LLM 更像 System 2，两者是配合关系。"
             "最下面三个好处：不会出非法值、概率校准、又快又便宜。")


def slide_primitives_example(prs):
    s = new_slide(prs, "三种原语：一张速查表 + 一个完整例子", "Part 1 · 它是什么、怎么用",
                  "请求结构取自官方 Quick start（jev-1.14.0）；响应数值为示意")
    rows = [
        ["对照项", "Choice", "Score", "Noul"],
        ["问的是什么", "属于哪一类", "在量表上的位置", "命题是否成立"],
        ["criteria", "对象：选项 → 描述（可写 what/not_for/examples）", "有序数组：逐级描述", "可选：true / false 各一句描述"],
        ["数量范围", "最多 255 个选项", "2–10 级", "—"],
        ["返回", "choice、probabilities、confidence", "score（期望值）、probabilities、confidence", "noul（命题为真的概率）"],
        ["对应的代码结构", "switch / 枚举", "排序、阈值比较", "if"],
    ]
    table(s, ML, TOP, CW, [1.45, 3.8, 3.5, CW - 1.45 - 3.8 - 3.5], rows, row_h=0.38, size=10,
          header_fills=[NAVY, BLUE, TEAL, PURPLE])
    rich_line(s, ML, 3.70, CW, 0.26, [
        ("confidence 怎么读：", 9, True, NAVY, FONT),
        ("不是“答对概率”，而是分布“一边倒”的读数：Choice = (p_max − 1/n)/(1 − 1/n)，本例 0.96、n=3 → 0.94。"
         "接口概率四舍五入到两位小数，≥0.995 才会显示成 1.0，别读成“100% 不会错”。", 9, False, MUTED, FONT),
    ], anchor=MSO_ANCHOR.MIDDLE)
    label_box(s, ML, 3.99, 4.0, 0.25, "请求（JSON）", size=11, bold=True)
    label_box(s, 7.15, 3.99, 4.0, 0.25, "响应（三个答案）", size=11, bold=True)
    req = [
        '{',
        '  "model": "jev-latest",',
        '  "state": "Our API is returning 500 errors; no orders can go through.",',
        '  "questions": {',
        '    "department": {',
        '      "type": "choice", "instructions": "Which team should handle this",',
        '      "criteria": { "billing": "Payment or subscription issues",',
        '                    "technical": "Bugs or integration problems",',
        '                    "sales": "Pricing or account questions" } },',
        '    "frustration": {',
        '      "type": "score", "instructions": "How frustrated the customer appears",',
        '      "criteria": ["Calm", "Frustrated but civil", "Very angry"] },',
        '    "is_urgent": { "type": "noul", "instructions": "The message conveys urgency" }',
        '  }',
        '}',
    ]
    code_block(s, ML, 4.25, 6.35, req, size=8.5, json_mode=True)
    x, w, h = 7.15, SW - MR - 7.15, 0.85
    cards = [
        (BLUE, "choice", "department", "technical",
         "选 technical 的概率 0.96 → confidence 0.94",
         [("billing", 0.02), ("technical", 0.96), ("sales", 0.02)],
         "billing 0.02 · technical 0.96 · sales 0.02"),
        (TEAL, "score", "frustration", "0.59",
         "confidence 仅 0.38：在“平静”和“不满但克制”之间摇摆",
         [("0", 0.41), ("1", 0.59), ("2", 0.0)],
         "0: 0.41 · 1: 0.59 · 2: 0.0"),
        (PURPLE, "noul", "is_urgent", "0.99",
         "命题“消息传达了紧迫性”为真的概率；noul 没有 confidence",
         None, None),
    ]
    for i, (color, tag, name, val, read, bar, bar_txt) in enumerate(cards):
        y = 4.25 + i * (h + 0.05)
        rect(s, x, y, w, h, fill=CARD, line=BORDER)
        pill(s, x + 0.12, y + 0.04, tag, color, w=0.78, h=0.21, size=9)
        rich_line(s, x + 0.98, y + 0.02, 1.65, 0.25,
                  [(name, 11, True, TEXT, FONT_CODE)])
        rich_line(s, x + 0.12, y + 0.25, 1.75, 0.31,
                  [("→ ", 12, True, BLUE, FONT), (val, 14.5, True, BLUE, FONT)])
        tb, tf = textbox(s, x + 1.9, y + 0.26, w - 2.02, 0.33, anchor=MSO_ANCHOR.MIDDLE)
        para(tf, read, 8.5, False, TEXT, first=True, space_after=0, line_spacing=1.15)
        if bar:
            _mbar(s, x + 0.12, y + 0.58, w - 0.24, 0.10, bar)
            tb, tf = textbox(s, x + 0.12, y + 0.68, w - 0.24, 0.17, anchor=MSO_ANCHOR.MIDDLE)
            para(tf, bar_txt, 8, False, MUTED, first=True, space_after=0)
    notes(s, "【约 2 分钟】上面这张表建议拍照：三个原语对应三种代码结构——Choice 像 switch，Score 像排序和比较，Noul 像 if。"
             "然后看下面这个完整例子：左边是官方 Quick start 的请求，一条工单作为 state，一次问三个不同类型的原语；"
             "右边的响应数值是示意。重点讲两点：第一，frustration 是 0–2 量表上的期望值 0.59，confidence 只有 0.38——模型在说它拿不准；"
             "第二，department 选 technical 的概率是 0.96，按 Choice 的公式 (p_max − 1/n)/(1 − 1/n) 算出 confidence 0.94："
             "它只是“分布有多一边倒”的读数，不是额外的答对概率。概率很少真正到 1——接口把概率四舍五入到两位小数，"
             "0.995 以上才会显示成 1.0，而且即使接近 1 也不代表绝不会错，集中的分布同样可能自信地错。"
             "noul 没有 confidence，0.99 本身就是命题为真的概率。三个问题互不可见、只看 state，一次请求并行返回。"
             "补充一句：三个原语均已稳定，另有实验性 Box（在图里找位置，需 Jev 1.14+）。")


def slide_disciplines(prs):
    s = new_slide(prs, "五条设计原则，一个工单案例", "Part 1 · 它是什么、怎么用",
                  "参考：官方文档 Use patterns（五条设计原则 · 7 个架构模式）· Model jaggedness")
    # 来源与前提
    rect(s, ML, TOP, CW, 0.54, fill=BLUE_L, line=None)
    rich_line(s, ML + 0.16, TOP, CW - 0.32, 0.54, [
        ("出处：", 10.5, True, NAVY, FONT),
        ("官方把 Jev 定位为嵌进软件的 AI 原语，不是 Agent——代码掌握控制流，模型只做非结构化数据上的常识判断。"
         "官方给出的五条设计原则：", 10.5, False, TEXT, FONT),
    ])
    # 五条官方原则按主题合并成三张卡：代码优先 / 原子问题（2·3·5）/ 置信度门控（4）
    cards = [
        ("原则 1 · 代码优先", BLUE, 3.30, ["控制流、确定性规则和副作用留在代码里。"]),
        ("原则 2 · 3 · 5 · 原子问题", TEAL, 5.65, [
            ("2", "拆成窄的、类型化的问题，写明确的 instructions 和 criteria"),
            ("3", "每个问题只给它需要的上下文"),
            ("5", "独立的问题一起问，然后在代码里组合答案"),
        ]),
        ("原则 4 · 置信度门控", ORANGE, 2.78, ["用概率和置信度决定：执行、请求确认，还是升级。→ 见右下案例与下一页"]),
    ]
    gap = 0.20
    py, ph = TOP + 0.64, 1.14
    px = ML
    for head, acc, cw_, body in cards:
        rect(s, px, py, cw_, ph, fill=CARD, line=BORDER)
        rect(s, px, py, cw_, 0.06, fill=acc, line=None, shape=MSO_SHAPE.RECTANGLE)
        tb, tf = textbox(s, px + 0.14, py + 0.10, cw_ - 0.24, 0.26)
        para(tf, head, 9.5, True, acc, first=True, space_after=0)
        if isinstance(body[0], tuple):
            tb, tf = textbox(s, px + 0.14, py + 0.37, cw_ - 0.24, 0.73)
            for j, (num, txt) in enumerate(body):
                pp = tf.paragraphs[0] if j == 0 else tf.add_paragraph()
                pp.space_after = Pt(0)
                pp.line_spacing = ls_pt(9.3, 1.2)
                r1 = pp.add_run(); r1.text = num + " · "
                style_run(r1, 9.3, True, TEAL)
                r2 = pp.add_run(); r2.text = txt
                style_run(r2, 9.3, False, TEXT)
        else:
            tb, tf = textbox(s, px + 0.14, py + 0.38, cw_ - 0.24, 0.72)
            para(tf, body[0], 9.5, False, TEXT, first=True, space_after=0, line_spacing=1.26)
        px += cw_ + gap
    # 左下：官方的“别这么做”
    ty, tw = 3.32, 5.25
    rows = [
        ["官方的“别这么做”", "应该这么做"],
        ["问代码能精确计算的事", "算术、日期比较留在代码里"],
        ["一个问题里藏多个判断", "拆成多个原子问题，一次并行问完"],
        ["System Two 式的多层间接", "写直接的指令，指名相关 state"],
        ["给 state 塞过多的上下文", "先在代码里检索、过滤"],
    ]
    table(s, ML, ty, tw, [2.3, tw - 2.3], rows, row_h=0.52, size=11.5)
    tb, tf = textbox(s, ML, ty + 5 * 0.52 + 0.05, tw, 0.23)
    para(tf, "来自官方 Model jaggedness 的四条“别这么做”。", 9, False, MUTED,
         first=True, space_after=0)
    # 右下：同一个任务（工单分诊）把原则 1、2、3、5 串起来
    cx, cw = ML + tw + 0.26, CW - tw - 0.26
    cy, ch = ty, 2.76
    rect(s, cx, cy, cw, ch, fill=CARD, line=BORDER)
    hb = rect(s, cx, cy, cw, 0.34, fill=NAVY, line=None)
    shape_text(hb, [dict(text="同一个任务：给一张客服工单分诊（决定转哪个团队、要不要加急）",
                         size=11, bold=True, color=WHITE)], align=PP_ALIGN.LEFT, margins=0.14)
    rich_line(s, cx + 0.14, cy + 0.38, cw - 0.28, 0.28, [
        ("state：", 10, True, NAVY, FONT),
        ("工单「订单 A-104 被重复扣款，已经 32 天还没退款，请尽快处理。」", 10, False, TEXT, FONT),
    ])
    bad = rect(s, cx + 0.14, cy + 0.70, cw - 0.28, 0.42, fill=AMBER_L, line=AMBER_B)
    shape_text(bad, [dict(text="✗ 一句话全问：「逾期几天？紧急吗？转给谁？」——一题三问，日期还不该让模型算",
                          size=10, bold=True, color=AMBER_T)], align=PP_ALIGN.LEFT, margins=0.12)
    rect(s, cx + 0.14, cy + 1.18, cw - 0.28, 1.49, fill=GREEN_L, line=GREEN)
    gx, gw = cx + 0.26, cw - 0.52
    rich_line(s, gx, cy + 1.23, gw, 0.22, [
        ("✓ 原则 1、2、3、5 一起用", 10, True, GREEN, FONT),
    ])
    rich_line(s, gx, cy + 1.46, gw, 0.22, [
        ("① 代码优先：", 9.5, True, NAVY, FONT),
        ("if ticket.status == \"closed\": return \"no_action\"", 9.5, False, BLUE, FONT_CODE),
    ])
    rich_line(s, gx + 0.95, cy + 1.68, gw - 0.95, 0.22, [
        ("days = (today − due_date).days", 9.5, False, BLUE, FONT_CODE),
        ("   # 日期相减在代码里算", 9.5, False, MUTED, FONT),
    ])
    rich_line(s, gx, cy + 1.90, gw, 0.22, [
        ("② 原子问题：", 9.5, True, NAVY, FONT),
        ("同一请求并行问 Choice topic（billing / orders / account）", 9.5, False, TEXT, FONT),
    ])
    rich_line(s, gx + 0.95, cy + 2.12, gw - 0.95, 0.22, [
        ("+ Noul is_urgent（要加急吗？）+ Noul requests_credentials（索要凭据？）", 9.5, False, TEXT, FONT),
    ])
    rich_line(s, gx, cy + 2.35, gw, 0.22, [
        ("→ 只有相关的 state 进请求；每个答案各带概率，代码按概率和阈值组合", 9.5, False, MUTED, FONT),
    ])
    bottom_strip(s, "最反直觉的两条：能用代码算的别问模型，一个问题只问一件事；原则 4 的置信度门控，就是右下案例“按概率和阈值组合”那一步。",
                 y=6.22, h=0.48, size=12.5)
    notes(s, "【约 2.5 分钟】这一页把官方 Use patterns 的五条设计原则一次给全：前提是 Jev 只是嵌进软件的 AI 原语，不是 Agent——"
             "代码掌握控制流，模型只做非结构化数据上的常识判断。"
             "逐条过：原则 1 代码优先——控制流、确定性规则和副作用留在代码里；"
             "原则 2、3、5 合并成一张原子问题卡：原则 2 把宽泛的判断拆成窄的、类型化的问题，写明确的 instructions 和 criteria；"
             "原则 3 每个问题只给它需要的上下文；原则 5 独立的问题一起问，然后在代码里组合答案；"
             "原则 4 用概率和置信度决定执行、请求确认还是升级，就是置信度门控——右下案例最后一步“按概率和阈值组合出路由与加急”就是它，下一页的级联第一层也是它。"
             "然后用同一个任务把原则 1、2、3、5 串起来：给一张客服工单分诊，决定转给哪个团队、要不要加急。"
             "工单是「订单 A-104 被重复扣款，已经 32 天还没退款，请尽快处理」。"
             "错误做法是一句话全问：逾期几天、紧急吗、转给谁——三件事挤在一个问题里，日期还不该让模型算。"
             "正确做法：已关闭的工单直接 return，日期相减 days = (today − due_date).days 在代码里算（原则 1）；"
             "只把相关的工单 state 放进请求（原则 3）；同一请求并行问 Choice topic 和 Noul is_urgent、Noul requests_credentials（原则 2、5），"
             "各拿各的概率，由代码按概率和阈值组合出路由与加急。左边表格是官方四条“别这么做”和对应的做法。")


def slide_s1s2(prs):
    s = new_slide(prs, "System One + System Two：Jev 与 LLM 配合", "Part 1 · 它是什么、怎么用",
                  "参考：官方文档 Use patterns（和 LLM 配合：System One + System Two）")
    # 上层：两个系统各是什么
    gap = 0.70
    bw = (CW - gap) / 2
    defs = [
        ("System One · Jev", "快、便宜、只做有界判断：决策重复、高频、答案可预先枚举",
         BLUE_L, BLUE, NAVY),
        ("System Two · LLM", "慢、贵、擅长生成与多跳推理：文本、代码、书面理由、一次性复杂推理",
         AMBER_L, AMBER_B, AMBER_T),
    ]
    for i, (title, desc, fill, acc, txtcol) in enumerate(defs):
        bx = ML + i * (bw + gap)
        rect(s, bx, TOP, bw, 0.78, fill=fill, line=None)
        rect(s, bx, TOP, 0.07, 0.78, fill=acc, line=None, shape=MSO_SHAPE.RECTANGLE)
        tb, tf = textbox(s, bx + 0.2, TOP + 0.05, bw - 0.3, 0.28)
        para(tf, title, 12.5, True, txtcol, first=True, space_after=0)
        tb, tf = textbox(s, bx + 0.2, TOP + 0.33, bw - 0.3, 0.40)
        para(tf, desc, 10, False, TEXT, first=True, space_after=0, line_spacing=1.18)
    pill(s, ML + bw + (gap - 0.56) / 2, TOP + 0.23, "配合", NAVY, w=0.56, h=0.32, size=10)
    # 下层：官方给出的四种配合方式（蓝框 = Jev / System One，灰框 = LLM / System Two）
    cells = [
        ("护栏：给 LLM 的输入 / 推理 / 输出把关",
         [("输入 / 推理轨迹 / 输出", 1.9, "plain"), ("Jev 逐条判断", 1.7, "jev"), ("放行 或 拦截", 1.5, "out")],
         "便宜到可以对每一条都跑：有没有越狱企图、引用是否被原文支持、是否偏题。"),
        ("级联第一层：Jev 先筛，没把握再交给 LLM",
         [("请求", 1.0, "plain"), ("Jev 先判", 1.4, "jev"), ("高置信：自动处理\n低置信：LLM 或人", 2.7, "out")],
         "校准的概率让交接很干净——按阈值路由即可。"),
        ("Agent 动手前：先用 Jev 把工具候选缩小",
         [("大量工具候选", 1.6, "plain"), ("Jev 缩小候选", 1.8, "jev"), ("LLM 决定", 1.7, "llm")],
         "候选太多时，先用 Jev 缩小，再让 LLM 决定。"),
        ("自由文本抽取：生成交 LLM，挑选交 Jev",
         [("自由文本", 1.2, "plain"), ("正则 / 生成模型抽候选", 2.3, "llm"), ("Jev 从中选对", 1.6, "jev")],
         "它不擅长生成，但很擅长挑选。"),
    ]
    w, h = 5.95, 1.72
    for i, (title, boxes, cap) in enumerate(cells):
        x = ML + (i % 2) * (w + 0.23)
        y = 2.34 + (i // 2) * (h + 0.16)
        rect(s, x, y, w, h, fill=CARD, line=BORDER)
        n = rect(s, x + 0.15, y + 0.14, 0.34, 0.34, fill=BLUE, line=None, shape=MSO_SHAPE.OVAL)
        shape_text(n, [dict(text=str(i + 1), size=11.5, bold=True, color=WHITE)], margins=0)
        tb, tf = textbox(s, x + 0.6, y + 0.1, w - 0.75, 0.42, anchor=MSO_ANCHOR.MIDDLE)
        para(tf, title, 13.5, True, NAVY, first=True, space_after=0)
        flow(s, x + 0.15, y + 0.58, boxes, h=0.5)
        tb, tf = textbox(s, x + 0.15, y + 1.16, w - 0.3, 0.48)
        para(tf, cap, 11, False, MUTED, first=True, space_after=0, line_spacing=1.15)
    rect(s, ML, 6.08, CW, 0.62, fill=AMBER_L, line=AMBER_B)
    tb, tf = textbox(s, ML + 0.2, 6.12, CW - 0.4, 0.54, anchor=MSO_ANCHOR.MIDDLE)
    pp = para(tf, "", 11.5, first=True, space_after=0)
    r = pp.add_run(); r.text = "分工边界："; style_run(r, 11.5, True, AMBER_T)
    r = pp.add_run(); r.text = "System One 单跳判断顶尖，多跳推理随跳数增加单调变差——多跳交给 LLM（System Two），或拆成多次请求在代码里串联。"
    style_run(r, 11.5, False, TEXT)
    notes(s, "【约 2 分钟】这页讲 System One 和 System Two 怎么配合：Jev 是 System One，快、便宜、只做有界判断；"
             "LLM 是 System Two，慢、贵、擅长生成和多跳推理。官方给了四种常见组合："
             "① Jev 做护栏，对 LLM 的输入、推理轨迹、输出逐条把关；"
             "② Jev 做级联的第一层，高置信自动处理，低置信交给 LLM 或人；"
             "③ Agent 动手前先用 Jev 把工具候选缩小；"
             "④ 抽取自由文本时反过来：生成候选交给 LLM 或正则，挑选交给 Jev。"
             "底部是分工边界：单跳判断 Jev 顶尖，多跳会随跳数增加单调变差——多跳交给 LLM，或拆成多次请求在代码里串联。")


def slide_scenarios(prs):
    s = new_slide(prs, "适用边界：哪些场景适合 Jev？", "Part 1 · 它是什么、怎么用")
    b = rect(s, ML, TOP, CW, 0.58, fill=BLUE_L, line=None)
    shape_text(b, [dict(text="分水岭只有一条：答案空间是否有界、能否预先写出来——可枚举的判断交给 Jev，生成与推理交给 LLM，能算的交给代码。",
                        size=13, bold=True, color=NAVY)], align=PP_ALIGN.LEFT, margins=0.2)
    rows = [
        ["✓ 适合交给 Jev（答案可预先枚举）", "✗ 不适合（答案写不出来，或需要生成 / 推理 / 计算）"],
        ["工单 / 内容的分类与路由", "写文章、写代码、写解释"],
        ["内容审核、输入输出护栏", "开放式生成（候选无法预先枚举）"],
        ["重排序、按量表打分", "多跳推理、多层间接引用"],
        ["给 Agent 的工具调用当“门卫”", "精确算术、计数、日期比较"],
        ["对海量“暗数据”逐行打标", "需要给出理由、可审计解释的场景"],
        ["实时循环里的决策（游戏、界面交互）", "一个问题里藏多个判断"],
    ]
    table(s, ML, 2.10, CW, [6.0665, 6.0665], rows, row_h=0.45, size=12,
          header_fills=[GREEN, ORANGE])
    # 边界上的提醒：无幻觉不等于不会错
    cy, ch = 5.36, 0.90
    rect(s, ML, cy, CW, ch, fill=AMBER_L, line=AMBER_B)
    rect(s, ML, cy, 0.09, ch, fill=AMBER_B, line=None, shape=MSO_SHAPE.RECTANGLE)
    tb, tf = textbox(s, ML + 0.25, cy + 0.06, CW - 0.45, ch - 0.12, anchor=MSO_ANCHOR.MIDDLE)
    para(tf, "“无幻觉”不等于“不会错”", 13, True, AMBER_T, first=True, space_after=2)
    para(tf, "Jev 不会输出不合法的值，但仍会把概率分错：官方工作流评测准确率 67.8%，低于最强 LLM 的 74.1%。"
             "它赢在快约两个数量级、便宜约两个数量级，以及“知道自己什么时候不准”——"
             "在大量高频判断上，“够准 + 便宜 + 知道自己什么时候不准”比“最准”更值钱。",
         10.5, False, TEXT, space_after=0, line_spacing=1.22)
    bottom_strip(s, "拿不准时的测试：把候选答案写出来——写得出来就适合 Jev；写不出来，就该换 LLM 或者干脆用代码。",
                 y=6.38, h=0.48, size=12.5)
    notes(s, "【约 2 分钟】分水岭一句话：答案空间是否有界。左列六类场景都满足；右列六类都违反——要么答案写不出来，"
             "要么需要生成、推理或计算。拿不准时用最下面的测试：把候选答案写出来，写得出来就适合 Jev。"
             "中间这个提示框一定要讲：Jev 不是更准——官方工作流评测 67.8%，低于最强 LLM 的 74.1%；"
             "它赢在快、便宜、知道自己什么时候不准，所以适合大量高频、有界的判断。"
             "这页对应官方文档里的 Model jaggedness 清单。")


def slide_eco_overview(prs):
    s = new_slide(prs, "开源生态：Jev 闭源，社区三个月给出 17 个方案", "Part 2 · 开源生态")
    tb, tf = textbox(s, ML, TOP, CW, 0.45)
    para(tf, "Jev 只能通过托管 API 使用，权重和训练细节都没有公开。社区复现大多实现了相同的接口——把 SDK 的 base_url 改一下，就能换成自己部署的模型。",
         12, False, TEXT, first=True, space_after=0)
    rows = [
        ["训练路线", "怎么训", "特点与代表"],
        ["监督微调", "纯交叉熵 + 温度校准", "最简单、最便宜，入门首选 · Kev"],
        ["校准项与混合目标", "把 Brier / KL 等校准项直接写进损失", "让“诚实”成为训练目标 · FlexDM、Sieve"],
        ["蒸馏", "拿老师的完整输出分布当软标签", "白拿老师的校准，但学生越不过老师 · GLiDE、JEV-9B"],
        ["RLCD 与强化学习", "用恰当评分规则做奖励跑策略梯度", "最接近官方说法 · Karpo、Clef"],
    ]
    table(s, ML, 1.95, CW, [2.1, 4.9, 5.133], rows, row_h=0.4, size=11.5)
    cx, cy, cw, ch = ML, 4.15, 6.6, 2.65
    rect(s, cx, cy, cw, ch, fill=CARD, line=BORDER)
    label_box(s, cx + 0.15, cy + 0.06, cw - 0.3, 0.3, "传承关系：谁学了谁（箭头 = 学自）", size=12, color=NAVY, bold=True)
    bw, bh = 1.4, 0.44
    ky, fy = cy + 0.6, cy + 1.62
    kx, sx, rx, fx = cx + 0.3, cx + 2.3, cx + 4.5, cx + 0.3
    for bx, by, name, fill, fg in [(kx, ky, "Kev", WHITE, NAVY), (sx, ky, "Sieve", WHITE, NAVY),
                                   (fx, fy, "FlexDM", WHITE, NAVY), (rx, ky, "Karpo", NAVY, WHITE)]:
        mini_box(s, bx, by, bw, bh, name, fill=fill, line=(BORDER if fill == WHITE else None), color=fg, size=12, bold=True)
    arrow(s, kx + bw + 0.05, ky + bh / 2, sx - 0.05, ky + bh / 2)
    label_box(s, kx + bw - 0.3, ky - 0.3, 1.5, 0.26, "对比其掩码", size=9, align=PP_ALIGN.CENTER)
    arrow(s, sx + bw + 0.05, ky + bh / 2, rx - 0.05, ky + bh / 2)
    label_box(s, sx + bw - 0.55, ky - 0.3, 2.3, 0.26, "共享块 + 分支 + 双向层", size=9, align=PP_ALIGN.CENTER)
    arrow(s, fx + bw + 0.05, fy + bh / 2, rx + bw / 2, ky + bh + 0.03)
    label_box(s, fx + bw + 0.9, fy + 0.22, 1.6, 0.26, "问题清单前置", size=9)
    label_box(s, cx + 0.15, cy + 2.28, cw - 0.3, 0.28, "独立谱系（未写借鉴关系）：GLiDE、JEV-9B、Clef", size=9.5)
    x = cx + cw + 0.23
    w2 = SW - MR - x
    label_box(s, x, cy, w2, 0.3, "榜单：Jev Decision Index（社区维护的公开榜单）", size=11.5, color=NAVY, bold=True)
    rows = [
        ["符号", "含义"],
        ["Full", "主排名：60% 同技能私测 + 40% 新领域私测"],
        ["Public", "只算公开基准，仅作参考"],
        ["=N", "并列：与组内第一名分差不超过 0.9 分"],
        ["Jev 1.14.0", "本尊参照线：=14（0.4.1 面板，2026-12-12）"],
    ]
    table(s, x, cy + 0.35, w2, [1.3, w2 - 1.3], rows, row_h=0.4, size=11)
    label_box(s, x, cy + 2.37, w2, 0.26, "不同面板版本（0.3 / 0.4.1）不能直接互比", size=9.5)
    notes(s, "【约 2 分钟】Jev 闭源，但社区三个月出了 17 个可复现方案，大多接口兼容。上面按训练目标分四条路线。"
             "左下的传承图今天会反复用到：Kev 第一个把架构变成代码；Sieve 对比了它的掩码；FlexDM 贡献问题清单前置；Karpo 学了 FlexDM 和 Sieve。"
             "右下先交代榜单怎么读，后面每个模型页的 =N 都是这个意思。")


def _model_frame(prs, title, diag_label=None, rank=None, rank_sub="Jev Decision Index",
                 source=None, band=True):
    s = new_slide(prs, title, "" if rank else "Part 2 · 开源生态", source)
    if rank:
        tb, tf = textbox(s, SW - MR - 3.5, 0.32, 3.5, 0.46, anchor=MSO_ANCHOR.MIDDLE)
        para(tf, rank, 15, True, NAVY, align=PP_ALIGN.RIGHT, first=True, space_after=0)
        tb, tf = textbox(s, SW - MR - 3.5, 0.80, 3.5, 0.26, anchor=MSO_ANCHOR.MIDDLE)
        para(tf, rank_sub, 8.5, False, MUTED, align=PP_ALIGN.RIGHT, first=True)
    if band:
        rect(s, ML, 1.42, CW, 2.35, fill=WHITE, line=BORDER)
        label_box(s, ML + 0.18, 1.46, CW - 0.36, 0.28, diag_label, size=10.5, color=NAVY, bold=True)
    return s


def dbox(s, x, y, w, h, main, sub=None, fill=WHITE, line=BORDER, color=TEXT,
         size=10, bold=False, sub_color=None, sub_size=8.5, main2=None, latin=FONT):
    b = rect(s, x, y, w, h, fill=fill, line=line, adj=0.12)
    lines = [dict(text=main, size=size, bold=bold, color=color, latin=latin)]
    if main2:
        lines.append(dict(text=main2, size=size - 1.2, bold=False, color=color, latin=latin))
    if sub:
        lines.append(dict(text=sub, size=sub_size, bold=False, color=(sub_color or MUTED), latin=latin))
    shape_text(b, lines, margins=0.04)
    return b


def hnote(s, y, text, size=9.0, h=0.34):
    b = rect(s, ML + 0.2, y, CW - 0.4, h, fill=BLUE_L, line=None, adj=0.12)
    shape_text(b, [dict(text=text, size=size, bold=False, color=NAVY)], align=PP_ALIGN.LEFT, margins=0.12)


def _model_cards(s, cards):
    w, gap, y, h = 3.89, 0.23, 3.94, 1.9
    accents = (BLUE, TEAL, PURPLE)
    for i, (title, lines) in enumerate(cards):
        x = ML + i * (w + gap)
        acc = accents[i]
        rect(s, x, y, w, h, fill=CARD, line=BORDER)
        rect(s, x, y, 0.07, h, fill=acc, line=None, shape=MSO_SHAPE.RECTANGLE)
        tb, tf = textbox(s, x + 0.16, y + 0.09, w - 0.28, 0.3)
        para(tf, title, 12.5, True, NAVY, first=True, space_after=0)
        tb, tf = textbox(s, x + 0.16, y + 0.42, w - 0.28, h - 0.5)
        for j, ln in enumerate(lines):
            p = tf.paragraphs[0] if j == 0 else tf.add_paragraph()
            p.alignment = PP_ALIGN.LEFT
            p.space_after = Pt(3)
            p.line_spacing = ls_pt(10.5, 1.2)
            r_ = p.add_run(); r_.text = "· "
            style_run(r_, 10.5, True, acc)
            if isinstance(ln, tuple):
                r_ = p.add_run(); r_.text = ln[0]
                style_run(r_, 10.5, True, TEXT)
                if ln[1]:
                    r_ = p.add_run(); r_.text = ln[1]
                    style_run(r_, 10.5, False, TEXT)
            else:
                r_ = p.add_run(); r_.text = ln
                style_run(r_, 10.5, False, TEXT)


def _diag_jev9b(s):
    dbox(s, 0.82, 2.06, 1.78, 0.78, "state + 类型化问题", "一次 prefill · 无解码", size=10, bold=True)
    arrow(s, 2.63, 2.45, 2.87, 2.45)
    dbox(s, 2.92, 1.86, 3.55, 0.74, "Qwen3.5-9B（冻结）", "语言权重与基座 bit-identical",
         size=11.5, bold=True, sub_size=8.5)
    dbox(s, 2.92, 2.68, 3.55, 0.42, "LoRA r=16 / α=32 · 40.1M（只训 0.5% 参数）",
         fill=BLUE_L, line=None, color=NAVY, size=9.5, bold=True)
    arrow(s, 6.5, 2.23, 6.84, 2.23)
    dbox(s, 6.9, 1.86, 2.55, 0.74, "24-slot 决策头（98k）", "从 lm_head 行初始化",
         size=11, bold=True, sub_size=8.5)
    for i, t in enumerate(["noul 0–1", "score 2–7", "choice 8–23"]):
        x = 6.9 + i * 0.86
        b = rect(s, x, 2.68, 0.78, 0.42, fill=CARD, line=BORDER, adj=0.15)
        shape_text(b, [dict(text=t, size=8.2, bold=True, color=NAVY)], margins=0.02)
    arrow(s, 9.48, 2.23, 9.82, 2.23)
    dbox(s, 9.88, 1.86, 2.62, 1.24, "各类概率输出", "noul / score / choice\n非激活 slot 掩码",
         fill=BLUE_L, line=None, color=NAVY, sub_color=NAVY, size=11.5, bold=True, sub_size=9)
    hnote(s, 3.24, "训练信号：老师 Jev 1.13 的完整输出分布作软标签（498,010 行）+ 程序化金标 94,801 行"
                   "｜损失 KL(老师‖学生) + 0.5×RPS（Score 题）｜原 lm_head 不训练，System 2 能力保留", size=9)


def slide_jev9b(prs):
    s = _model_frame(prs, "JEV-9B：把 Jev 1.13 当老师蒸馏",
                     "模型结构：冻结的 Qwen3.5-9B + LoRA 旁路 + 24-slot 决策头，一次 prefill 出概率")
    _diag_jev9b(s)
    _model_cards(s, [
        ("定位与出身", [
            ("出品方：", "AutoTrust AI Lab，专注 System One 决策模型的开源组织"),
            ("路线：", "知识蒸馏——把闭源 Jev 1.13 的完整输出分布当老师"),
            ("后续：", "JEV-27B（基座 Qwen3.8-27B）已冲到 =7 · Full 67.95"),
        ]),
        ("训练配方", [
            "数据：498,010 行 Jev 1.13 软标签 + 94,801 行程序化金标；30% Choice 做选项置换",
            "损失：KL(老师‖学生) + 0.5×RPS（仅 Score 题）",
            "工程：LoRA r=16 + 24-slot 决策头共 40.1M（0.5% 参数），单张 B200 约 3 小时",
        ]),
        ("成绩与代价", [
            "像老师：分布 KL≈0.019，Choice 首选一致率 90.2%，ECE 0.0007",
            "但有限：独立人工标注 benchmark 只达老师的 90%（0.694 vs 0.769）",
            "代价：需要大量调用闭源 API；老师升级不会自动跟上；接口不兼容",
        ]),
    ])
    bottom_strip(s, "=32 · Full 42.15：学得最像 Jev 的学生——适合复刻 Jev 行为，不追求接口兼容。",
                 y=6.02, h=0.62, size=12.5)
    notes(s, "【约 1.5 分钟】第一个模型 JEV-9B，榜单 =32。它最纯粹：老师就是闭源 Jev 1.13，把完整输出分布当软标签，"
             "学生是冻结的 Qwen3.5-9B 加 LoRA 和 24-slot 决策头，只训 0.5% 参数。"
             "成绩两极：和老师的分布 KL 0.019、ECE 0.0007 极像；但独立人工标注只到老师的九成——学生越不过老师。")


def _diag_clef(s):
    dbox(s, 0.82, 1.9, 1.7, 0.74, "文本 / 图像", "图像先过 vision encoder\n64k 上下文",
         size=10.5, bold=True, sub_size=8.2)
    arrow(s, 2.54, 2.27, 2.74, 2.27)
    dbox(s, 2.76, 1.84, 4.5, 1.16, "Qwen3.8-27B（冻结）",
         "选项证据路由 + 跨字段联合注意力\nschema 绑定打分 + 词汇先验",
         main2="flash：Qwen3.5-9B（冻结）", size=11.5, bold=True, sub_size=8.4)
    dbox(s, 2.76, 3.04, 4.5, 0.36, "可训练：LoRA r=256 + routing head（联合训练）",
         fill=BLUE_L, line=None, color=NAVY, size=9.5, bold=True)
    arrow(s, 7.28, 2.4, 7.52, 2.4)
    dbox(s, 7.58, 1.84, 2.15, 1.16, "prefill-only 读出",
         "并行打分 schema 选项\n每个选项一个概率，不生成文本",
         size=10.8, bold=True, sub_size=8.4)
    rect(s, 9.85, 1.84, 2.65, 1.56, fill=CARD, line=BORDER)
    tb, tf = textbox(s, 9.95, 1.9, 2.45, 1.44)
    para(tf, "训练配方", 10.5, True, NAVY, first=True, space_after=3)
    para(tf, "数据：内部合成，对字段顺序 / 提示词 / schema 结构做排列组合",
         8.5, False, TEXT, space_after=2, line_spacing=1.18)
    para(tf, "主损失：标签平滑 CE + Brier", 8.5, False, TEXT, space_after=2, line_spacing=1.18)
    para(tf, "次级目标：自研 RLCD——相邻序数给 partial credit、奖励精确记录、reference penalty 防漂移",
         8.5, False, TEXT, space_after=0, line_spacing=1.18)
    hnote(s, 3.44, "读出：prefill-only，一次并行给全部 schema 选项打分｜带 vision 与 64k 上下文（Jev 仅文本、32k）"
                   "｜与 Jev 完全接口兼容：改端点、密钥和模型名即可", size=9, h=0.3)


def slide_clef(prs):
    s = _model_frame(prs, "Clef：Cloudflare 的工业级决策模型",
                     "模型结构：冻结 Qwen3.8-27B + rank-256 LoRA + routing head，并行打分 schema 选项")
    _diag_clef(s)
    _model_cards(s, [
        ("定位与出身", [
            ("出品方：", "Cloudflare Workers AI 团队，已用于内部威胁情报并托管于 Workers AI"),
            ("特点：", "带 vision encoder（可分类图像）与 64k 上下文（Jev 仅文本、32k）"),
            ("开源：", "权重 Apache-2.0，主模型 27B、flash 9B"),
        ]),
        ("训练配方", [
            "基座：冻结 Qwen3.8-27B（flash：Qwen3.5-9B）",
            "可训练：routing head + rank-256 LoRA 联合优化",
            "损失：标签平滑 CE + Brier 为主，自研 RLCD 作次级目标（相邻序数 partial credit、精确记录奖励、reference penalty 防漂移）",
        ]),
        ("成绩与接口", [
            "BANKING77 macro-F1 94.20（Jev 79.74），WorkflowEvals 4 项中 3 项胜 Jev",
            "延迟：中位 209 ms（flash 38.8 ms）",
            "接口：与 Jev 完全兼容，改端点、密钥和模型名即可",
        ]),
    ])
    bottom_strip(s, "=19 · Full 54.92：想要“改个 base_url 就换掉 Jev”的工业方案，先看 Clef（flash 更小更快）。",
                 y=6.02, h=0.62, size=12.5)
    notes(s, "【约 1.5 分钟】Clef 是 Cloudflare 的工业方案，=19。姿态和 JEV-9B 相反：不追求蒸馏 Jev，而是把接口做完全兼容——"
             "改端点就能换。结构上冻结 Qwen3.8-27B，联合训练 routing head 和 rank-256 LoRA；损失用标签平滑 CE 加 Brier，"
             "RLCD 做次级目标。还带 vision 和 64k 上下文，BANKING77 上 94.20 明显超过 Jev。")


def pic(s, name, x, y, w=None, h=None):
    """插入 img/ 下的原始说明图（PNG，由 SVG 转出）。"""
    path = HERE / "img" / name
    if not path.exists():
        return None
    kw = {}
    if w:
        kw["width"] = Inches(w)
    if h:
        kw["height"] = Inches(h)
    return s.shapes.add_picture(str(path), Inches(x), Inches(y), **kw)


def mruns(p, toks, size, color=CODE_TEXT):
    """LaTeX 风格公式：toks = [(text, style)]，style ∈ v 变量(斜体) / n 正体 / sub / sup。"""
    for txt, st in toks:
        r = p.add_run()
        r.text = txt
        if st == "v":
            style_run(r, size, False, color, "Times New Roman")
            r.font.italic = True
        elif st == "sub":
            style_run(r, size * 0.75, False, color, "Times New Roman")
            r.font.italic = True
            r.font._rPr.set("baseline", "-25000")
        elif st == "subn":
            style_run(r, size * 0.75, False, color, "Times New Roman")
            r.font._rPr.set("baseline", "-25000")
        elif st == "sup":
            style_run(r, size * 0.75, False, color, "Times New Roman")
            r.font._rPr.set("baseline", "30000")
        elif st == "b":
            style_run(r, size, True, color, "Times New Roman")
        else:
            style_run(r, size, False, color)


def formula_math(s, x, y, w, toks, size=11):
    tb, tf = textbox(s, x, y, w, size * 1.6 / 72 + 0.08, wrap=False)
    pp = tf.paragraphs[0]
    pp.space_after = Pt(0)
    pp.line_spacing = ls_pt(size, 1.1)
    mruns(pp, toks, size)
    return tb


def slide_kev(prs):
    s = _model_frame(prs, "Kev：训练代码全开，可自己微调",
                     rank="=15 · Full 59.56",
                     source="Kev 原始代码库：github.com/jaredpalmer/kev（Apache-2.0，训练 / 微调 / 评测 / 部署全开源）",
                     band=False)

    # ① 样本怎么打包的：原文打包图（全宽）
    x, y = ML, 1.42
    rect(s, x, y, CW, 1.74, fill=CARD, line=BORDER)
    rect(s, x, y, 0.07, 1.74, fill=BLUE, line=None, shape=MSO_SHAPE.RECTANGLE)
    tb, tf = textbox(s, x + 0.16, y + 0.05, 3.4, 0.28)
    para(tf, "① 样本怎么打包的", 12, True, NAVY, first=True, space_after=0)
    label_box(s, x + 3.6, y + 0.06, CW - 3.6 - 0.16, 0.26,
              "seg：state 全为 0，第 k 个问题分支 = k｜位置 id 在每个分支开头重新计数",
              size=9, color=MUTED, align=PP_ALIGN.RIGHT)
    pic(s, "kev-packing.png", x + 0.29, y + 0.38, w=11.55)

    # ②③④ 三栏（③ 用原文图，给它更宽的栏）
    w2, w3, w4, gap3, ch3 = 3.85, 5.05, 2.78, 0.225, 2.96
    y2 = 3.30

    # ② 因果掩码：按原文图重绘的块因果掩码矩阵 + 公式
    x = ML
    rect(s, x, y2, w2, ch3, fill=CARD, line=BORDER)
    rect(s, x, y2, 0.07, ch3, fill=TEAL, line=None, shape=MSO_SHAPE.RECTANGLE)
    tb, tf = textbox(s, x + 0.16, y2 + 0.05, w2 - 0.28, 0.28)
    para(tf, "② 因果掩码（块因果掩码，原文图）", 12, True, NAVY, first=True, space_after=0)
    pic(s, "kev-block-mask.png", x + 0.15, y2 + 0.36, w=w2 - 0.30)
    formula_math(s, x + 0.15, y2 + 2.46, w2 - 0.3, [
        ("allow(i, j) ⇔ j ≤ i", "n")], size=8.5)
    formula_math(s, x + 0.15, y2 + 2.68, w2 - 0.3, [
        ("　　∧ ( ", "n"), ("seg", "v"), ("j", "sub"), (" = 0 ∨ ", "n"),
        ("seg", "v"), ("i", "sub"), (" )", "n")], size=8.5)

    # ③ 读出头的设计：原文指针头图（含 z_i 公式）
    x = ML + w2 + gap3
    rect(s, x, y2, w3, ch3, fill=CARD, line=BORDER)
    rect(s, x, y2, 0.07, ch3, fill=PURPLE, line=None, shape=MSO_SHAPE.RECTANGLE)
    tb, tf = textbox(s, x + 0.16, y2 + 0.05, w3 - 0.28, 0.28)
    para(tf, "③ 读出头：指针头（PointerHead）", 12, True, NAVY, first=True, space_after=0)
    pic(s, "kev-pointer-head.png", x + 0.15, y2 + 0.36, w=w3 - 0.30)
    tb, tf = textbox(s, x + 0.15, y2 + 2.66, w3 - 0.28, 0.22)
    para(tf, "从零训练 · 无词表输出头、prefill-only · 温度 T 发布前拟合（不改 argmax）",
         8.5, False, MUTED, first=True, space_after=0)

    # ④ 损失函数的设计：原文公式
    x = ML + w2 + gap3 + w3 + gap3
    rect(s, x, y2, w4, ch3, fill=CARD, line=BORDER)
    rect(s, x, y2, 0.07, ch3, fill=ORANGE, line=None, shape=MSO_SHAPE.RECTANGLE)
    tb, tf = textbox(s, x + 0.16, y2 + 0.05, w4 - 0.28, 0.28)
    para(tf, "④ 损失函数的设计", 12, True, NAVY, first=True, space_after=0)
    label_box(s, x + 0.16, y2 + 0.40, w4 - 0.3, 0.34,
              "核心：每题在本题选项上做交叉熵，一条记录按问题数取平均", size=8.8,
              color=TEXT, align=PP_ALIGN.LEFT)
    formula_math(s, x + 0.15, y2 + 0.78, w4 - 0.25, [
        ("L", "v"), ("record", "sub"), (" = ", "n"), ("1/Q", "n"), (" · Σ", "n"), ("q", "sub"),
        (" ", "n"), ("L", "v"), ("CE", "subn"), ("(q)", "sub")], size=10)
    formula_math(s, x + 0.15, y2 + 1.06, w4 - 0.25, [
        ("L", "v"), ("CE", "subn"), ("(q)", "sub"), (" = − log ", "n"),
        ("p", "v"), ("θ", "sub"), ("(", "n"), ("y", "v"), ("q", "sub"), (")", "n")], size=10)
    tb, tf = textbox(s, x + 0.16, y2 + 1.36, w4 - 0.28, 0.34)
    para(tf, "y_q：正确选项的下标；数学上等价于 K 个选项上的 one-hot。", 8.8, False, MUTED,
         first=True, space_after=0, line_spacing=1.18)
    label_box(s, x + 0.16, y2 + 1.78, w4 - 0.3, 0.34,
              "软目标（如“不可知”的均匀分布）改用软目标交叉熵", size=8.8,
              color=TEXT, align=PP_ALIGN.LEFT)
    formula_math(s, x + 0.15, y2 + 2.16, w4 - 0.25, [
        ("L", "v"), ("soft", "sub"), ("(q)", "sub"), (" = − Σ", "n"), ("k", "sub"),
        (" ", "n"), ("t", "v"), ("q,k", "sub"), (" · log ", "n"), ("p", "v"), ("θ", "sub"), ("(k)", "n")], size=10)

    # 底部：训练设置与数据声明
    rect(s, ML, 6.38, CW, 0.52, fill=BLUE_L, line=None)
    tb, tf = textbox(s, ML + 0.2, 6.40, CW - 0.4, 0.48)
    pp = tf.paragraphs[0]
    pp.space_after = Pt(0)
    pp.line_spacing = ls_pt(10, 1.15)
    for txt, bold in [("训练设置：", True),
                      ("0.8B / 4B / 9B → Qwen3.5 + LoRA r=16；27B → Qwen3.8-27B 全量 SFT（非 LoRA）", False)]:
        r_ = pp.add_run(); r_.text = txt
        style_run(r_, 10, bold, NAVY if bold else TEXT)
    pp2 = tf.add_paragraph()
    pp2.space_after = Pt(0)
    pp2.line_spacing = ls_pt(9.5, 1.15)
    for txt, bold in [("数据与声明：", True),
                      ("decision-v7 主训练集（1 万条公开 + 896 生成策略 + 1,680 规则样例）；未使用任何 Jev 输出训练；"
                       "出厂温度 0.8B 2.35 · 4B 2.41 · 9B 2.19 · 27B 1.32", False)]:
        r_ = pp2.add_run(); r_.text = txt
        style_run(r_, 9.5, bold, NAVY if bold else TEXT)

    notes(s, "【约 2 分钟】Kev 是 Jared Palmer（Vercel 前 VP of AI）的个人项目，0.8B / 4B / 9B / 27B 全家桶，"
             "声明未用任何 Jev 输出训练；Jev Decision Index =15 · Full 59.56。这页按四个部分拆，图和公式对应它的实现："
             "① 打包——上面这条 token 序列就是一条记录：state 是 seg 0，每个问题一个分支，位置 id 在分支开头重新计数；"
             "② 块因果掩码——矩阵每格是一对 query/key（原文新图，按 seg 着色：蓝 state、青 分支 1、橙 分支 2，白 屏蔽）；"
             "允许 i 看 j 当且仅当 j 不在 i 之后、且 j 属于 state 或与 i 同分支；"
             "③ 读出——指针头从零训练，图里是原文的示例：问题分支里每个 </opt> 的末位隐状态经 W_k 作键，"
             "<decide> 的末位隐状态经 W_q 作查询，z_i = (W_k h_i)^T (W_q h_decide) / √d_p 再 softmax(z/T)；"
             "无词表输出头、prefill-only；温度发布前拟合、不改 argmax；"
             "④ 损失——核心是每题选项交叉熵按题平均；带软目标（如“不可知”）时改用软目标交叉熵。"
             "最下面小字是训练设置：0.8B/4B/9B 用 LoRA r=16，27B 全量 SFT。"
             "原始代码库 github.com/jaredpalmer/kev；27B 在 transfer-v4 locked test 0.889（Jev 0.857），"
             "Kev-4B 训练一次约 1 美元、单张 H100 约 56 分钟，想动手就从 Kev-4B 开始微调。")


def slide_flexdm(prs):
    s = _model_frame(prs, "FlexDM（上）：样本怎么排布、读两遍",
                     rank="=7 · Full 67.56", rank_sub="Jev Decision Index · FlexDM 纯推理",
                     source="FlexDM 原始代码库：github.com/1000luca/FlexDM（MIT）· 博客 1000luca.github.io/blog/flexdm",
                     band=False)

    cw1, cw2, cw3, gap3 = 3.90, 4.10, 3.68, 0.22
    y0, h0 = 1.42, 2.50

    # ① 请求 JSON（原文例子，indent = 2）
    x = ML
    rect(s, x, y0, cw1, h0, fill=CARD, line=BORDER)
    rect(s, x, y0, 0.07, h0, fill=BLUE, line=None, shape=MSO_SHAPE.RECTANGLE)
    tb, tf = textbox(s, x + 0.16, y0 + 0.04, cw1 - 0.28, 0.24)
    para(tf, "① 请求 JSON（原文例子，indent = 2）", 11.5, True, NAVY, first=True, space_after=0)
    code_block(s, x + 0.15, y0 + 0.32, cw1 - 0.30, [
        '{',
        '  "state": "The laptop I ordered still hasn\'t arrived after',
        '    a week. I think my card was charged twice, too.",',
        '  "questions": {',
        '    "team": {',
        '      "type": "choice",',
        '      "instructions": "Which team should this go to?",',
        '      "criteria": {',
        '        "shipping": "Delivery delays",',
        '        "billing": "Payments, refunds",',
        '        "tech": "Product faults" } },',
        '    "urgent": {',
        '      "type": "noul",',
        '      "instructions": "Does this inquiry need an',
        '        answer today?",',
        '      "criteria": { "true": "Money is at risk",',
        '        "false": "Otherwise" } } }',
        '  }',
        '}',
    ], size=6, json_mode=True, lh_k=1.2)

    # ② question-first 渲染：team 行（原文）
    x = ML + cw1 + gap3
    rect(s, x, y0, cw2, h0, fill=CARD, line=BORDER)
    rect(s, x, y0, 0.07, h0, fill=BLUE, line=None, shape=MSO_SHAPE.RECTANGLE)
    tb, tf = textbox(s, x + 0.16, y0 + 0.04, cw2 - 0.28, 0.24)
    para(tf, "② question-first 渲染：team 行（原文）", 11.5, True, NAVY, first=True, space_after=0)
    code_block(s, x + 0.15, y0 + 0.32, cw2 - 0.30, [
        "Questions that will be asked about the context:",
        "  - Which team should this inquiry go to?",
        "  - Does this inquiry need an answer today?",
        "Context:",
        "The laptop I ordered still hasn't arrived after a week.",
        "I think my card was charged twice, too.",
        "Question: Which team should this inquiry go to?",
        "Options:",
        "(A) shipping: Delivery delays, lost packages",
        "(B) billing: Payments, refunds",
        "(C) tech: Product faults, how-to questions",
        "Answer: (",
    ], size=7, lh_k=1.5)

    # ③ 读两遍：team 行（原文，中段省略）
    x = ML + cw1 + gap3 + cw2 + gap3
    rect(s, x, y0, cw3, h0, fill=CARD, line=BORDER)
    rect(s, x, y0, 0.07, h0, fill=BLUE, line=None, shape=MSO_SHAPE.RECTANGLE)
    tb, tf = textbox(s, x + 0.16, y0 + 0.04, cw3 - 0.28, 0.24)
    para(tf, "③ 读两遍：team 行（原文，中段省略）", 11.5, True, NAVY, first=True, space_after=0)
    code_block(s, x + 0.15, y0 + 0.32, cw3 - 0.30, [
        "Questions that will be asked about the context:",
        "  - Which team … - Does this inquiry …",
        "Context:",
        "The laptop I ordered still hasn't arrived …",
        "Question: Which team … Options: (A)… (B)… (C)…",
        "Read the same input again before answering:",
        "Questions that will be asked …（第二份完全相同）",
        "Context:",
        "The laptop I ordered still hasn't arrived …",
        "Question: Which team … Options: (A)… (B)… (C)…",
        "Answer: (",
    ], size=6.5, lh_k=1.5)

    # ④ 不同排布的实验结果（原文表）+ 基座说明
    y3 = 4.01
    rect(s, ML, y3, CW, 2.45, fill=CARD, line=BORDER)
    rect(s, ML, y3, 0.07, 2.45, fill=ORANGE, line=None, shape=MSO_SHAPE.RECTANGLE)
    tb, tf = textbox(s, ML + 0.16, y3 + 0.05, 7.0, 0.26)
    para(tf, "④ 不同排布的实验结果（公开样本 2,000 请求，vLLM FP8；延迟 = 中位 / 均值 / p80 ms）",
         11.5, True, NAVY, first=True, space_after=0)
    label_box(s, ML + 0.16, y3 + 0.36, CW - 0.3, 0.22,
              "基座：google/gemma-4-31B-it（60 层 = 50 sliding-window + 10 global，全部因果），全程冻结——FlexDM 纯推理零训练。",
              size=8.8, color=TEXT, align=PP_ALIGN.LEFT)
    rows = [
        ["读法组合", "样本指数", "相对基准", "延迟中位 / 均值 / p80 (ms)"],
        ["正文先（基准）", "55.45", "—", "73 / 190 / 240"],
        ["问题先，读一遍", "61.03", "+5.58", "77 / 235 / 261"],
        ["问题先 + ≤3,000 token 读两遍（FlexDM）", "62.82", "+7.37（比问题先再 +1.79）", "145 / 412 / 621"],
        ["问题先 + ≤6,000 token 读两遍", "62.92", "+7.47", "154 / 499 / 685"],
    ]
    table(s, ML + 0.15, y3 + 0.62, CW - 0.30, [4.7, 1.5, 3.0, 2.63], rows, row_h=0.28,
          size=9.5, header_fill=NAVY)
    tb, tf = textbox(s, ML + 0.16, y3 + 2.06, CW - 0.3, 0.22)
    para(tf, "阈值教训：一开始对所有请求读两遍，一条长检索请求 1,446 秒、慢 28 倍（prefix cache 失效）；"
             "放宽到 6,000 token 只多 0.10 分 → 阈值定在 3,000。", 8.8, False, MUTED, first=True, space_after=0)

    notes(s, "【约 2 分钟】FlexDM 是 KAIST FlexML Lab Hyunjae Cheon 的个人研究，纯推理、不改权重（=7 · Full 67.56），"
             "基座 gemma-4-31B-it 全程冻结。整页跟官网同一个例子走：state 是笔记本一周没到、疑似重复扣款，"
             "两个问题——team（choice，shipping / billing / tech，金标 billing）和 urgent（noul，金标 true）；金标只在训练评测用。"
             "① 请求 JSON（indent = 2）。② 渲染成 question-first Prompt：问题清单提到正文前，"
             "正文第一个 token 就知道之后会被问什么——公开样本仅此一步 +5.6（55.45 → 61.03）；"
             "渲染规则：choice 按 criteria 键顺序编号 A/B/C，noul 固定渲染 (A) no / (B) yes。"
             "③ 读两遍——≤3,000 token 的请求加一句 Read the same input again before answering，整段重复、"
             "只在末尾接 Answer: (：因果注意力下第二份能看到第一份全部，等效双向重读，再 +1.79 → 62.82；"
             "选项顺序反转 top-1 变化率 9.19% → 7.21%。"
             "④ 表格：6,000 只比 3,000 多 0.10 分但更慢；超阈值会打断 prefix cache，一条长请求 1,446 秒、慢 28 倍，"
             "所以阈值停在 3,000。")


def eq_center(s, name, cx, cy, card_w, disp_h):
    """把公式图（透明 PNG）水平居中放进卡片。"""
    path = HERE / "img" / name
    iw, ih = PILImage.open(path).size
    w = min(card_w - 0.40, disp_h * (iw / ih))
    h = w * ih / iw
    px = cx + (card_w - w) / 2
    pic(s, name, px, cy, w=w, h=h)


def bullets9(s, x, y, w, h, lines, size=9.5, dot=NAVY):
    tb, tf = textbox(s, x, y, w, h)
    for j, ln in enumerate(lines):
        pp = tf.paragraphs[0] if j == 0 else tf.add_paragraph()
        pp.space_after = Pt(4)
        pp.line_spacing = ls_pt(size, 1.3)
        r_ = pp.add_run(); r_.text = "· "
        style_run(r_, size, True, dot)
        r_ = pp.add_run(); r_.text = ln
        style_run(r_, size, False, TEXT)
    return tb


def slide_flexdm_lora(prs):
    s = _model_frame(prs, "FlexDM-LoRA（下）：设置、训练、校准与双 seed",
                     rank="=3 · Full 71.61", rank_sub="Jev Decision Index · FlexDM-LoRA v2.1",
                     source="adapter：huggingface.co/1000luca/FlexDM-LoRA-v2.1（CC BY-SA 4.0）· 代码同 FlexDM（MIT）",
                     band=False)

    cw, gap, ch = 5.95, 0.23, 2.66
    pos = [(ML, 1.42), (ML + cw + gap, 1.42), (ML, 4.22), (ML + cw + gap, 4.22)]
    accents = (BLUE, TEAL, PURPLE, ORANGE)

    # ① LoRA 的设置（LaTeX 公式居中）
    x, y = pos[0]
    rect(s, x, y, cw, ch, fill=CARD, line=BORDER)
    rect(s, x, y, 0.07, ch, fill=accents[0], line=None, shape=MSO_SHAPE.RECTANGLE)
    tb, tf = textbox(s, x + 0.16, y + 0.05, cw - 0.28, 0.26)
    para(tf, "① LoRA 的设置", 12, True, NAVY, first=True, space_after=0)
    eq_center(s, "eq-lora.png", x, y + 0.62, cw, 0.36)
    bullets9(s, x + 0.16, y + 1.22, cw - 0.28, ch - 1.30, [
        "注入：60 层 × 7 投影——注意力 q/k/v/o + MLP gate/up/down",
        "冻结：基座权重、RMSNorm、embedding、输出层全部不动",
        "超参：rank 64 · dropout 0 · lr 1e-4 · 1 epoch",
        "s 的作用：只缩放已学好的增量 ΔW、控制服务强度——训练时等价 s=1；服务时 0 退回基座 / 1 全量 / 0.5 一半（v1.0 / v2.0 = 0.5，v2.1 = 0.7）",
    ], size=9.5, dot=accents[0])

    # ② 训练 loss：自蒸馏（教师从哪里来）
    x, y = pos[1]
    rect(s, x, y, cw, ch, fill=CARD, line=BORDER)
    rect(s, x, y, 0.07, ch, fill=accents[1], line=None, shape=MSO_SHAPE.RECTANGLE)
    tb, tf = textbox(s, x + 0.16, y + 0.05, cw - 0.28, 0.26)
    para(tf, "② 训练 loss：自蒸馏（教师从哪里来）", 12, True, NAVY, first=True, space_after=0)
    eq_center(s, "eq-loss.png", x, y + 0.38, cw, 0.26)
    tb, tf = textbox(s, x + 0.16, y + 0.70, cw - 0.28, 0.42)
    para(tf, "教师从哪里来：不引入第二个模型——教师就是同一份冻结基座，按 FlexDM 排布自己读出的分布；"
             "多数题取正序 / 倒序逐项平均，计算 / 推理题用 thinking 分布。", 8.8, False, MUTED,
         first=True, space_after=0, line_spacing=1.18)
    terms = [
        ("eq-ce.png", 9.18, 0.22, "硬标签交叉熵——把正确项 billing 的概率往上推"),
        ("eq-kl.png", 6.45, 0.22, "软目标——学生分布对齐教师（只约束形状）"),
        ("eq-brier.png", 5.97, 0.30, "严格适当评分规则——同时惩罚欠自信与过自信"),
    ]
    ty = y + 1.18
    for name, ratio, ih, text in terms:
        iw = ih * ratio
        pic(s, name, x + 0.16, ty + 0.03, w=iw)
        tb, tf = textbox(s, x + 0.16 + iw + 0.12, ty, cw - 0.30 - iw - 0.12, 0.30,
                         anchor=MSO_ANCHOR.MIDDLE)
        para(tf, text, 9, False, TEXT, first=True, space_after=0)
        ty += 0.36
    formula_math(s, x + 0.15, y + 2.28, cw - 0.3, [
        ("一条样本：1.3093 + 1.0×0.0154 + 0.3×0.9294 ≈ ", "n"), ("1.6036", "b")], size=9.5)

    # ③ 校准：按题型重拟合温度（LaTeX 公式居中）
    x, y = pos[2]
    rect(s, x, y, cw, ch, fill=CARD, line=BORDER)
    rect(s, x, y, 0.07, ch, fill=accents[2], line=None, shape=MSO_SHAPE.RECTANGLE)
    tb, tf = textbox(s, x + 0.16, y + 0.05, cw - 0.28, 0.26)
    para(tf, "③ 校准：按题型重拟合温度", 12, True, NAVY, first=True, space_after=0)
    eq_center(s, "eq-calib.png", x, y + 0.66, cw, 0.30)
    tb, tf = textbox(s, x + 0.16, y + 1.16, cw - 0.28, ch - 1.24)
    bl = [
        "训练后在公开测试之外的独立校准集上重拟合：一半拟合、一半确认",
        "温度只缩放分布、不改 argmax——准确率完全不变",
    ]
    for j, ln in enumerate(bl):
        pp = tf.paragraphs[0] if j == 0 else tf.add_paragraph()
        pp.space_after = Pt(4)
        pp.line_spacing = ls_pt(9.5, 1.3)
        r_ = pp.add_run(); r_.text = "· "
        style_run(r_, 9.5, True, accents[2])
        r_ = pp.add_run(); r_.text = ln
        style_run(r_, 9.5, False, TEXT)

    # ④ v2.1 双 seed：训练 2×rank-64，推理合并为 rank-128（LaTeX 公式居中）
    x, y = pos[3]
    rect(s, x, y, cw, ch, fill=CARD, line=BORDER)
    rect(s, x, y, 0.07, ch, fill=accents[3], line=None, shape=MSO_SHAPE.RECTANGLE)
    tb, tf = textbox(s, x + 0.16, y + 0.05, cw - 0.28, 0.26)
    para(tf, "④ v2.1 双 seed：训练 2×rank-64，推理合并为 rank-128", 12, True, NAVY, first=True, space_after=0)
    eq_center(s, "eq-concat.png", x, y + 0.40, cw, 0.30)
    tb, tf = textbox(s, x + 0.16, y + 0.78, cw - 0.28, ch - 0.86)
    bl = [
        "训练：同数据同配置训两个 seed，各得 rank-64 的 ΔW = B·A",
        "推理：拼接为一个 rank-128 LoRA——B_new（d×128）· A_new（128×d）",
        "乘积是 d×d、rank ≤ 128，且精确等于两次增量的平均（不是直接训练 rank-128）",
        "不 merge 也能直接挂 vLLM；服务 s=0.7 → 每个 seed 0.35",
        "拼接改变概率缩放 → 温度重拟合",
        "vLLM 坑：global 层无独立 v_proj——k_proj 的 LoRA 复制到 v_proj",
    ]
    for j, ln in enumerate(bl):
        pp = tf.paragraphs[0] if j == 0 else tf.add_paragraph()
        pp.space_after = Pt(3)
        pp.line_spacing = ls_pt(9.5, 1.25)
        r_ = pp.add_run(); r_.text = "· "
        style_run(r_, 9.5, True, accents[3])
        r_ = pp.add_run(); r_.text = ln
        style_run(r_, 9.5, False, TEXT)

    notes(s, "【约 2 分钟】FlexDM-LoRA 四块：LoRA 设置、训练 loss、校准、v2.1 双 seed，公式都是原文的 LaTeX 形式。"
             "① LoRA 设置——60 层 × 7 投影挂旁路，基座权重、RMSNorm、embedding、输出层全冻结；rank 64、dropout 0、lr 1e-4、1 epoch；"
             "s 只缩放已学好的增量、不参与训练：s=0 退回基座、s=1 全量、s=0.5 一半；v1.0/v2.0 服务 s=0.5，v2.1 s=0.7。"
             "② 训练 loss——自蒸馏：教师就是冻结基座自己按 FlexDM 读出的分布，多数题取正序 / 倒序平均，计算题用 thinking 分布；"
             "训练输入与服务一致，仅选项顺序打乱。"
             "③ 校准——按题型重拟合温度：choice T = 10.9757 − 1.7016·ln n，noul 10.732；一半拟合一半确认；"
             "温度只缩放分布、不改 argmax，准确率不变。"
             "④ v2.1 双 seed——两个 seed 各训 rank-64；为什么推理能合并成一个 rank-128："
             "½ΔW₀ + ½ΔW₁ = ½B₀A₀ + ½B₁A₁ = [½B₀ ½B₁]·[A₀; A₁] = B_new·A_new——"
             "B_new 是 d×128、A_new 是 128×d，乘积 d×d 且 rank ≤ 128，正好是一个 rank-128 LoRA，"
             "而且精确等于两次增量的平均；不 merge 直接挂 vLLM，服务 s=0.7（各 0.35）；"
             "部署时 global 层 k_proj 的 LoRA 要复制到 v_proj。"
             "结果 =3 · Full 71.61，新域 62.57 全场第 2；adapter CC BY-SA 4.0，代码 MIT。")


def slide_sieve(prs):
    s = _model_frame(prs, "Sieve-31B-v4（上）：样本组成与注意力规则",
                     rank="=3 · Full 71.52", rank_sub="Jev Decision Index · Sieve-31B-v4",
                     source="Sieve 原始代码库：github.com/sthanika-ai/Sieve（Apache-2.0）· 模型卡 huggingface.co/sthanika-ai/Sieve-31B-v4",
                     band=False)

    # ① 样本怎么排布：shared block（段 0）+ 每个问题一个分支
    x, y = ML, 1.42
    rect(s, x, y, CW, 1.30, fill=CARD, line=BORDER)
    rect(s, x, y, 0.07, 1.30, fill=BLUE, line=None, shape=MSO_SHAPE.RECTANGLE)
    tb, tf = textbox(s, x + 0.16, y + 0.04, 6.0, 0.26)
    para(tf, "① 样本怎么排布：shared block（段 0）+ 每个问题一个分支", 12, True, NAVY,
         first=True, space_after=0)
    label_box(s, x + 6.4, y + 0.05, CW - 6.4 - 0.16, 0.24,
              "每个问题块以自己的 Answer: ( 结尾；多题一次前向，state 只读一次",
              size=9, color=MUTED, align=PP_ALIGN.RIGHT)
    dbox(s, x + 0.30, y + 0.36, 4.10, 0.46, "shared block（段 0）",
         "system turn + 问题清单 + Context: state",
         fill=BLUE_L, line=None, color=NAVY, size=9.5, bold=True, sub_size=7.8)
    arrow(s, x + 4.46, y + 0.59, x + 4.70, y + 0.59)
    dbox(s, x + 4.76, y + 0.36, 3.55, 0.46, "问题 1 块（段 1）",
         "Question + Options (A)(B)(C) + Answer: (", size=8.5)
    arrow(s, x + 8.37, y + 0.59, x + 8.61, y + 0.59)
    dbox(s, x + 8.67, y + 0.36, 3.55, 0.46, "问题 2 块（段 2）",
         "Question + Options + Answer: (", size=8.5)
    tb, tf = textbox(s, x + 0.30, y + 0.90, CW - 0.6, 0.22)
    para(tf, "段 0 · shared　　段 1　　段 2（分支 1 的 Answer: ( 后直接跟分支 2）", 8,
         False, MUTED, first=True, space_after=0)

    # ② 结构改动：注意力规则（原文图，放大）
    y2, cw2 = 2.86, 7.30
    rect(s, ML + (CW - cw2) / 2, y2, cw2, 3.72, fill=CARD, line=BORDER)
    rect(s, ML + (CW - cw2) / 2, y2, 0.07, 3.72, fill=TEAL, line=None, shape=MSO_SHAPE.RECTANGLE)
    tb, tf = textbox(s, ML + (CW - cw2) / 2 + 0.16, y2 + 0.05, cw2 - 0.28, 0.26)
    para(tf, "② 结构改动：注意力规则——10 global 块双向，50 滑窗段隔离 + 因果（原文图）",
         12, True, NAVY, first=True, space_after=0)
    label_box(s, ML + (CW - cw2) / 2 + 0.16, y2 + 3.38, cw2 - 0.3, 0.24,
              "两类层都按段隔离：问题之间互不可见；滑窗层叠加因果 + 1,024 窗口",
              size=9, color=MUTED, align=PP_ALIGN.RIGHT)
    pic(s, "sieve-attention-rule.png", ML + (CW - 7.00) / 2, y2 + 0.40, w=7.00)

    notes(s, "【约 1.5 分钟】Sieve-31B-v4 是 Sthānika AI（PurpleTalk 研究部门，海得拉巴）的 31B 模型，"
             "基座 gemma-4-31B-it，权重 Apache-2.0，已落地 Ello / Mina。"
             "① 样本怎么排布——chat template（thinking off）渲染成一条序列：shared block（system + 问题清单 + state，段 0）"
             "+ 每个问题一个分支，每个分支自带 Answer: ( 答案槽；尖括号是真实 special token，输入先转义；"
             "标签 A–J、AA…最多 255 个，与答案槽共用 token id。"
             "② 结构改动——10 个 global 层去掉因果改块双向（shared 只读 shared，问题块读 shared + 自己，双向），"
             "50 个滑窗层保留因果 + 1,024 窗口；两类层都按段隔离，问题之间互不可见。"
             "与 Kev 的块因果掩码思路相近：先按段限制可见范围，再要求 j ≤ i；滑窗层只是再多一个 1,024 窗口条件。"
             "训练与推理同一套规则：head.pt 记录，sieve 加载时设置。训练与校准见下一页。")


def slide_sieve_train(prs):
    s = _model_frame(prs, "Sieve-31B-v4（下）：两阶段训练、损失与校准",
                     rank="=3 · Full 71.52", rank_sub="Jev Decision Index · Sieve-31B-v4",
                     source="Sieve 原始代码库：github.com/sthanika-ai/Sieve（Apache-2.0）· 模型卡 huggingface.co/sthanika-ai/Sieve-31B-v4",
                     band=False)
    accents = (BLUE, TEAL, PURPLE, ORANGE)

    # ① 两阶段时间线
    x, y = ML, 1.42
    rect(s, x, y, CW, 1.30, fill=CARD, line=BORDER)
    rect(s, x, y, 0.07, 1.30, fill=ORANGE, line=None, shape=MSO_SHAPE.RECTANGLE)
    tb, tf = textbox(s, x + 0.16, y + 0.04, 6.0, 0.26)
    para(tf, "① 两阶段训练：全参微调 → 定向 LoRA → 合并后才校准", 12, True, NAVY,
         first=True, space_after=0)
    tl = [
        ("Stage 1：全参 29.29B", "双 seed · 7,914 步\n8×A100-40GB ≈ 108 h/seed", BLUE_L, NAVY),
        ("0.35 / 0.35 / 0.30", "与基座混合（向基座收缩 30%）", WHITE, TEXT),
        ("Stage 2：rank-32 LoRA", "300 步 · 6×A100 · 6 h 10 m", BLUE_L, NAVY),
        ("0.75 强度合并", "进 dense 权重（无 adapter 发布）", WHITE, TEXT),
        ("温度校准", "合并后才拟合（最小化 NLL）", BLUE_L, NAVY),
    ]
    bw, gp = 2.18, 0.22
    bx = x + 0.30
    for i, (main, sub, fill, col) in enumerate(tl):
        dbox(s, bx, y + 0.38, bw, 0.70, main, sub, fill=fill, line=None,
             color=col, size=9.5, bold=True, sub_size=7.8)
        if i < len(tl) - 1:
            arrow(s, bx + bw + 0.03, y + 0.72, bx + bw + 0.19, y + 0.72)
        bx += bw + gp

    # ② 损失公式卡（LaTeX 原文公式）
    x, y = ML, 3.00
    rect(s, x, y, CW, 1.64, fill=CARD, line=BORDER)
    rect(s, x, y, 0.07, 1.64, fill=TEAL, line=None, shape=MSO_SHAPE.RECTANGLE)
    tb, tf = textbox(s, x + 0.16, y + 0.05, 7.0, 0.26)
    para(tf, "② 损失函数：CE + 1.0·KL + 0.3·Brier（选项标签 logits，训练时 T = 1）",
         12, True, NAVY, first=True, space_after=0)
    eq_center(s, "eq-sieve-loss.png", x, y + 0.42, CW, 0.52)
    tb, tf = textbox(s, x + 0.16, y + 1.06, CW - 0.3, 0.52)
    para(tf, "在选项标签 logits 上计算（训练时 T = 1，推理用校准温度）。CE：硬标签推高正确选项｜"
             "KL：软目标对齐教师（多数题正 / 倒序平均；计算题 thinking 分布）｜"
             "Brier：严格适当评分规则，同时惩罚欠自信与过自信。",
         9.5, False, TEXT, first=True, space_after=0, line_spacing=1.25)

    # ③④ 两栏：一条样本数值 ｜ 校准
    w3b, gapb = 5.95, 0.23
    y3 = 4.78
    x = ML
    rect(s, x, y3, w3b, 1.72, fill=CARD, line=BORDER)
    rect(s, x, y3, 0.07, 1.72, fill=PURPLE, line=None, shape=MSO_SHAPE.RECTANGLE)
    tb, tf = textbox(s, x + 0.16, y3 + 0.05, w3b - 0.28, 0.26)
    para(tf, "③ 一条训练样本的损失怎么算（原文例子）", 12, True, NAVY, first=True, space_after=0)
    code_block(s, x + 0.15, y3 + 0.36, 2.62, [
        '{ "gold": "billing",',
        '  "student": { "shipping": 0.62,',
        '    "billing": 0.27, "tech": 0.11 },',
        '  "teacher": { "shipping": 0.55,',
        '    "billing": 0.35, "tech": 0.10 } }',
    ], size=7.5, json_mode=True)
    formula_math(s, x + 2.92, y3 + 0.42, 2.9, [
        ("CE = −ln 0.27 ≈ 1.3093", "n")], size=10)
    formula_math(s, x + 2.92, y3 + 0.70, 2.9, [
        ("KL ≈ 0.0154", "n")], size=10)
    formula_math(s, x + 2.92, y3 + 0.98, 2.9, [
        ("Brier ≈ 0.9294", "n")], size=10)
    formula_math(s, x + 2.92, y3 + 1.26, 2.9, [
        ("L ≈ 1.3093 + 0.0154", "n")], size=10)
    formula_math(s, x + 2.92, y3 + 1.52, 2.9, [
        ("　 + 0.3×0.9294 ≈ 1.6036", "n")], size=10)
    tb, tf = textbox(s, x + 0.16, y3 + 1.84, w3b - 0.28, 0.42)
    para(tf, "学生把错误的 shipping 排最高（0.62）→ CE 最大；KL 小——两者形状接近；"
             "CE 和 Brier 一起把 billing 往上推。", 8.8, False, MUTED, first=True, space_after=0,
         line_spacing=1.15)
    x = ML + w3b + gapb
    rect(s, x, y3, w3b, 1.72, fill=CARD, line=BORDER)
    rect(s, x, y3, 0.07, 1.72, fill=accents[2], line=None, shape=MSO_SHAPE.RECTANGLE)
    tb, tf = textbox(s, x + 0.16, y3 + 0.05, w3b - 0.28, 0.26)
    para(tf, "校准：按题型重拟合温度", 12, True, NAVY, first=True, space_after=0)
    tb, tf = textbox(s, x + 0.16, y3 + 0.36, w3b - 0.28, 1.28)
    bl = [
        "独立校准集（公开测试之外）一半拟合、一半确认",
        "choice：T = 10.9757 − 1.7016·ln n（team n=3 → 9.1063；n=4 → 8.62）",
        "noul：T = 10.732（固定）",
        "确认集 ECE 0.123 → 0.030；温度单调 → 准确率不变",
        "是 / 否偏置校正：证据太弱，公开样本 61.03 → 60.72，放弃",
    ]
    for j, ln in enumerate(bl):
        pp = tf.paragraphs[0] if j == 0 else tf.add_paragraph()
        pp.space_after = Pt(3)
        pp.line_spacing = ls_pt(9, 1.2)
        r_ = pp.add_run(); r_.text = "· "
        style_run(r_, 9, True, accents[2])
        r_ = pp.add_run(); r_.text = ln
        style_run(r_, 9, False, TEXT)

    # 底部条：数据与边界
    rect(s, ML, 6.56, CW, 0.34, fill=BLUE_L, line=None)
    tb, tf = textbox(s, ML + 0.2, 6.58, CW - 0.4, 0.30, anchor=MSO_ANCHOR.MIDDLE)
    pp = tf.paragraphs[0]
    pp.space_after = Pt(0)
    for txt, bold, col in [
        ("数据与边界：", True, NAVY),
        ("Stage 1 1,012,882 条 / 1,307,608 题（双 seed 同文件，超长丢弃不截断）；"
         "Stage 2 96,000 混合集（新数据 5,580 条 14.5% + replay）｜", False, TEXT),
        ("score 未训练 · >255 选项拒绝 · 超长报错不截断", False, TEXT),
    ]:
        r_ = pp.add_run(); r_.text = txt
        style_run(r_, 9, bold, col)

    notes(s, "【约 2 分钟】Sieve 两阶段训练与校准。"
             "① 时间线——Stage 1 全参 29.29B 双 seed（约 108 h/seed）→ 0.35/0.35/0.30 与基座混合；"
             "Stage 2 rank-32 LoRA 300 步 → 0.75 强度合并；合并后才做温度校准。"
             "② 损失——CE + 1.0·KL + 0.3·Brier：CE 推高正确项；KL 软目标对齐教师"
             "（多数题正 / 倒序平均，计算题 thinking 分布）；Brier 罚欠自信与过自信。"
             "③ 一条样本数值——学生 0.62/0.27/0.11、教师 0.55/0.35/0.10：CE 1.3093、KL 0.0154、"
             "Brier 0.9294，总损失约 1.6036。"
             "④ 校准——choice T 随选项数变化（n=3 → 9.1063），noul 固定 10.732；ECE 0.123 → 0.030；"
             "温度不改 argmax，准确率不变；是 / 否偏置校正证据太弱，放弃。"
             "数据：Stage 1 1,012,882 条 / 1,307,608 题；Stage 2 96,000 混合集（新数据 14.5% + replay）；"
             "边界：score 未训练、>255 选项拒绝、超长报错不截断。")


def _diag_glide(s):
    label_box(s, 0.82, 1.78, 4.3, 0.26, "① 推理教师（只在训练时，Stage 1）", size=9.2, color=NAVY, bold=True)
    dbox(s, 0.82, 2.06, 1.98, 0.42, "先写推理 → q_think", size=9)
    dbox(s, 2.92, 2.06, 1.98, 0.42, "直接作答 → q_direct", size=9)
    b = rect(s, 0.82, 2.58, 4.08, 0.42, fill=AMBER_L, line=None, adj=0.12)
    shape_text(b, [dict(text="κ = max q_direct ≥ 0.8 → 取 q_direct；否则 (q_think+q_direct)/2",
                        size=8.5, bold=True, color=AMBER_T)], margins=0.05)
    dbox(s, 0.82, 3.1, 4.08, 0.34, "学生只看目标分布 q，不看推理文本（推理成本只在训练时付）",
         fill=CARD, size=8.4)
    arrow(s, 4.94, 2.7, 5.3, 2.7)
    label_box(s, 4.9, 2.4, 0.46, 0.26, "蒸馏", size=8, color=MUTED, align=PP_ALIGN.CENTER)
    # 学生侧
    dbox(s, 5.42, 1.82, 7.08, 0.4, "context + question + 选项（255 个单 token 码）+ Answer: (",
         size=8.8, bold=True)
    dbox(s, 5.42, 2.36, 3.1, 0.74, "Qwen3.8-27B 混合骨干", "64 层：16 full-attn 改双向（Ω=0）\n48 层 Gated DeltaNet 保持因果",
         size=9.8, bold=True, sub_size=8.0)
    arrow(s, 8.56, 2.73, 8.82, 2.73)
    dbox(s, 8.88, 2.36, 1.95, 0.74, "255 路读出头", "W∈R^(255×d)，行取自原 LM head\n只对本题 K 个选项 softmax",
         size=9.5, bold=True, sub_size=7.8)
    arrow(s, 10.87, 2.73, 11.13, 2.73)
    dbox(s, 11.19, 2.36, 1.31, 0.74, "选项概率", "一次前向\n每项一个概率",
         fill=BLUE_L, line=None, color=NAVY, sub_color=NAVY, size=9, bold=True, sub_size=7.6)
    b = rect(s, 5.42, 3.22, 3.1, 0.36, fill=BLUE_L, line=None, adj=0.12)
    shape_text(b, [dict(text="损失 = 0.3·金标 CE + 0.7·KL(q‖学生)", size=8.8, bold=True, color=NAVY)], margins=0.05)
    dbox(s, 8.64, 3.16, 3.86, 0.44, "27B：权重凸组合 + 第 24–35 / 36–47 层各跑两遍（阻尼 η=1/2，免参数）",
         fill=CARD, size=8.2)


def slide_glide(prs):
    s = _model_frame(prs, "GLiDE：把思考搬进训练",
                     "模型结构：Qwen3.8-27B 混合骨干（16 层双向 + 48 层因果）+ 255 路选项读出头")
    _diag_glide(s)
    _model_cards(s, [
        ("定位与出身", [
            ("出品方：", "Fastino Labs（以 GLiNER 起家），论文 arXiv 2611.26509"),
            "家族：0.4B–27B 全部位于同尺寸 Pareto 前沿，蒸馏对小模型也有增益",
            "特点：所有公开方案里数学写得最全的一篇",
        ]),
        ("架构改造", [
            "骨干：Qwen3.8-27B 混合架构，64 层 = 16 full-attention + 48 Gated DeltaNet",
            "掩码：16 层 full-attention 去掉因果掩码改双向（Ω=0），48 层 GDN 保持因果",
            "换头：255 路读出头（行从原 LM head 对应 token 初始化），只在本题 K 个选项上 softmax",
        ]),
        ("训练与成绩", [
            "教师：先写推理得 q_think、直答得 q_direct；κ≥0.8 取直答，否则两者平均",
            "损失：0.3×金标 CE + 0.7×KL；Stage 3 五轮短训递归权重平均；不做事后温度拟合",
            "成绩：=2 · Full 73.37，ECE 2.1%，中位延迟 122 ms",
        ]),
    ])
    bottom_strip(s, "27B 再加两招：权重凸组合 + 第 24–35 / 36–47 层各跑两遍（阻尼 η=1/2，不加参数）。",
                 y=6.02, h=0.62, size=12.5)
    notes(s, "【约 1.5 分钟】GLiDE，=2，Fastino Labs 的论文，数学写得最全。核心思路是把思考搬进训练：推理教师先写推理再给分布，"
             "学生只看分布；损失 0.3 金标 CE 加 0.7 KL，所以校准直接来自训练目标，不做事后温度拟合。"
             "架构上把 16 层 full-attention 改双向，换 255 路读出头。27B 再加权重凸组合和免参数的循环深度。")


def _diag_karpo(s):
    dbox(s, 0.82, 1.82, 3.85, 0.44, "共享块：system + 问题清单 + state",
         fill=BLUE_L, line=None, color=NAVY, size=9, bold=True)
    dbox(s, 4.79, 1.82, 2.55, 0.44, "分支 1：Q + 选项码 + Answer: (", size=8.5)
    dbox(s, 7.44, 1.82, 2.55, 0.44, "分支 2：Q + 选项码 + Answer: (", size=8.5)
    label_box(s, 10.09, 1.84, 2.41, 0.4, "位置 id 在共享块末尾重启", size=8.2, color=MUTED)
    dbox(s, 0.82, 2.46, 2.8, 0.68, "Gemma 4 31B", "10 global + 50 滑窗因果",
         main2="多模态 · 60 层", size=10, bold=True, sub_size=7.8)
    arrow(s, 3.66, 2.8, 3.88, 2.8)
    b = rect(s, 3.94, 2.36, 4.1, 0.42, fill=BLUE_L, line=None, adj=0.12)
    shape_text(b, [dict(text="global 10 层：共享块双向；分支读共享块 + 自己；分支互不可见",
                        size=8.3, bold=True, color=NAVY)], margins=0.05)
    dbox(s, 3.94, 2.84, 4.1, 0.34, "滑窗 50 层：保持因果，窗口 1,024 token", size=8.5)
    arrow(s, 8.08, 2.8, 8.3, 2.8)
    dbox(s, 8.36, 2.46, 2.55, 0.72, "读出头（float32）", "255 个选项码，行取自 LM head\nz = W·h → softmax(/T) 只在本题选项",
         size=9.5, bold=True, sub_size=7.7)
    arrow(s, 10.95, 2.8, 11.17, 2.8)
    dbox(s, 11.23, 2.46, 1.27, 0.72, "选项概率", "softcap 30\n置信度封顶",
         fill=BLUE_L, line=None, color=NAVY, sub_color=NAVY, size=8.6, bold=True, sub_size=7.4)
    hnote(s, 3.38, "训练：RLCD（严格适当评分规则奖励 + 校准损失 + 分歧软标签 + 按题型温度）"
                   "｜RSI 循环：训练候选 → 打分 → 融合 5 个 checkpoint → 领先才替换", size=8.8, h=0.32)


def slide_karpo(prs):
    s = _model_frame(prs, "Karpo：FlexDM + Sieve + RLCD 集大成",
                     "模型结构：共享块 + 隔离分支 + 双向 global 层，255 个单 token 选项码 + 读出头")
    _diag_karpo(s)
    _model_cards(s, [
        ("定位与出身", [
            ("出品方：", "Karpo Research（MachinePulse），基座 Gemma 4 31B、多模态"),
            ("规模：", "另有 0.8B–12B 共 5 个尺寸开源；2026-11-16 起转 Apache-2.0"),
            "成绩：=2 · Full 73.86，Top-1 ECE 0.023，JevBench Calibration 94.1",
        ]),
        ("架构设计", [
            "排布：问题清单前置（学 FlexDM）+ 共享块 + 分支 + 双向 global 层（学 Sieve）",
            "读出：255 个单 token 选项码 + 读出标记，读出头 float32、行从 LM head 初始化",
            "细节：位置 id 在共享块末尾重启；softcap 30 给置信度封顶",
        ]),
        ("训练与成绩", [
            "RLCD：严格适当评分规则做奖励 + 校准损失 + 分歧样本保留软目标 + 按题型温度",
            "RSI 循环：训练候选 → 打分 → 融合 5 个 checkpoint → 领先才替换",
            "Model Fusion：3 个全参 + 2 个 LoRA（fold 后）权重平均，推理成本仍是 1×",
        ]),
    ])
    bottom_strip(s, "=2 · Full 73.86：集大成者——FlexDM 的排布 + Sieve 的注意力 + RLCD + RSI + Model Fusion。",
                 y=6.02, h=0.62, size=12.5)
    notes(s, "【约 1.5 分钟】最后 Karpo，=2，Full 73.86。把它放在最后是因为它集大成：问题清单前置学 FlexDM，"
             "共享块 + 分支 + 双向 global 层学 Sieve。训练也讲得最全：RLCD 把“选得对”和“说得准”拆成两个目标，"
             "再用 RSI 循环多轮自我改进，每轮把 5 个 checkpoint 权重平均，只有领先当前模型才替换。")


def slide_selection(prs):
    s = new_slide(prs, "选型速查：你的情况 → 建议", "Part 2 · 开源生态")
    rows = [
        ["你的情况", "建议"],
        ["想最快用上，不想管运维", "官方 Jev；生产环境钉住版本号（jev-1.16.0 或 jev-1.14.0）"],
        ["数据不能出内网，想要接近 Jev 的质量", "Clef（27B）或 Kev-27B，需 80 GB 显存；显存有限选 Clef-flash（9B）或 Kev-9B"],
        ["一张消费级显卡，或者 Mac", "Kev-4B（官方推荐的起点），或 Lev（4B）"],
        ["延迟极度敏感，可以牺牲一些质量", "Laya（421M，p50 约 32.8 ms）"],
        ["要在自己的数据上微调", "Kev（训练代码全开），或 Clef（Cloudflare 的 RL 微调服务）"],
        ["想研究训练方法、从头训练", "Kev（完整训练代码与冻结评测集）、Laya（RLCD 风格训练脚本）"],
        ["想复刻 Jev 的行为", "JEV-9B（蒸馏自 Jev 1.13）"],
    ]
    table(s, ML, TOP, CW, [4.6, 7.533], rows, row_h=0.43, size=12)
    label_box(s, ML, TOP + 8 * 0.43 + 0.12, CW, 0.32, "上线前，在自己的数据上验证：", size=13, color=NAVY, bold=True)
    checks = [("校准", "Brier、ECE 一起看"), ("选项顺序敏感性", "打乱选项再问一遍"),
              ("问题隔离", "合并问与分开问是否一致"), ("过度自信", "长文档、“不可知”问题"), ("总成本", "GPU、运维、延迟")]
    bw, bgap = 2.27, 0.19
    for i, (t, d) in enumerate(checks):
        bx = ML + i * (bw + bgap)
        b = rect(s, bx, 5.3, bw, 0.72, fill=AMBER_L, line=None)
        shape_text(b, [dict(text="✓ " + t, size=12, bold=True, color=AMBER_T),
                       dict(text=d, size=10.5, bold=False, color=TEXT)])
    bottom_strip(s, "数据质量 > 数量：Nimble 只用 2,676 条“只差一个关键事实”的对比对做到 =5（70.03）。",
                 y=6.28, h=0.5, size=11.5, fill=CARD, color=TEXT, bold=False)
    notes(s, "【约 1.5 分钟】这张表建议拍照。按情况查：最快用上选官方；不出内网选 Clef 或 Kev-27B；消费级显卡或 Mac 选 Kev-4B；要微调选 Kev。"
             "下面五个格子是上线前一定要在自己数据上验证的事项。")


def slide_summary(prs):
    s = new_slide(prs, "总结与下一步", "总结",
                  "参考：官方文档 docs.typesafe.ai · 榜单 Jev Decision Index")
    label_box(s, ML, TOP, 6.0, 0.34, "三句话回顾", size=16, color=NAVY, bold=True)
    rows = [
        ["", "要点"],
        ["是什么", "不生成文本的判别式模型，返回类型化答案 + 校准概率；答案空间有界才适用"],
        ["怎么用", "代码优先、原子问题；用置信度决定执行、确认还是转人工"],
        ["生态", "Jev 闭源，但社区有 17 个开源方案；看榜看 Decision Index 的 Full"],
    ]
    table(s, ML, TOP + 0.4, 6.0, [1.3, 4.7], rows, row_h=0.68, size=12)
    x = ML + 6.0 + 0.23
    w = SW - MR - x
    label_box(s, x, TOP, w, 0.34, "行动建议", size=16, color=NAVY, bold=True)
    rows = [
        ["你想", "从哪开始"],
        ["微调自己的模型", "Kev（Kev-4B 一次约 1 美元）"],
        ["蒸馏 Jev", "JEV-9B（单张 B200 约 3 小时）"],
        ["研究 RLCD", "Laya 的 rlcd_loss（2×T4 就能训）"],
        ["直接替换 API", "Clef（改 base_url 即可）"],
    ]
    table(s, x, TOP + 0.4, w, [1.9, w - 1.9], rows, row_h=0.51, size=12)
    tb, tf = textbox(s, ML, 5.15, CW, 0.8)
    para(tf, "谢谢 · Q & A", 30, True, NAVY, align=PP_ALIGN.CENTER, first=True, space_after=0)
    notes(s, "【约 1 分钟 + Q&A】左边三句话收尾，右边是行动建议：想动手的从 Kev 开始。")


# ================================================================== 主流程
def build():
    prs = Presentation()
    prs.slide_width = Inches(SW)
    prs.slide_height = Inches(SH)
    slide_cover(prs)
    slide_toc(prs)
    section_page(prs, "01", "它是什么、怎么用", "从定义、原语到设计原则，再到与 LLM 的分工配合", BLUE,
                 [("LLM 做判断，成本很高", "04"), ("Jev 是什么", "05"),
                  ("三种原语 + 完整例子", "06"), ("适用边界：适合与不适合", "07"),
                  ("五条设计原则与一个工单案例", "08"),
                  ("System One + System Two：与 LLM 配合", "09")],
                 "【约 15 秒】第一部分把“是什么”和“怎么用”放在一起：为什么需要 Jev、它是什么、三种原语和一个完整例子、"
                 "适用边界、五条设计原则与一个案例，最后是 System One + System Two 的分工配合。")
    for fn in (slide_pain, slide_define, slide_primitives_example, slide_scenarios,
               slide_disciplines, slide_s1s2):
        fn(prs)
    section_page(prs, "02", "开源生态", "Jev 闭源，但社区三个月给出了 17 个开源方案", PURPLE,
                 [("全景：四条路线与传承关系", "11"), ("JEV-9B（=32）", "12"), ("Clef（=19）", "13"),
                  ("Kev（=15）", "14"), ("FlexDM（上）", "15"), ("FlexDM-LoRA（下）", "16"),
                  ("Sieve（上）：样本与注意力", "17"), ("Sieve（下）：训练与校准", "18"),
                  ("GLiDE（=2）", "19"), ("Karpo（=2）", "20"), ("选型速查", "21")],
                 "【约 15 秒】第二部分看开源生态：先看全景和榜单怎么读，再按成绩从低到高逐个拆 7 个模型的结构，最后给一张选型表。")
    for fn in (slide_eco_overview, slide_jev9b, slide_clef, slide_kev, slide_flexdm,
               slide_flexdm_lora, slide_sieve, slide_sieve_train, slide_glide,
               slide_karpo, slide_selection):
        fn(prs)
    slide_summary(prs)
    for idx, s_ in enumerate(prs.slides, 1):
        if idx in HIDDEN_PAGES:
            hide_slide(s_)
    assert len(prs.slides) == TOTAL, len(prs.slides)
    prs.save(OUT)
    return OUT


def check(path):
    """粗略估算每个文本框所需高度，标出可能溢出的形状。"""
    prs = Presentation(path)
    warns = 0
    for si, slide in enumerate(prs.slides, 1):
        for shp in slide.shapes:
            tfs = []
            if shp.has_text_frame and shp.text_frame.text.strip():
                tfs.append((shp.text_frame, shp.width / 914400, shp.height / 914400, shp.name))
            if shp.has_table:
                t = shp.table
                for r in range(len(t.rows)):
                    for c in range(len(t.columns)):
                        cell = t.cell(r, c)
                        if cell.text_frame.text.strip():
                            tfs.append((cell.text_frame, t.columns[c].width / 914400, t.rows[r].height / 914400, f"table r{r}c{c}"))
            for tf, w, h, name in tfs:
                need = 0.0
                for p in tf.paragraphs:
                    text = "".join(r.text for r in p.runs)
                    size = max([r.font.size.pt for r in p.runs if r.font.size] or [12])
                    em = size / 72
                    w_em = sum(1.0 if ord(ch) > 0x2E7F else 0.55 for ch in text)
                    avail = max(w - 0.16, 0.1) / em
                    ls = p.line_spacing
                    if ls is None:                      # 未设行距：按中文字体的自然行高估
                        lh_in = em * 1.4
                    elif isinstance(ls, float):         # 倍数行距：同样按中文字体估
                        lh_in = em * 1.4 * ls
                    else:                               # 固定行距：精确值
                        lh_in = ls.pt / 72
                    lines = max(1, math.ceil(w_em / avail)) if (text and tf.word_wrap is not False) else 1
                    need += lines * lh_in + ((p.space_after.pt if p.space_after else 0) + (p.space_before.pt if p.space_before else 0)) / 72
                if need > h + 0.06:
                    warns += 1
                    print(f"  [溢出?] 第{si}页 {name}: 需≈{need:.2f}in / 框高{h:.2f}in  «{tf.text[:30]}…»")
    print(f"检查完成：{len(prs.slides)} 页，{warns} 处可能溢出")


if __name__ == "__main__":
    out = build()
    print(f"已生成：{out}（{out.stat().st_size / 1024:.0f} KB）")
    check(out)
