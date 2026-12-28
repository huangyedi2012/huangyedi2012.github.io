#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
把生成的 PPTX 近似渲染成 HTML（每页一个文件），供无 Office 环境时预览排版。
用法：python3 preview_html.py [输出目录]        默认输出到系统临时目录
说明：只是近似渲染（字体度量与 PowerPoint 不完全一致），用来检查排版，不代替最终效果。
"""
import base64
import html
import sys
import tempfile
from pathlib import Path

from pptx import Presentation
from pptx.enum.dml import MSO_FILL
from pptx.enum.shapes import MSO_SHAPE_TYPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.shapes.connector import Connector

HERE = Path(__file__).resolve().parent
SRC = HERE / "Jev模型介绍.pptx"
PX = 96 / 914400  # EMU → px（96dpi）
FONT = "Arial, 'PingFang SC', 'Hiragino Sans GB', 'Microsoft YaHei', sans-serif"
FONT_CODE = "Consolas, Menlo, monospace"


def v(length):
    return (length or 0) * PX


def rgb(color_obj, default=None):
    try:
        s = str(color_obj)
        return f"#{s}" if len(s) == 6 else default
    except Exception:
        return default


def align_css(a):
    return {PP_ALIGN.LEFT: "left", PP_ALIGN.CENTER: "center", PP_ALIGN.RIGHT: "right",
            PP_ALIGN.JUSTIFY: "justify"}.get(a, "left")


def anchor_css(a):
    return {MSO_ANCHOR.TOP: "flex-start", MSO_ANCHOR.MIDDLE: "center",
            MSO_ANCHOR.BOTTOM: "flex-end"}.get(a, "flex-start")


def paragraphs_html(tf):
    out = []
    for p in tf.paragraphs:
        ls = p.line_spacing
        lh = f"{ls:.3f}" if isinstance(ls, float) else (f"{v(ls):.1f}px" if ls else "normal")
        sa = v(p.space_after) if p.space_after else 0
        sb = v(p.space_before) if p.space_before else 0
        pPr = p._p.pPr
        bullet = pPr is not None and pPr.find(qn("a:buChar")) is not None
        marL = int(pPr.get("marL", 0)) if pPr is not None else 0
        style = f"margin:{sb:.1f}px 0 {sa:.1f}px 0;text-align:{align_css(p.alignment)};line-height:{lh};"
        if bullet:
            style += f"display:list-item;list-style:disc outside;padding-left:{v(marL):.1f}px;"
        else:
            style += "padding:0;"
        runs = []
        for r in p.runs:
            f = r.font
            size = f.size.pt if f.size else 12
            weight = "bold" if f.bold else "normal"
            try:
                col = rgb(f.color.rgb)
            except Exception:
                col = None
            family = FONT_CODE if (f.name or "").startswith("Consolas") else FONT
            style_r = f"font-size:{size}pt;font-weight:{weight};font-family:{family};"
            if col:
                style_r += f"color:{col};"
            if f.italic:
                style_r += "font-style:italic;"
            runs.append(f'<span style="{style_r}">{html.escape(r.text)}</span>')
        out.append(f'<p style="{style}">{"".join(runs) or "&nbsp;"}</p>')
    return "".join(out)


def text_block(shp, bg=None, border=None, radius=0):
    tf = shp.text_frame
    wrap = tf.word_wrap
    pad = (f"{v(tf.margin_top):.1f}px {v(tf.margin_right):.1f}px "
           f"{v(tf.margin_bottom):.1f}px {v(tf.margin_left):.1f}px")
    style = (f"position:absolute;left:{v(shp.left):.1f}px;top:{v(shp.top):.1f}px;"
             f"width:{v(shp.width):.1f}px;height:{v(shp.height):.1f}px;box-sizing:border-box;"
             f"display:flex;align-items:{anchor_css(tf.vertical_anchor)};")
    if bg:
        style += f"background:{bg};"
    if border:
        style += f"border:{border};"
    if radius:
        style += f"border-radius:{radius:.1f}px;"
    inner = f"width:100%;padding:{pad};{'white-space:pre;' if wrap is False else ''}"
    return f'<div style="{style}"><div style="{inner}">{paragraphs_html(tf)}</div></div>'


def shape_html(shp):
    prst = shp._element.spPr.prstGeom.prst if shp._element.spPr.prstGeom is not None else "rect"
    bg = border = None
    radius = 0
    try:
        if shp.fill.type == MSO_FILL.SOLID:
            bg = rgb(shp.fill.fore_color.rgb)
    except Exception:
        pass
    try:
        if shp.line.fill.type == MSO_FILL.SOLID:
            border = f"{shp.line.width.pt * 96 / 72:.1f}px solid {rgb(shp.line.color.rgb)}"
    except Exception:
        pass
    if prst == "roundRect":
        try:
            radius = shp.adjustments[0] * min(v(shp.width), v(shp.height))
        except Exception:
            radius = 8
    elif prst == "ellipse":
        radius = "50%"
    has_text = shp.has_text_frame and shp.text_frame.text.strip()
    if has_text:
        return text_block(shp, bg, border, radius)
    style = (f"position:absolute;left:{v(shp.left):.1f}px;top:{v(shp.top):.1f}px;"
             f"width:{v(shp.width):.1f}px;height:{v(shp.height):.1f}px;box-sizing:border-box;")
    if bg:
        style += f"background:{bg};"
    if border:
        style += f"border:{border};"
    style += f"border-radius:{radius if isinstance(radius, str) else f'{radius:.1f}px'};"
    return f'<div style="{style}"></div>'


def table_html(shp):
    t = shp.table
    cw = [v(c.width) for c in t.columns]
    style = (f"position:absolute;left:{v(shp.left):.1f}px;top:{v(shp.top):.1f}px;"
             "border-collapse:collapse;table-layout:fixed;font-family:" + FONT.replace('"', "'") + ";")
    out = [f'<table style="{style}">']
    for ri, row in enumerate(t.rows):
        out.append(f'<tr style="height:{v(row.height):.1f}px">')
        for ci, cell in enumerate(row.cells):
            tf = cell.text_frame
            bg = None
            try:
                if cell.fill.type == MSO_FILL.SOLID:
                    bg = rgb(cell.fill.fore_color.rgb)
            except Exception:
                pass
            pad = (f"{v(cell.margin_top):.1f}px {v(cell.margin_right):.1f}px "
                   f"{v(cell.margin_bottom):.1f}px {v(cell.margin_left):.1f}px")
            cs = (f"width:{cw[ci]:.1f}px;background:{bg or '#fff'};padding:{pad};"
                  f"vertical-align:{anchor_css(cell.vertical_anchor)};border:1px solid #fff;box-sizing:border-box;")
            out.append(f'<td style="{cs}">{paragraphs_html(tf)}</td>')
        out.append("</tr>")
    out.append("</table>")
    return "".join(out)


def main():
    out_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(tempfile.gettempdir()) / "jev-ppt-preview"
    out_dir.mkdir(parents=True, exist_ok=True)
    prs = Presentation(SRC)
    files = []
    for i, slide in enumerate(prs.slides, 1):
        parts, svg = [], []
        for shp in slide.shapes:
            if isinstance(shp, Connector):
                try:
                    x1, y1, x2, y2 = v(shp.begin_x), v(shp.begin_y), v(shp.end_x), v(shp.end_y)
                except Exception:
                    x1, y1, x2, y2 = v(shp.left), v(shp.top), v(shp.left + shp.width), v(shp.top + shp.height)
                w = shp.line.width.pt * 96 / 72 if shp.line.width else 1
                svg.append(f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" '
                           f'stroke="{rgb(shp.line.color.rgb, "#1F6FEB")}" stroke-width="{w:.1f}" marker-end="url(#arr)"/>')
            elif shp.shape_type == MSO_SHAPE_TYPE.PICTURE:
                b64 = base64.b64encode(shp.image.blob).decode()
                style = (f"position:absolute;left:{v(shp.left):.1f}px;top:{v(shp.top):.1f}px;"
                         f"width:{v(shp.width):.1f}px;height:{v(shp.height):.1f}px;")
                parts.append(f'<img src="data:image/{shp.image.ext};base64,{b64}" style="{style}">')
            elif shp.has_table:
                parts.append(table_html(shp))
            elif shp.has_text_frame:
                parts.append(shape_html(shp))
        overlay = (f'<svg style="position:absolute;left:0;top:0;width:100%;height:100%;pointer-events:none">'
                   f'<defs><marker id="arr" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto">'
                   f'<path d="M0,0 L8,4 L0,8 z" fill="#1F6FEB"/></marker></defs>{"".join(svg)}</svg>') if svg else ""
        doc = ('<!doctype html><html><head><meta charset="utf-8"><style>body{margin:0;background:#888}'
               '.slide{position:relative;width:1280px;height:720px;overflow:hidden;background:#fff;'
               'font-family:' + FONT + ';color:#1F2328}p::marker{color:#1F6FEB}</style></head><body>'
               f'<div class="slide">{"".join(parts)}{overlay}</div></body></html>')
        f = out_dir / f"slide-{i:02d}.html"
        f.write_text(doc, encoding="utf-8")
        files.append(f)
    print(out_dir)
    return files


if __name__ == "__main__":
    main()
