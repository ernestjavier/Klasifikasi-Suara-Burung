"""Helper kecil untuk mengedit word/document.xml secara langsung (lxml).

Gaya mengikuti laporan: Times New Roman, isi 12 pt, tabel 10 pt, header tabel berlatar DAEEF3.
Markup sederhana di teks: **tebal**, _miring_.
"""
from __future__ import annotations

import copy
import re

from lxml import etree

NS = {
    "w": "http://schemas.openxmlformats.org/wordprocessingml/2006/main",
    "r": "http://schemas.openxmlformats.org/officeDocument/2006/relationships",
    "wp": "http://schemas.openxmlformats.org/drawingml/2006/wordprocessingDrawing",
    "a": "http://schemas.openxmlformats.org/drawingml/2006/main",
    "pic": "http://schemas.openxmlformats.org/drawingml/2006/picture",
}
W = "{%s}" % NS["w"]


def q(tag: str) -> str:
    p, t = tag.split(":")
    return "{%s}%s" % (NS[p], t)


def text_of(p) -> str:
    return "".join(x.text or "" for x in p.iter(W + "t"))


class Doc:
    def __init__(self, xml_bytes: bytes):
        self.root = etree.fromstring(xml_bytes)
        self.body = self.root.find(W + "body")

    def tostring(self) -> bytes:
        return etree.tostring(self.root, xml_declaration=True, encoding="UTF-8", standalone=True)

    # ---------- pencarian ----------
    def paras(self, pattern: str):
        rx = re.compile(pattern)
        return [p for p in self.root.iter(W + "p") if rx.search(text_of(p))]

    def para(self, pattern: str):
        ps = self.paras(pattern)
        # paragraf di dalam tabel bersarang bisa muncul sekali saja; ambil yang terdalam unik
        if len(ps) != 1:
            raise ValueError(f"pola {pattern!r} cocok {len(ps)} paragraf")
        return ps[0]

    def table_after(self, caption_pattern: str):
        p = self.para(caption_pattern)
        n = p.getnext()
        while n is not None and n.tag != W + "tbl":
            n = n.getnext()
        if n is None:
            raise ValueError("tabel tidak ditemukan setelah " + caption_pattern)
        return n


# ---------- pembuatan run/paragraf ----------
def _rpr(size=24, bold=False, italic=False, highlight=None):
    rpr = etree.SubElement(etree.Element(W + "r"), W + "rPr")
    f = etree.SubElement(rpr, W + "rFonts")
    f.set(W + "ascii", "Times New Roman")
    f.set(W + "hAnsi", "Times New Roman")
    if bold:
        etree.SubElement(rpr, W + "b")
    if italic:
        etree.SubElement(rpr, W + "i")
    if highlight:
        etree.SubElement(rpr, W + "highlight").set(W + "val", highlight)
    etree.SubElement(rpr, W + "sz").set(W + "val", str(size))
    return rpr


def runs(text: str, size=24, bold=False, highlight=None):
    """Pecah teks dengan markup **tebal** dan _miring_ menjadi daftar w:r."""
    out = []
    for tok in re.split(r"(\*\*[^*]+\*\*|(?<![\w])_[^_]+_(?![\w]))", text):
        if not tok:
            continue
        b, i, t = bold, False, tok
        if tok.startswith("**") and tok.endswith("**"):
            b, t = True, tok[2:-2]
        elif tok.startswith("_") and tok.endswith("_") and len(tok) > 2:
            i, t = True, tok[1:-1]
        r = etree.Element(W + "r")
        r.append(_rpr(size, b, i, highlight))
        te = etree.SubElement(r, W + "t")
        te.text = t
        te.set("{http://www.w3.org/XML/1998/namespace}space", "preserve")
        out.append(r)
    return out


def set_text(p, text: str, size=None, bold=None, highlight=None):
    """Ganti seluruh isi teks paragraf; pPr dipertahankan, ukuran huruf ikut run pertama."""
    first = p.find(f".//{W}r/{W}rPr")
    if size is None:
        sz = first.find(W + "sz") if first is not None else None
        size = int(sz.get(W + "val")) if sz is not None else 24
    if bold is None:
        bold = first is not None and first.find(W + "b") is not None and first.find(W + "b").get(W + "val") not in ("0", "false")
    for child in list(p):
        if child.tag != W + "pPr":
            p.remove(child)
    for r in runs(text, size, bold, highlight):
        p.append(r)
    return p


def new_para_like(template, text: str, **kw):
    p = copy.deepcopy(template)
    for child in list(p):
        if child.tag != W + "pPr":
            p.remove(child)
    # buang atribut paraId agar tidak duplikat
    for k in list(p.attrib):
        if "paraId" in k or "textId" in k:
            del p.attrib[k]
    set_text(p, text, **kw) if text is not None else None
    return p


def insert_after(anchor, *elems):
    cur = anchor
    for e in elems:
        cur.addnext(e)
        cur = e
    return cur


def para(text: str, align="both", size=24, before=0, after=120, indent_left=None, hanging=None, keep_next=False, bold=False):
    p = etree.Element(W + "p")
    ppr = etree.SubElement(p, W + "pPr")
    if keep_next:
        etree.SubElement(ppr, W + "keepNext")
    sp = etree.SubElement(ppr, W + "spacing")
    if before:
        sp.set(W + "before", str(before))
    sp.set(W + "after", str(after))
    if indent_left is not None:
        ind = etree.SubElement(ppr, W + "ind")
        ind.set(W + "left", str(indent_left))
        if hanging:
            ind.set(W + "hanging", str(hanging))
    etree.SubElement(ppr, W + "jc").set(W + "val", align)
    for r in runs(text, size, bold):
        p.append(r)
    return p


def caption(text: str):
    return para(text, align="center", before=120, after=60, keep_next=True)


# ---------- tabel ----------
def table(headers, rows, widths, align=None, size=20, bold_first_col=False):
    tbl = etree.Element(W + "tbl")
    tp = etree.SubElement(tbl, W + "tblPr")
    etree.SubElement(tp, W + "tblW").set(W + "w", str(sum(widths)))
    tp.find(W + "tblW").set(W + "type", "dxa")
    etree.SubElement(tp, W + "jc").set(W + "val", "center")
    bd = etree.SubElement(tp, W + "tblBorders")
    for side in ("top", "left", "bottom", "right", "insideH", "insideV"):
        e = etree.SubElement(bd, W + side)
        e.set(W + "val", "single"); e.set(W + "sz", "4"); e.set(W + "space", "0"); e.set(W + "color", "808080")
    etree.SubElement(tp, W + "tblLayout").set(W + "type", "fixed")
    cm = etree.SubElement(tp, W + "tblCellMar")
    for side in ("left", "right"):
        e = etree.SubElement(cm, W + side); e.set(W + "w", "80"); e.set(W + "type", "dxa")
    grid = etree.SubElement(tbl, W + "tblGrid")
    for w in widths:
        etree.SubElement(grid, W + "gridCol").set(W + "w", str(w))
    align = align or ["center"] * len(widths)

    def row(cells, header=False):
        tr = etree.SubElement(tbl, W + "tr")
        trp = etree.SubElement(tr, W + "trPr")
        if header:
            etree.SubElement(trp, W + "tblHeader")
        else:
            etree.SubElement(trp, W + "cantSplit")
        etree.SubElement(trp, W + "jc").set(W + "val", "center")
        for k, (c, w) in enumerate(zip(cells, widths)):
            tc = etree.SubElement(tr, W + "tc")
            tcp = etree.SubElement(tc, W + "tcPr")
            e = etree.SubElement(tcp, W + "tcW"); e.set(W + "w", str(w)); e.set(W + "type", "dxa")
            if header:
                s = etree.SubElement(tcp, W + "shd"); s.set(W + "val", "clear"); s.set(W + "color", "auto"); s.set(W + "fill", "DAEEF3")
            etree.SubElement(tcp, W + "vAlign").set(W + "val", "center")
            for line in str(c).split("\n"):
                p = etree.SubElement(tc, W + "p")
                ppr = etree.SubElement(p, W + "pPr")
                sp = etree.SubElement(ppr, W + "spacing"); sp.set(W + "before", "40"); sp.set(W + "after", "40")
                etree.SubElement(ppr, W + "jc").set(W + "val", "center" if header else align[k])
                for r in runs(line, size, header or (bold_first_col and k == 0)):
                    p.append(r)
        return tr

    row(headers, header=True)
    for r in rows:
        row(r)
    return tbl


# ---------- gambar ----------
_DOCPR = [5000]


def figure_para(rid: str, cx: int, cy: int, name: str, caption_text: str | None = None):
    """Paragraf berisi gambar inline (EMU) dan, opsional, keterangan di bawahnya (dalam paragraf yang sama)."""
    _DOCPR[0] += 1
    xml = f'''<w:p xmlns:w="{NS['w']}" xmlns:r="{NS['r']}" xmlns:wp="{NS['wp']}" xmlns:a="{NS['a']}" xmlns:pic="{NS['pic']}">
<w:pPr><w:keepNext/><w:keepLines/><w:spacing w:before="120"/><w:jc w:val="center"/></w:pPr>
<w:r><w:rPr><w:noProof/></w:rPr><w:drawing><wp:inline distT="0" distB="0" distL="0" distR="0">
<wp:extent cx="{cx}" cy="{cy}"/><wp:effectExtent l="0" t="0" r="0" b="0"/>
<wp:docPr id="{_DOCPR[0]}" name="{name}"/><wp:cNvGraphicFramePr/>
<a:graphic><a:graphicData uri="http://schemas.openxmlformats.org/drawingml/2006/picture"><pic:pic>
<pic:nvPicPr><pic:cNvPr id="0" name="{name}"/><pic:cNvPicPr/></pic:nvPicPr>
<pic:blipFill><a:blip r:embed="{rid}"/><a:stretch><a:fillRect/></a:stretch></pic:blipFill>
<pic:spPr><a:xfrm><a:off x="0" y="0"/><a:ext cx="{cx}" cy="{cy}"/></a:xfrm><a:prstGeom prst="rect"><a:avLst/></a:prstGeom></pic:spPr>
</pic:pic></a:graphicData></a:graphic></wp:inline></w:drawing></w:r></w:p>'''
    p = etree.fromstring(xml)
    if caption_text:
        etree.SubElement(p, W + "r").append(etree.Element(W + "br"))
        for r in runs(caption_text, 24):
            p.append(r)
    return p


def set_extent(p, cx: int, cy: int):
    for e in p.iter(q("wp:extent")):
        e.set("cx", str(cx)); e.set("cy", str(cy))
    for e in p.iter(q("a:ext")):
        e.set("cx", str(cx)); e.set("cy", str(cy))


def remove_highlight_and_yellow(root):
    n = 0
    for h in list(root.iter(W + "highlight")):
        h.getparent().remove(h); n += 1
    for s in list(root.iter(W + "shd")):
        if (s.get(W + "fill") or "").upper() == "FFFF00":
            s.getparent().remove(s); n += 1
    return n
