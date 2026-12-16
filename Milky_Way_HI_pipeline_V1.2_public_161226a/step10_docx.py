# Milky Way HI analysis (LRO-H1 / Ptarmigan Array) - V1.2_121226 - Andrew Thornett, with the assistance of Claude AI (Anthropic)
"""Step 10: Word (.docx) version of the report.

Converts report/index.html (built by step8_report.py) into report/Milky_Way_HI_report_<version>_<DDMMYY>.docx,
with the same text, tables and figures (from report/img/).
Usage: python step10_docx.py
"""
import os
import re
from html import unescape
from html.parser import HTMLParser

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

HERE = os.path.dirname(os.path.abspath(__file__))
REPORT = os.path.join(HERE, "report")
SRC = os.path.join(REPORT, "index.html")
from version import tag as _vtag
OUT = os.path.join(REPORT, f"Milky_Way_HI_report_{_vtag()}.docx")   # version + date (DDMMYY) at the end

ACCENT = RGBColor(0x1F, 0x3A, 0x5F)
GREY = RGBColor(0x55, 0x55, 0x55)
TEXT_W_CM = 17.0  # A4 with 2 cm margins


def shade(cell, hex_fill):
    tcPr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), hex_fill)
    tcPr.append(shd)


def bottom_border(par, color="1F3A5F", size=8):
    pPr = par._p.get_or_add_pPr()
    bdr = OxmlElement("w:pBdr")
    b = OxmlElement("w:bottom")
    for k, v in (("val", "single"), ("sz", str(size)), ("space", "4"), ("color", color)):
        b.set(qn("w:" + k), v)
    bdr.append(b)
    pPr.append(bdr)


def setup(doc):
    sec = doc.sections[0]
    sec.page_width, sec.page_height = Cm(21.0), Cm(29.7)
    for side in ("left_margin", "right_margin", "top_margin", "bottom_margin"):
        setattr(sec, side, Cm(2.0))
    st = doc.styles
    normal = st["Normal"]
    normal.font.name = "Calibri"
    normal.font.size = Pt(11)
    normal.element.rPr.rFonts.set(qn("w:eastAsia"), "Calibri")
    normal.paragraph_format.space_after = Pt(6)
    normal.paragraph_format.line_spacing = 1.12
    for name, size, before in (("Title", 22, 0), ("Heading 1", 16, 18), ("Heading 2", 13, 12)):
        s = st[name]
        s.font.name = "Calibri"
        s.font.size = Pt(size)
        s.font.bold = True
        s.font.color.rgb = ACCENT
        s.paragraph_format.space_before = Pt(before)
        s.paragraph_format.space_after = Pt(6)
        s.paragraph_format.keep_with_next = True
    # footer page numbers
    fp = sec.footer.paragraphs[0]
    fp.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = fp.add_run()
    for tag, txt in (("begin", None), (None, "PAGE"), ("end", None)):
        if tag:
            e = OxmlElement("w:fldChar"); e.set(qn("w:fldCharType"), tag)
        else:
            e = OxmlElement("w:instrText"); e.set(qn("xml:space"), "preserve"); e.text = txt
        r._r.append(e)
    r.font.size = Pt(9); r.font.color.rgb = GREY


# ---------------------------------------------------------------- HTML → DOCX
class Builder(HTMLParser):
    INLINE = {"b": "bold", "strong": "bold", "i": "italic", "em": "italic",
              "sub": "sub", "sup": "sup", "code": "code"}

    def __init__(self, doc):
        super().__init__(convert_charrefs=True)
        self.doc = doc
        self.fmt = []           # active inline formats
        self.par = None         # current paragraph
        self.par_kind = None
        self.lists = []         # stack of ["ul"/"ol", counter]
        self.skip = 0           # inside nav/details/style/script
        self.table = None       # dict(rows=[...]) while collecting
        self.cell = None
        self.kpis = None
        self.kpi = None
        self.in_caption = False
        self.fig_no = 0

    # -- paragraph helpers
    def new_par(self, style=None, kind="p"):
        self.par = self.doc.add_paragraph(style=style)
        self.par_kind = kind
        return self.par

    def add_text(self, text):
        if self.skip:
            return
        if self.kpi is not None:
            self.kpi[-1] += text
            return
        if self.cell is not None:
            self.cell.append((text, tuple(self.fmt)))
            return
        if self.par is None:
            if not text.strip():
                return
            self.new_par()
        text = re.sub(r"\s+", " ", text)
        if not self.par.runs:
            text = text.lstrip()
        if not text:
            return
        run = self.par.add_run(text)
        self.style_run(run, self.fmt)
        if self.in_caption:
            run.font.size = Pt(9.5); run.font.color.rgb = GREY
            if "bold" not in self.fmt:
                run.italic = True

    @staticmethod
    def style_run(run, fmt):
        if "bold" in fmt: run.bold = True
        if "italic" in fmt: run.italic = True
        if "sub" in fmt: run.font.subscript = True
        if "sup" in fmt: run.font.superscript = True
        if "code" in fmt: run.font.name = "Consolas"; run.font.size = Pt(10)

    # -- tags
    def handle_starttag(self, tag, attrs):
        a = dict(attrs)
        cls = a.get("class", "") or ""
        if tag in ("nav", "details", "style", "script", "head"):
            self.skip += 1; return
        if self.skip:
            return
        if tag in self.INLINE:
            self.fmt.append(self.INLINE[tag]); return
        if tag == "div" and "figs" in cls:
            self.kpis = []; return
        if tag == "div" and self.kpis is not None:
            self.kpi = ["", ""]; return
        if self.kpi is not None and tag == "span":
            self.kpi.append(""); return
        if tag == "h1":
            self.new_par(None, "h1")
            self.fmt.append("bold")
            self.par.paragraph_format.space_after = Pt(8)
        elif tag == "h2":
            self.new_par("Heading 1", "h2")
        elif tag == "h3":
            self.new_par("Heading 2", "h3")
        elif tag == "p":
            self.new_par(None, "p")
            if "lede" in cls:
                self.par.paragraph_format.space_after = Pt(10)
                self.fmt.append("lede")
            if "cap" in cls:
                self.in_caption = True
            if "note" in cls:
                self.par.paragraph_format.left_indent = Cm(0.6)
                self.fmt.append("italic"); self.par._note = True
        elif tag in ("ul", "ol"):
            start = int(a.get("start", 1))
            self.lists.append([tag, start - 1])
        elif tag == "li":
            kind, _ = self.lists[-1]
            depth = len(self.lists)
            style = ("List Bullet" if kind == "ul" else "List Number") + ("" if depth == 1 else " 2")
            if kind == "ol":
                self.lists[-1][1] += 1
                style = "List Bullet" if depth == 1 else "List Bullet 2"
                self.new_par(None, "li")
                self.par.paragraph_format.left_indent = Cm(0.9 * depth)
                self.par.paragraph_format.first_line_indent = Cm(-0.6)
                self.par.paragraph_format.space_after = Pt(3)
                self.par.add_run(f"{self.lists[-1][1]}.\t")
            else:
                self.new_par(style, "li")
                self.par.paragraph_format.space_after = Pt(3)
        elif tag == "table":
            self.table = {"rows": []}
        elif tag == "tr" and self.table is not None:
            self.table["rows"].append([])
        elif tag in ("td", "th") and self.table is not None:
            self.cell = []
            self.table["rows"][-1].append({"th": tag == "th", "runs": self.cell,
                                           "num": "n" in cls.split()})
        elif tag == "img":
            self.add_image(a.get("src", ""))
        elif tag == "br":
            if self.par is not None:
                self.par.add_run().add_break()

    def handle_endtag(self, tag):
        if tag in ("nav", "details", "style", "script", "head"):
            self.skip = max(0, self.skip - 1); return
        if self.skip:
            return
        if tag in self.INLINE:
            want = self.INLINE[tag]
            for i in range(len(self.fmt) - 1, -1, -1):
                if self.fmt[i] == want:
                    del self.fmt[i]; break
            return
        if self.kpis is not None and tag == "div":
            if self.kpi is not None:
                self.kpis.append((self.kpi[0].strip(), " ".join(x.strip() for x in self.kpi[1:] if x.strip())))
                self.kpi = None
            else:
                self.emit_kpis(); self.kpis = None
            return
        if tag in ("h1", "h2", "h3", "p", "li"):
            if tag == "p":
                for f in ("lede", "italic"):
                    if getattr(self.par, "_note", False) or f == "lede":
                        if f in self.fmt:
                            self.fmt.remove(f)
                self.in_caption = False
            if tag == "h1" and self.par is not None:
                self.fmt.remove("bold")
                for r in self.par.runs:
                    r.font.size = Pt(13); r.font.color.rgb = ACCENT
            self.par = None
        elif tag in ("ul", "ol"):
            if self.lists:
                self.lists.pop()
            self.par = None
        elif tag in ("td", "th"):
            self.cell = None
        elif tag == "table":
            self.emit_table(); self.table = None

    def handle_data(self, data):
        self.add_text(data)

    # -- blocks
    def add_image(self, src):
        path = os.path.join(REPORT, src.replace("/", os.sep))
        if not os.path.exists(path):
            return
        if os.path.basename(path) == "milky_way_disc.png":
            self.landscape_image(path)
            return
        p = self.doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.keep_with_next = True
        p.paragraph_format.space_after = Pt(2)
        try:
            from PIL import Image
            w, h = Image.open(path).size
            width = TEXT_W_CM
            if h / w * width > 21.0:      # keep tall figures on one page
                width = 21.0 * w / h
        except Exception:
            width = TEXT_W_CM
        p.add_run().add_picture(path, width=Cm(width))
        self.par = None

    def landscape_image(self, path):
        from docx.enum.section import WD_ORIENT, WD_SECTION
        sec = self.doc.add_section(WD_SECTION.NEW_PAGE)
        sec.orientation = WD_ORIENT.LANDSCAPE
        sec.page_width, sec.page_height = Cm(29.7), Cm(21.0)
        for side in ("left_margin", "right_margin", "top_margin", "bottom_margin"):
            setattr(sec, side, Cm(1.2))
        p = self.doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.add_run().add_picture(path, width=Cm(27.3))
        sec2 = self.doc.add_section(WD_SECTION.NEW_PAGE)
        sec2.orientation = WD_ORIENT.PORTRAIT
        sec2.page_width, sec2.page_height = Cm(21.0), Cm(29.7)
        for side in ("left_margin", "right_margin", "top_margin", "bottom_margin"):
            setattr(sec2, side, Cm(2.0))
        self.par = None

    def emit_kpis(self):
        n = len(self.kpis)
        if not n:
            return
        t = self.doc.add_table(rows=2, cols=n)
        t.alignment = WD_TABLE_ALIGNMENT.CENTER
        for j, (big, small) in enumerate(self.kpis):
            for i, (txt, size, bold, col) in enumerate(((big, 14, True, ACCENT), (small, 8.5, False, GREY))):
                c = t.cell(i, j)
                c.width = Cm(TEXT_W_CM / n)
                shade(c, "EEF2F7")
                p = c.paragraphs[0]
                p.alignment = WD_ALIGN_PARAGRAPH.CENTER
                p.paragraph_format.space_after = Pt(2)
                r = p.add_run(txt); r.bold = bold; r.font.size = Pt(size); r.font.color.rgb = col
        self.doc.add_paragraph()

    def emit_table(self):
        rows = [r for r in self.table["rows"] if r]
        if not rows:
            return
        ncol = max(len(r) for r in rows)
        t = self.doc.add_table(rows=len(rows), cols=ncol)
        t.style = "Table Grid"
        t.alignment = WD_TABLE_ALIGNMENT.CENTER
        # column widths: proportional to text length, clipped
        lens = [0] * ncol
        for r in rows:
            for j, c in enumerate(r):
                lens[j] = max(lens[j], min(60, sum(len(x) for x, _ in c["runs"])))
        tot = sum(max(l, 6) for l in lens)
        widths = [TEXT_W_CM * max(l, 6) / tot for l in lens]
        for i, r in enumerate(rows):
            for j in range(ncol):
                cell = t.cell(i, j)
                cell.width = Cm(widths[j])
                if j >= len(r):
                    continue
                c = r[j]
                p = cell.paragraphs[0]
                p.paragraph_format.space_after = Pt(0)
                if c["num"]:
                    p.alignment = WD_ALIGN_PARAGRAPH.RIGHT
                text_runs = c["runs"]
                first = True
                for txt, fmt in text_runs:
                    txt = re.sub(r"\s+", " ", txt)
                    if first:
                        txt = txt.lstrip()
                    if not txt:
                        continue
                    first = False
                    run = p.add_run(txt)
                    self.style_run(run, fmt)
                    run.font.size = Pt(9)
                    if c["th"]:
                        run.bold = True; run.font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF)
                if c["th"]:
                    shade(cell, "1F3A5F")
                elif i % 2 == 0:
                    shade(cell, "F4F6F9")
        self.doc.add_paragraph().paragraph_format.space_after = Pt(2)
        self.par = None


def main():
    html = open(SRC, encoding="utf-8").read()
    body = html[html.find("<body"):]
    body = body.replace("&nbsp;", " ")
    doc = Document()
    setup(doc)
    t = doc.add_paragraph(style="Title")
    t.add_run("Ptarmigan Array LRO-H1: the Milky Way's mass, rotation and structure")
    bottom_border(t)
    sub = doc.add_paragraph()
    r = sub.add_run("Neural-network analysis of 21 cm hydrogen-line drift scans, 2024")
    r.italic = True; r.font.color.rgb = GREY
    ex = doc.add_paragraph()
    ex.add_run("Experimental machine-learning analysis. ").bold = True
    ex.add_run("The networks learned from limited data (one small telescope), and the results are approximations that "
               "can be wrong: not an authoritative account of the Milky Way, nor a new measurement of it. Agreement with "
               "established results checks the method; disagreement most likely comes from the method or the data.")
    b = Builder(doc)
    b.feed(body)
    b.close()
    # document properties
    cp = doc.core_properties
    cp.title = "Ptarmigan Array LRO-H1: Milky Way mass, rotation and structure"
    cp.subject = "Neural-network analysis of 21 cm drift scans"
    doc.save(OUT)
    print("wrote", OUT, f"{os.path.getsize(OUT)/1e6:.1f} MB")


if __name__ == "__main__":
    main()
