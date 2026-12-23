# -*- coding: utf-8 -*-
"""보고서 공통 서식: Word 문서 만들기, 표·그림, PDF 변환."""
import sys
from pathlib import Path

import pandas as pd
from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

sys.stdout.reconfigure(encoding="utf-8")
NAVY = "1F3864"


def m(s):
    """빼기 부호를 문장용으로 바꾼다."""
    return str(s).replace("-", "\u2212")


def num(v, n=1, sign=False, unit=""):
    if v is None or pd.isna(v):
        return ""
    v = round(float(v), n) + 0.0
    return m(f"{v:{'+' if sign else ''}.{n}f}") + unit


def pct(v, n=1, sign=False):
    return "" if pd.isna(v) else num(v * 100, n, sign, "%")


class Report:
    def __init__(self, title, subtitle, info):
        d = self.doc = Document()
        st = d.styles["Normal"]
        st.font.name = "Calibri"
        st.element.rPr.rFonts.set(qn("w:eastAsia"), "맑은 고딕")
        st.font.size = Pt(10)
        for s in d.sections:
            s.left_margin = s.right_margin = Cm(2)
            s.top_margin = s.bottom_margin = Cm(1.8)
        self.fig = 0
        self.H(title, 1, newpage=False)
        self.P(subtitle)
        self.P(info + "  |  포트폴리오용 연구 자료이며 실제 매매가 아닙니다")

    def H(self, text, lv=1, newpage=None):
        p = self.doc.add_heading(text, level=lv)
        for r in p.runs:
            r.font.name = "Calibri"
            r._element.rPr.rFonts.set(qn("w:eastAsia"), "맑은 고딕")
            r.font.color.rgb = RGBColor.from_string(NAVY)
        p.paragraph_format.keep_with_next = True
        if (lv == 1 and newpage is None) or newpage:
            p.paragraph_format.page_break_before = True
            prev = p._element.getprevious()
            if (prev is not None and prev.tag == qn("w:p") and not "".join(prev.itertext()).strip()
                    and not prev.findall(".//" + qn("w:drawing"))):
                prev.getparent().remove(prev)

    def P(self, text, bold=False, keep=False):
        p = self.doc.add_paragraph()
        p.add_run(text).bold = bold
        p.paragraph_format.space_after = Pt(4)
        p.paragraph_format.keep_with_next = keep or bold
        return p

    def B(self, *texts):
        for t in texts:
            p = self.doc.add_paragraph(style="List Bullet")
            p.add_run(t)
            p.paragraph_format.space_after = Pt(2)

    @staticmethod
    def _shade(cell, color):
        sh = OxmlElement("w:shd")
        for k, v in (("val", "clear"), ("color", "auto"), ("fill", color)):
            sh.set(qn("w:" + k), v)
        cell._element.get_or_add_tcPr().append(sh)

    def T(self, header, rows, widths, size=8.5, hl=(), cap=None):
        if cap:
            self.P(cap, bold=True)
        rows = [[str(x) for x in r] for r in rows]
        assert all(len(r) == len(header) == len(widths) for r in rows), (header, [len(r) for r in rows])
        k = 17.0 / sum(widths)
        t = self.doc.add_table(rows=1, cols=len(header))
        t.style = "Table Grid"
        t.autofit = False
        for i, h in enumerate(header):
            c = t.rows[0].cells[i]
            c.text = ""
            r = c.paragraphs[0].add_run(str(h))
            r.bold = True
            r.font.size = Pt(size)
            r.font.color.rgb = RGBColor(255, 255, 255)
            self._shade(c, NAVY)
        for n, rw in enumerate(rows):
            cells = t.add_row().cells
            for i, v in enumerate(rw):
                cells[i].text = ""
                r = cells[i].paragraphs[0].add_run(v)
                r.font.size = Pt(size)
                if n in hl:
                    r.bold = True
                    self._shade(cells[i], "DEEAF6")
                if i > 0 and max(len(x) for w in rows for x in w[i].split("\n")) <= 24:
                    cells[i].paragraphs[0].alignment = WD_ALIGN_PARAGRAPH.CENTER
        for rw in t.rows:
            for i, w in enumerate(widths):
                rw.cells[i].width = Cm(w * k)
            cs = OxmlElement("w:cantSplit")
            rw._tr.get_or_add_trPr().append(cs)
        th = OxmlElement("w:tblHeader")
        th.set(qn("w:val"), "true")
        t.rows[0]._tr.get_or_add_trPr().append(th)
        if len(rows) <= 28:
            for rw in t.rows[:-1]:
                for c in rw.cells:
                    for p in c.paragraphs:
                        p.paragraph_format.keep_with_next = True
        self.doc.add_paragraph().paragraph_format.space_after = Pt(2)

    def IMG(self, path, cap, w=15.5):
        self.fig += 1
        self.P(f"그림 {self.fig}. {cap}", bold=True)
        self.doc.add_picture(str(path), width=Cm(w))
        self.doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER

    def save(self, out):
        out = Path(out).resolve()
        self.doc.save(out)
        try:
            import win32com.client
            w = win32com.client.DispatchEx("Word.Application")
            w.Visible = False
            w.DisplayAlerts = 0
            try:
                d = w.Documents.Open(str(out), ReadOnly=True)
                d.ExportAsFixedFormat(str(out.with_suffix(".pdf")), 17)
                d.Close(False)
            finally:
                w.Quit()
        except ImportError:
            print("Word 가 없어 PDF 는 만들지 않음")
        print("저장:", out.name)
