from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor

doc=Document()
sec=doc.sections[0]
sec.page_width, sec.page_height=Inches(8.5), Inches(11)
sec.left_margin=sec.right_margin=sec.top_margin=sec.bottom_margin=Inches(1)
for name in ("Normal","Title","Heading 1","Heading 2","Caption"):
    style=doc.styles[name]
    style.font.name="Times New Roman"
    style.font.size=Pt({"Normal":12,"Title":18,"Heading 1":15,"Heading 2":12,"Caption":10}[name])
    style.font.color.rgb=RGBColor.from_string("000000")
    style.paragraph_format.space_after=Pt(6)
    style.paragraph_format.line_spacing=1.1
doc.styles["Caption"].font.bold=False
for border in doc.styles["Title"].element.xpath("./w:pPr/w:pBdr/w:bottom"):
    border.set(qn("w:val"),"nil")
f=sec.footer.paragraphs[0]
f.alignment=WD_ALIGN_PARAGRAPH.CENTER
field=OxmlElement("w:fldSimple")
field.set(qn("w:instr"),"PAGE")
f._p.append(field)

notes=OxmlElement("w:footnotes")
def cite(para,txt):
    n=len(notes)+1
    ref=OxmlElement("w:footnoteReference")
    ref.set(qn("w:id"),str(n))
    run=para.add_run()
    run.font.superscript=True
    run._r.append(ref)
    note=OxmlElement("w:footnote")
    note.set(qn("w:id"),str(n))
    p=OxmlElement("w:p")
    r=OxmlElement("w:r")
    rp=OxmlElement("w:rPr")
    for tag,key,value in [("rFonts","ascii","Times New Roman"),("sz","val","19")]:
        el=OxmlElement("w:"+tag)
        el.set(qn("w:"+key),value)
        rp.append(el)
    r.append(rp)
    r.append(OxmlElement("w:footnoteRef"))
    text=OxmlElement("w:t")
    text.set("{http://www.w3.org/XML/1998/namespace}space","preserve")
    text.text=" "+txt
    r.append(text)
    p.append(r)
    note.append(p)
    notes.append(note)

def p(s,style=None):
    return doc.add_paragraph(s,style=style)

def table(title,headers,rows,widths):
    cp=p(title,"Caption")
    cp.paragraph_format.keep_with_next=True
    t=doc.add_table(rows=1,cols=len(headers))
    t.style="Table Grid"
    t.autofit=False
    margins=OxmlElement("w:tblCellMar")
    for side in ("left","right"):
        cell_margin=OxmlElement(f"w:{side}")
        cell_margin.set(qn("w:w"),"45")
        cell_margin.set(qn("w:type"),"dxa")
        margins.append(cell_margin)
    t._tbl.tblPr.append(margins)
    for col,width in zip(t.columns,widths): col.width=Inches(width)
    t.rows[0]._tr.get_or_add_trPr().append(OxmlElement("w:tblHeader"))
    for index,values in enumerate([headers]+list(rows)):
        row=t.rows[0] if index==0 else t.add_row()
        row._tr.get_or_add_trPr().append(OxmlElement("w:cantSplit"))
        for j,(cell,value,width) in enumerate(zip(row.cells,values,widths)):
            cell.width=Inches(width)
            cp=cell.paragraphs[0]
            cp.paragraph_format.space_before=Pt(2)
            cp.paragraph_format.space_after=Pt(2)
            cp.paragraph_format.line_spacing=1.0
            if index==0: cp.paragraph_format.keep_with_next=True
            if j and index: cp.alignment=WD_ALIGN_PARAGRAPH.RIGHT
            r=cp.add_run(str(value))
            r.font.size=Pt(9)
            r.font.bold=index==0
            if index==0 or index%2==0:
                shade=OxmlElement("w:shd")
                shade.set(qn("w:fill"),"DDE7EF" if index==0 else "F3F6F8")
                cell._tc.get_or_add_tcPr().append(shade)
    return t
