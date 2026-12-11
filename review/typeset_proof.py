"""Offline page proofs from the editable TeX source, embedded vector panels and equations.

Run after make_equations.py. This handles the local document's small macro vocabulary.
The .tex sources also have a standard XeLaTeX preamble for conventional editing.
"""
import argparse
import html
import re
from pathlib import Path
import pymupdf as fitz
from reportlab.pdfgen.canvas import Canvas
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib import colors
from reportlab.platypus import Paragraph,Table,TableStyle

ROOT=Path(__file__).resolve().parent
ROMAN=("I","II","III","IV","V","VI")
def untex(value):
    return value.replace(r"\%","%").replace(r"\_","_").replace(r"\#","#")
def source(file):
    for line in file.read_text().splitlines():
        if line.startswith(r"\input{") and line!=r"\input{style}":
            yield from source(ROOT/(line[7:-1]+".tex"))
        else:
            yield line
def proof(doc,work,font_dir):
    for name,file in [("Serif","Times New Roman"),("Bold","Times New Roman Bold"),("Italic","Times New Roman Italic"),("Sans","Arial")]:
        pdfmetrics.registerFont(TTFont(name,str(font_dir/(file+".ttf"))))
    base=work/(doc+"-text.pdf")
    c=Canvas(str(base),pagesize=(612,792),invariant=1)
    c.setTitle(doc+" | Wind VISION");c.setAuthor("Prakhar Pandey")
    y=724.; pg=0; eq=0; art=0; section=0; overlays=[]; tabrows=[]
    def header():
        c.setFillColor(colors.HexColor("#37434b"));c.setFont("Sans",8)
        c.drawString(72,752,"WIND VISION");c.drawRightString(540,752,doc)
        c.setStrokeColor(colors.HexColor("#abb4ba"));c.line(72,744,540,744)
        c.setFillColor(colors.black);c.setFont("Serif",9);c.drawCentredString(306,40,str(pg+1))
    def block(value,font="Serif",size=10.65,lead=13.1,align=4,inset=0,after=5,before=0,link=None,markup=False):
        nonlocal y
        y-=before
        st=ParagraphStyle("p",fontName=font,fontSize=size,leading=lead,alignment=align,
                          textColor=colors.HexColor("#172026"),splitLongWords=False)
        content=value if markup else html.escape(untex(value))
        content=re.sub(r"\$10\^\{(-?\d+)\}\$", r"10<super>\1</super>", content)
        p=Paragraph(content,st);w,h=p.wrap(468-2*inset,770)
        p.drawOn(c,72+inset,y-h)
        if link:c.linkURL(untex(link),(72+inset,y-h,540-inset,y),relative=0)
        y-=h+after
    def embed(path,width=None,label=None):
        nonlocal y
        with fitz.open(path) as pdf: rect=pdf[0].rect
        w=width or min(rect.width,427);h=rect.height*w/rect.width
        y-=4
        x=(612-w)/2
        overlays.append((pg,path,fitz.Rect(x,792-y,x+w,792-y+h)))
        if label:
            c.setFont("Serif",10);c.drawRightString(539,y-h/2-3,f"({label})")
        y-=h+5
    def finish():
        if y<47:raise ValueError(f"{doc} page {pg+1}: body extends to {y:.0f} pt")
        print(f"{doc} p{pg+1}: bottom {y:.0f} pt")
    header()
    for ln in source(ROOT/(doc+".tex")):
        if ln.startswith(r"\begin{tabular}"):tabrows=[];continue
        if ln.startswith(r"\end{tabular}"):
            t=Table(tabrows,colWidths=[468/len(tabrows[0])]*len(tabrows[0]))
            t.setStyle(TableStyle([("FONT",(0,0),(-1,-1),"Serif",10),("FONT",(0,0),(-1,0),"Bold",9.5),
                ("ALIGN",(0,0),(-1,-1),"RIGHT"),("LINEBELOW",(0,0),(-1,0),.6,colors.black),
                ("LINEBELOW",(0,-1),(-1,-1),.4,colors.grey),("BOTTOMPADDING",(0,0),(-1,-1),3),
                ("TOPPADDING",(0,0),(-1,-1),2)]))
            w,h=t.wrap(468,700);t.drawOn(c,72,y-h);y-=h+8;continue
        if ln.endswith(r"\\"):tabrows.append([untex(x.strip()) for x in ln[:-2].split("&")]);continue
        if ln==r"\clearpage":
            finish();c.showPage();pg+=1;y=724;header();continue
        if ln in (r"\input{style}",r"\begin{document}",r"\end{document}",""):continue
        m=re.fullmatch(r"\\([A-Za-z]+\*?)\{(.*)\}",ln)
        if not m:raise ValueError(ln)
        cmd,v=m.groups()
        if cmd=="Paper":block(v,"Bold",18.3,21.5,1,after=7)
        elif cmd=="By":block(v,"Italic",11,13.3,1,after=13)
        elif cmd=="Lead":block(v,"Bold",10.3,12.6,4,22,after=10)
        elif cmd=="section":
            section+=1;block(ROMAN[section-1]+".   "+v,"Bold",12.8,15.5,1,after=8,before=4)
        elif cmd=="subsection*":block(v,"Bold",11.7,14.2,0,after=5,before=4)
        elif cmd=="Para":block(v)
        elif cmd=="Small":block(v,"Serif",9.5,11.3,0,after=4)
        elif cmd=="Code":block(v,"Courier",8.6,10.4,0,inset=2,after=1)
        elif cmd=="Eq":
            eq+=1;embed(work/f"{doc}-{eq}.pdf",label=eq)
        elif cmd=="Art":
            art+=1;name,caption=v.split("}{",1);embed(ROOT/"figures"/(name+".pdf"),468)
            block(f"Fig. {art}.  "+caption,"Serif",9.4,11.4,0,after=9)
        elif cmd=="WVReference":
            label,url=v.split("}{",1);block(label,"Serif",9.4,11.25,0,after=3,link=url)
        else:raise ValueError(cmd)
    finish();c.save()
    with fitz.open(base) as out:
        for page,path,rect in overlays:
            with fitz.open(path) as panel:out[page].show_pdf_page(rect,panel,0)
        out.save(ROOT/(doc+".pdf"),garbage=4,deflate=True)
if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("work",type=Path)
    p.add_argument("--fonts",type=Path,required=True,help="Directory containing the Times New Roman family and Arial TTF files")
    args=p.parse_args()
    for name in ("Manuscript","Supplement"):proof(name,args.work,args.fonts)
