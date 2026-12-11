"""Build the local vector conference presentation and notes from Presentation.md."""
from pathlib import Path
import argparse
import html
import pymupdf
from reportlab.lib.colors import HexColor
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfgen.canvas import Canvas
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import Paragraph

root=Path(__file__).resolve().parent
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("work", type=Path)
parser.add_argument("--fonts", type=Path, required=True, help="Directory containing Arial and Arial Bold TTF files")
args = parser.parse_args()
fonts = args.fonts
for name,file in [("Text","Arial.ttf"),("Strong","Arial Bold.ttf")]:
    pdfmetrics.registerFont(TTFont(name,str(fonts/file)))
slides=[text.splitlines() for text in (root/"Presentation.md").read_text().strip().split("\n\n")]
temp=args.work
base=Path(temp)/"slides-base.pdf"
c=Canvas(str(base),pagesize=(960,540),invariant=1)
c.setTitle("Wind VISION | Conference research presentation")
c.setAuthor("Prakhar Pandey")
ink=HexColor("#162733")
quiet=HexColor("#40515a")
accent=HexColor("#0072a1")
overlay=[]
notes=["# Conference presentation notes"]
def paragraph(text,x,y,w,sz,leading,font="Text",color=ink):
    p=Paragraph(html.escape(text),ParagraphStyle("slide",fontName=font,fontSize=sz,leading=leading,textColor=color))
    _,h=p.wrap(w,540)
    p.drawOn(c,x,y-h)
    return y-h
for i,lines in enumerate(slides):
    fields={}
    for line in lines:fields.setdefault(line[0],[]).append(line[2:])
    title=fields["#"][0]
    notes.extend(["",f"## {i+1}. {title}","",fields["~"][0]])
    c.setStrokeColor(HexColor("#d0d8dd"));c.line(44,38,916,38)
    c.setFont("Text",10);c.setFillColor(quiet);c.drawString(44,21,"WIND VISION");c.drawRightString(916,21,str(i+1))
    if i==0:
        y=paragraph(title,76,460,795,37,42,"Strong")-20
        y=paragraph(fields[":"][0],76,y,795,18,23,"Text",quiet)-20
    else:
        y=paragraph(title,44,504,872,30,36,"Strong")-5
        y=paragraph(fields[":"][0],44,y,872,14,18,"Text",quiet)-12
    if "@" in fields:
        panel=root/"figures"/(fields["@"][0]+".pdf")
        with pymupdf.open(panel) as img:
            dim=img[0].rect
        h=min(266.,dim.height*850/dim.width);w=h*dim.width/dim.height
        overlay.append((i,panel,pymupdf.Rect((960-w)/2,540-y,(960+w)/2,540-y+h)))
        y-=h+15
    if ">" in fields:
        y=paragraph(fields[">"][0],76,y-12,795,24 if i==0 else 48,29 if i==0 else 55,"Strong",accent)-20
    size=16 if "@" in fields else 19
    for bullet in fields.get("*",[]):
        c.setFillColor(accent);c.circle(51 if i else 80,y-size*.46,2.25,fill=1,stroke=0)
        y=paragraph(bullet,62 if i else 95,y,835 if i else 750,size,size*1.24)-9
    assert y>44,(i,y)
    c.showPage()
c.save()
with pymupdf.open(base) as doc:
    for i,panel,rect in overlay:
        with pymupdf.open(panel) as figure:doc[i].show_pdf_page(rect,figure,0)
    doc.save(root/"Presentation.pdf",garbage=4,deflate=True)
(root/"Slide_Notes.md").write_text("\n".join(notes)+"\n")
