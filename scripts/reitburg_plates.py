"""OPENBLAS_NUM_THREADS=1 python -m scripts.reitburg_plates [--reload]"""
from pathlib import Path
import sys

from core.architecture.reitburg import Bounds, build_document, lanes, faults
from scripts.stone_instances import export_instances
from scripts.castle_plates import geometry, view, Image, ImageDraw

OUT = Path('build/apprenticeship/stone-monuments-showcase')


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    path = OUT/'reitburg.glb'
    expected = None
    if '--reload' not in sys.argv:
        doc = build_document()
        expected = len(doc.placements)
        export_instances(doc,path)
        del doc
    counts = []
    tri,rgb,boxes = geometry(path,face_counts=counts)
    assert len(boxes)>10000 and expected in (None,len(boxes))
    assert not (errors := list(faults([Bounds(*b) for b in boxes]))), errors[:3]
    print(path,len(boxes),'members',len(tri),'faces;',len(list(lanes())),'clear')
    sheet = Image.new('RGB',(1800,2520),'#282b31')
    x,y,z = boxes.mean(1).repeat(counts,axis=0).T
    r = (x*x+z*z)**.5
    hall = (r<26.2)&(y<24)&(y>7.5)
    for i,(name,eye,center,span,cut,mask) in enumerate([
        ('exterior',[-1,.88,-.6],[-6,10,0],193,None,slice(None)),
        ('section',[0,.12,-1],[-23,14,0],110,None,(z>=0)&(z<29)&(x<28)),
        ('interior',[-1,.33,-.15],[7,15,0],49,None,hall&(x>-3)),
        ('tribune',[-1,.42,-.1],[16,15,0],22,None,hall&(x>11)&(abs(z)<10)&(y<21)),
        ('ascent',[-.45,.47,-1],[-50,7,0],57,None,(x<-26)&(abs(z)<5)&(z>=0)),
        ('oculus',[-.42,1,-.28],[0,18,0],92,None,r<26.2),
        ('tiers',[-.4,1,-.25],[0,11,0],74,None,hall&(y<15)),
        ('arcade',[0,.1,-1],[0,21,18],26,None,hall&(z>13)&(abs(x)<15)),
    ]):
        im = view(tri[mask],rgb[mask],eye,center,span,(1800,1200),cut)
        im.save(OUT/f'reitburg-{name}.png')
        u,v = i%2*900,i//2*630
        sheet.paste(im.resize((900,600),Image.Resampling.LANCZOS),(u,v))
        ImageDraw.Draw(sheet).text((u+16,v+603),f'REITBURG    /    ROYAL MANEGE    /    {name.upper()}',font_size=17)
    sheet.save(OUT/'reitburg.png')


if __name__ == '__main__':
    main()
