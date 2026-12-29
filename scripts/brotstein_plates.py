"""OPENBLAS_NUM_THREADS=1 python -m scripts.brotstein_plates [--reload]"""
from pathlib import Path
import sys

from core.architecture.brotstein import Bounds, build_document, lanes, faults
from scripts.stone_instances import export_instances
from scripts.castle_plates import geometry, view, Image, ImageDraw

OUT = Path('build/apprenticeship/stone-monuments-showcase')


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    path = OUT/'brotstein.glb'
    expected = None
    if '--reload' not in sys.argv:
        doc = build_document()
        expected = len(doc.placements)
        export_instances(doc,path)
        del doc
    tri,rgb,boxes = geometry(path)
    assert len(boxes)>10000 and expected in (None,len(boxes))
    assert not (errors := list(faults([Bounds(*b) for b in boxes]))), errors[:3]
    print(path,len(boxes),'members',len(tri),'faces;',len(list(lanes())),'clear')
    sheet = Image.new('RGB',(1800,2520),'#282b31')
    x,y,z = tri.mean(axis=1).T
    street = (x<-13)&(abs(z)<15)&(y>0)
    for i,(name,eye,center,span,cut,mask) in enumerate([
        ('exterior',[-1,.91,-.52],[0,8,0],196,None,x<60),
        ('section',[0,0,-1],[-15,12,0],92,(2,0),abs(z)<15),
        ('interior',[-1,.2,-.28],[18,11,0],30,(0,15.3),(x>13)&(x<24)&(abs(z)<10)&(y<16)&(y>5.5)),
        ('ovens',[.26,.19,-1],[-22,9,5],15,(2,3.98),street&(x>-25)&(z<10)),
        ('lifts',[-1,.32,-.45],[-46,9,-12],31,None,street&(x>-49)&(x<-43)&(z<-9.55)),
        ('bridge',[.14,.22,-1],[0,2,0],34,None,(abs(z)<9)&(abs(x)<13)&(x>-13)),
        ('street',[-.42,.5,-1],[-34,11,0],64,(2,-1.99),street),
        ('hearth',[0,.16,-1],[-34,7,6],12,(2,6),street&(x>-37)&(x<-31)&(z<10)&(y<11)),
    ]):
        im = view(tri[mask],rgb[mask],eye,center,span,(1800,1200),cut)
        im.save(OUT/f'brotstein-{name}.png')
        u,v = i%2*900,i//2*630
        sheet.paste(im.resize((900,600),Image.Resampling.LANCZOS),(u,v))
        ImageDraw.Draw(sheet).text((u+16,v+603),f'BROTSTEIN    /    GARRISON BAKERY    /    {name.upper()}',font_size=17)
    sheet.save(OUT/'brotstein.png')


if __name__ == '__main__':
    main()
