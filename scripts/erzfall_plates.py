"""OPENBLAS_NUM_THREADS=1 python -m scripts.erzfall_plates [--reload]"""
from pathlib import Path
import sys

from core.architecture.erzfall import Bounds, build_document, lanes, faults
from scripts.stone_instances import export_instances
from scripts.castle_plates import geometry, view, Image, ImageDraw

OUT = Path('build/apprenticeship/stone-monuments-showcase')


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    path = OUT/'erzfall.glb'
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
    mill = (x>=-20)&(x<=-4)&(abs(z)<=10)&(y>=-.45)
    for i,(name,eye,center,span,cut,mask) in enumerate([
        ('exterior',[-1,.84,-.45],[0,7,0],186,None,x<60),
        ('section',[0,0,-1],[-14,10,0],100,(2,0),abs(z)<23),
        ('interior',[-1,.18,-.22],[-12,7,0],29,(0,-18.95),mill),
        ('stamps',[.23,.14,-1],[-12,3,5],17,(2,3),mill),
        ('launders',[-.35,.44,-1],[-38,8,0],48,(2,-5.02),(x<-20)&(z<10)&(y>=-.45)),
        ('bridge',[.17,.14,-1],[4,0,0],30,None,(abs(z)<8.99)&(x>-20)&(x<25)),
        ('donjon',[-1,.32,-.4],[17,14,0],70,None,(x>-4)&(x<24.1)&(abs(z)<10)&((x>11.9)|(y<9))&(y<34)),
        ('mint',[-.55,1,-1],[-1,10,0],86,None,(abs(x)<24.1)&(abs(z)<12)&(y<34)),
    ]):
        im = view(tri[mask],rgb[mask],eye,center,span,(1800,1200),cut)
        im.save(OUT/f'erzfall-{name}.png')
        u,v = i%2*900,i//2*630
        sheet.paste(im.resize((900,600),Image.Resampling.LANCZOS),(u,v))
        ImageDraw.Draw(sheet).text((u+16,v+603),f'ERZFALL    /    MOUNTAIN MINT    /    {name.upper()}',font_size=17)
    sheet.save(OUT/'erzfall.png')


if __name__ == '__main__':
    main()
