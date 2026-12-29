"""OPENBLAS_NUM_THREADS=1 python -m scripts.tauben_plates [--reload]"""
from pathlib import Path
import sys

from core.architecture.tauben import Bounds, build_document, lanes, faults
from scripts.stone_instances import export_instances
from scripts.castle_plates import geometry, view, Image, ImageDraw

OUT = Path('build/apprenticeship/stone-monuments-showcase')


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    path = OUT/'tauben.glb'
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
    hall = (x>-18)&(x<12)&((abs(z)<9)|(abs(x+3)<12.25))&(abs(z)<10.5)&(y<23)&(y>5.5)
    for i,(name,eye,center,span,cut,mask) in enumerate([
        ('exterior',[-1,.92,-.65],[-6,9,0],185,None,slice(None)),
        ('section',[0,.12,-1],[-23,16,0],106,None,(z>=0)&(z<16)&(x<20)),
        ('interior',[-1,.15,-.26],[-3,14,0],36,None,hall),
        ('sorting',[-.25,.43,-1],[-8,9,7],19,None,hall&(z>4)&(y<14)&(x<1)),
        ('roads',[-.04,1,-.45],[-27,4,0],98,None,(x<13)&(abs(z)<22)&(y<6.01)),
        ('flight',[-.45,.2,-1],[-3,34,0],39,None,(x>-9)&(x<4)&(abs(z)<6)&(y>22)),
        ('donjon',[-.54,.41,-1],[-3,20,0],86,None,(x>-22)&(abs(z)<16)&(x<18)),
        ('arcade',[-.28,.17,-1],[-3,14,0],41,None,hall&(z>=0)),
    ]):
        im = view(tri[mask],rgb[mask],eye,center,span,(1800,1200),cut)
        im.save(OUT/f'tauben-{name}.png')
        u,v = i%2*900,i//2*630
        sheet.paste(im.resize((900,600),Image.Resampling.LANCZOS),(u,v))
        ImageDraw.Draw(sheet).text((u+16,v+603),f'TAUBENSTEIN    /    IMPERIAL POST    /    {name.upper()}',font_size=17)
    sheet.save(OUT/'tauben.png')


if __name__ == '__main__':
    main()
