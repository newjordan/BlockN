"""OPENBLAS_NUM_THREADS=1 python -m scripts.spital_plates [--reload]"""
from pathlib import Path
import sys

from core.architecture.spital import Bounds, build_document, lanes, faults
from scripts.stone_instances import export_instances
from scripts.castle_plates import geometry, view, Image, ImageDraw

OUT = Path('build/apprenticeship/stone-monuments-showcase')


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    path = OUT/'spital.glb'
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
    hall = (x>-8)&(x<19)&(abs(z)<11.01)&(y<23)&(y>5.5)
    for i,(name,eye,center,span,cut,mask) in enumerate([
        ('exterior',[-1,.88,-.55],[-6,9,0],184,None,slice(None)),
        ('section',[0,.12,-1],[-23,15,0],99,None,(z>=0)&(z<14)&(x<23)),
        ('interior',[-1,.11,-.23],[5,14,0],37,None,hall),
        ('cistern',[-1,.14,-.22],[5,3,0],30,None,(x>-8)&(x<19)&(abs(z)<11.01)&(y<5.5)),
        ('terraces',[-.3,1,-.48],[-38,6,0],82,None,(x<-15)&(abs(z)<21)&(y<7)),
        ('clinic',[-.28,.47,-1],[-46,5,11],25,None,(x>-49)&(x<-42)&(z>3)&(z<19)&(y<9)),
        ('donjon',[-.54,.41,-1],[5,19,0],82,None,(x>-14)&(abs(z)<18)&(x<24)),
        ('admission',[-.8,.44,-1],[-40,10,0],64,None,(x<-15)&(abs(z)<7)),
    ]):
        im = view(tri[mask],rgb[mask],eye,center,span,(1800,1200),cut)
        im.save(OUT/f'spital-{name}.png')
        u,v = i%2*900,i//2*630
        sheet.paste(im.resize((900,600),Image.Resampling.LANCZOS),(u,v))
        ImageDraw.Draw(sheet).text((u+16,v+603),f'SPITALFELS    /    SIEGE HOSPITAL    /    {name.upper()}',font_size=17)
    sheet.save(OUT/'spital.png')


if __name__ == '__main__':
    main()
