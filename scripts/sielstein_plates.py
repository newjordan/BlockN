"""OPENBLAS_NUM_THREADS=1 python -m scripts.sielstein_plates [--reload]"""
from pathlib import Path
import sys

from core.architecture.sielstein import Bounds, build_document, lanes, faults
from scripts.stone_instances import export_instances
from scripts.castle_plates import geometry, view, Image, ImageDraw

OUT = Path('build/apprenticeship/stone-monuments-showcase')


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    path = OUT/'sielstein.glb'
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
    hall = (x>-19)&(x<1)&(abs(z)<10)&(y<17)
    for i,(name,eye,center,span,cut,mask) in enumerate([
        ('exterior',[-1,.84,-.48],[0,10,0],185,None,slice(None)),
        ('section',[0,.06,-1],[-27,24,0],91,None,(z>=0)&(z<13)&(x<5)),
        ('interior',[-1,.13,-.2],[-8,8,0],33,None,hall),
        ('pumps',[.45,.26,-1],[-9,4,0],27,None,hall&(y<8)&(abs(z)<7.8)),
        ('sluice',[-1,.18,-.4],[-51,9,0],34,None,(x<-49)&(abs(z)<12)),
        ('race',[.18,1,-.4],[-38,5,0],44,None,(x<-19)&(abs(z)<6)&(y<8)),
        ('donjon',[-.54,.37,-1],[-9,24,0],92,None,(x>-24)&(abs(z)<22)&(x<16)),
        ('barbicans',[-.75,.85,-1],[-37,13,0],84,None,(x<-22)&(abs(z)<14)),
    ]):
        im = view(tri[mask],rgb[mask],eye,center,span,(1800,1200),cut)
        im.save(OUT/f'sielstein-{name}.png')
        u,v = i%2*900,i//2*630
        sheet.paste(im.resize((900,600),Image.Resampling.LANCZOS),(u,v))
        ImageDraw.Draw(sheet).text((u+16,v+603),f'SIELSTEIN    /    FLOOD DEFENCES    /    {name.upper()}',font_size=17)
    sheet.save(OUT/'sielstein.png')


if __name__ == '__main__':
    main()
