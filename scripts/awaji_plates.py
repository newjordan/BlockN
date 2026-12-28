"""python -m scripts.awaji_plates [--reload]"""
import sys
import numpy as np
from core.architecture.awaji import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(sky='ffba63',dusk='ba6281',dawn='89cee1',snow='ffefd3',sea='226986',
                  foam='80e1df',peak='294763',sun='ee3425',pillar='b2321b',paper='ffe7bb',
                  curtain='3b3770',front='cb7438',back='9e502a',butterfly='ffd340',axle='378689',box='c78347')
    path = OUT/'awaji.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.65,.46,-1],[0,11,0],72,None),
             ('interior',[.14,.25,-1],[0,5,4],33,(2,-10)),
             ('section',[-1,0,0],[0,13,0],49,(0,0)),
             ('joinery',[.45,1,-1],[0,.6,8],3.8,None)]

    def filters(i):
        x,y,z = tri.mean(1).T
        if i==1:
            return (y<11)&(abs(x)<16)&(z>-11)
        if i==2:
            return abs(x)<5
        if i==3:
            keep = (abs(x)<2)&((y<1)|(roles=='axle'))&np.isin(roles,['back','front','butterfly','axle'])
            for role,shift in [('front',-.25),('back',.25)]:
                tri[keep&(roles==role),:,2] += shift
            tri[keep&(roles=='butterfly'),:,1] += .74
            shaft = keep&(roles=='axle')
            tri[shaft,:,1] = np.minimum(tri[shaft,:,1],1.4)
            return keep
        return np.ones(len(tri),bool)
    compare('awaji',tri,rgb,views,filters)


if __name__=='__main__':
    main()
