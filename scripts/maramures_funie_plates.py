"""python -m scripts.maramures_funie_plates [--reload]"""
import sys
import numpy as np
from core.architecture.maramures_funie import members,R
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(fork='dd8437',tongue='f5c370',drift='13d9bf',gold='ffc239',hill='61764a',
                  log='955333',hand='d54820',slate='25344a',silver='788799',smoke='495567',
                  belt='a43220',rib='ecad57',strut='d9924b',rail='e6ac68',deck='b77539')
    name = 'maramures_funie'
    path = OUT/f'{name}.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,r = reload(path)
    x,y,z = (tri.min(1)+tri.max(1)).T/2
    views = [('exterior',[.44,.52,-1],[0,20,30],94,None),
             ('interior',[.29,.25,-1],[0,19,51],26,None),
             ('section',[0,0,-1],[0,33,51],55,None),
             ('joinery',[.68,.5,-1],[0,17.45,51-R*1.35],8,None)]
    def filters(i):
        if i==3:
            mask = (abs(x)<2)&(abs(z-51+R*1.35)<1)&np.isin(r,['fork','tongue','drift'])
            tri[r=='tongue',:,1] += 3.1
            tri[r=='drift',:,0] += np.sign(y[r=='drift',None]-17.45)*2.45
            return mask
        if i==2:
            return (tri[:,:,2].min(1)<51.8)&(tri[:,:,2].max(1)>50.2)
        if i==1:
            return (abs(x)<10)&(z>50.9)&(y<=28.79)
        return np.ones(len(x),bool)
    compare(name,tri,rgb,views,filters)


if __name__=='__main__':
    main()
