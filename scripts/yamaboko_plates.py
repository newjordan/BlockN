"""python -m scripts.yamaboko_plates [--reload]"""
import sys
import numpy as np
from core.architecture.yamaboko import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(court='95856c',gold='ffc344',red='ca3019',pine='138378',purple='873288',
                  blue='206abd',shaft='b57245',nave='972d1a',stop='309ea3',feather='ffd331',
                  tyre='28212b',spoke='edac53',runner='64211c',heart='b6421f')
    path = OUT/'yamaboko.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.44,.52,-1],[0,12,8],62,None),
             ('interior',[.53,.32,-1],[0,9,0],19,None),
             ('section',[0,0,-1],[0,15,0],34,None),
             ('joinery',[.67,.64,-1],[4.9,2,-2.5],4.8,None)]
    original = tri[:,:,2].copy()
    def filters(i):
        tri[:,:,2] = original
        x,y,z = tri.mean(1).T
        if i==1:
            tri[:,:,2] = np.maximum(original,-1)+original*.001
            return (abs(x)<8)&(z<7)&(original.max(1)>-1)&(y<17)&(roles!='court')
        if i==2:
            tri[:,:,2] = original.clip(-2.7,2.7)+original*.001
            return (abs(x)<9)&(original.min(1)<2.7)&(original.max(1)>-2.7)
        if i==3:
            keep = (x>0)&(x<6)&(abs(z+2.5)<1)&np.isin(roles,['shaft','nave','stop','feather'])
            tri[keep&(roles=='nave')] += [1.88,0,0]
            tri[keep&(roles=='feather')] += [.65,1,0]
            tri[keep&(roles=='stop')] += [0,0,-1.2]
            return keep
        return np.ones(len(tri),bool)
    compare('yamaboko',tri,rgb,views,filters)


if __name__=='__main__':
    main()
