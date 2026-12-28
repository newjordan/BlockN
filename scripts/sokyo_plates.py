"""python -m scripts.sokyo_plates [--reload]"""
import sys
import numpy as np
from core.architecture.sokyo import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    COLORS.update(inner='d88337',outer='ad3819',sling='bd5933',drawkey='ffc426',
                  footpin='e5a441',sutra='f9cb71',rail='c44523',kurin='ffc132',
                  lotus='c89535',hoju='ffd75c',baluster='c88448',pillar='bf4318')
    path = OUT/'sokyo.glb'
    if '--reload' not in sys.argv:
        export(path, members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[-.47,.36,-1],[0,10,0],158,None),
             ('interior',[.67,.29,-1],[0,3,1],19,(2,-1)),
             ('section',[0,.06,-1],[0,14,0],79,(2,0)),
             ('joinery',[.84,.54,-1],[0,32,-12],9,None)]

    def filters(i):
        x,y,z = tri.mean(1).T
        if i==1:
            return (abs(x)<13)&(y<5.8)&(abs(z)<7)
        if i==2:
            return abs(x)<37
        if i==3:
            keep = (abs(x)<2.7)&(z<-10)&(y>29)&np.isin(roles,['outer','inner','drawkey','sling'])
            # Isolate the crown panel by its mortise, not by triangle centroid.
            keep &= np.max(abs(tri[:,:,0]),axis=1)<2.56
            for role,shift in [('outer',1.55),('inner',.75)]:
                for sign in (-1,1):
                    tri[keep&(roles==role)&((z+12)*sign>0),:,2] += sign*shift
            tri[keep&(roles=='drawkey'),:,1] += 1.8
            return keep
        return np.ones(len(tri),bool)
    compare('sokyo',tri,rgb,views,filters)


if __name__=='__main__':
    main()
