"""python -m scripts.roskilde_vaerft_plates [--reload]"""
import sys
import numpy as np
from core.architecture.roskilde_vaerft import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(keel='b56631',dog='ffc443',futtock='178779',rib='cf8246',mast='a65830',
                  fjord='234353',teal='267777',pine='164f58',brass='e99037',crest='ca5725',
                  frame='b13d1f',gunwale='ffba44',beak='ec9b32',board='dca776',strut='f3bc73')
    path = OUT/'roskilde_vaerft.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.41,.83,1],[-8,13,0],216,None),
             ('interior',[.46,.62,1],[0,6,0],42,None),
             ('section',[0,0,1],[0,18,0],43,None),
             ('joinery',[.49,.71,1],[0,37,0],5,None)]
    x,y,z = tri.mean(1).T.copy()
    def filters(i):
        if i==1:
            return (abs(x)<14)&(abs(z)<16)&(tri[:,:,1].max(1)<15)&~((x>10)&(roles!="board"))
        if i==2:
            return (abs(x)<14)&(abs(z)<1.8)
        if i==3:
            keep = (abs(x)<2)&(abs(z)<1)&np.isin(roles,['keel','dog','futtock'])
            for s in (-1,1):
                tri[keep&(roles=='futtock')&(s*x>0)] += [s*.36,1.35,0]
                tri[keep&(roles=='dog')&(s*x>0)] += [s*.12,0,s*1.72]
            rgb[keep] *= 1.24
            return keep
        return np.ones(len(x),bool)
    compare('roskilde_vaerft',tri,rgb,views,filters)


if __name__=='__main__':
    main()
