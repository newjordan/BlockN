"""python -m scripts.takayama_yatai_plates [--reload]"""
import sys
import numpy as np
from core.architecture.takayama_yatai import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(felloe='b34b28',spoke='17a493',drift='ffc015',gold='ffba31',
                  pale='d03b24',scarlet='fa3521',jade='09a698',post='9b301a')
    path = OUT/'takayama_yatai.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.35,.43,-1],[0,15,0],146,None),
             ('interior',[.36,.24,-1],[0,8,-40],20,None),
             ('section',[0,0,-1],[0,25,33],61,None),
             ('joinery',[.65,.42,1],[2.6,2.75,-42.4],2.15,None)]
    x,y,z = tri.mean(1).T
    def filters(i):
        if i==1:
            return (abs(x)<6)&(abs(z+40)<4)&((z>-40)|(y<3.6)|(roles=="board")|(y>=13.8))&(roles!='ishi')
        if i==2:
            return (abs(x)<16)&(z>32)&(z<47)
        if i==3:
            keep = (abs(x-2.6)<.44)&(y>1.99)&(abs(z+42.6)<.25)&np.isin(roles,['felloe','spoke','drift'])
            keep &= abs(x-2.6)<(y-1.6)*.268
            tri[keep&(roles=='drift')] += [0,0,.67]
            return keep
        return np.ones(len(tri),bool)
    compare('takayama_yatai',tri,rgb,views,filters)


if __name__=='__main__':
    main()
