"""python -m scripts.punakha_lungta_plates [--reload]"""
import sys
import numpy as np
from core.architecture.punakha_lungta import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(cedar='a74924',ochre='f0a348',drawpin='22cfbc',jade='168675',gold='ffc049',
                  river='337889',indigo='3454ac',vermilion='ba2920',shake='693b34',slate='493033')
    name = 'punakha_lungta'
    path = OUT/f'{name}.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,r = reload(path)
    views = [('exterior',[1,.55,-.48],[0,6,0],134,None),
             ('interior',[-.42,.36,-1],[5,4,2],17,(2,-5)),
             ('section',[1,0,0],[0,-2,0],90,(0,0)),
             ('joinery',[1,.36,-.45],[0,-4,-35],13,None)]
    x,y,z = tri.mean(1).T.copy()
    def filters(i):
        if i==1:
            return (z<16)&(x>-7)&(y>0)&(y<8)
        if i==2:
            return (tri[:,:,0].min(1)<9)&(tri[:,:,0].max(1)>-1)&(r!='river')&(y<11)
        if i==3:
            keep = (abs(x)<.45)&np.isin(r,['cedar','ochre','drawpin'])&(y<=0)&(tri[:,:,2].max(1)<-29)
            leaves = r!='drawpin'
            tri[leaves,:,1] += .46*(2*np.floor((y[leaves]-(r[leaves]=="ochre"))/2)+(r[leaves]=="ochre")+4)[:,None]
            tri[r=='drawpin',:,0] += 2
            return keep
        return np.ones(len(x),bool)
    compare(name,tri,rgb,views,filters)


if __name__=='__main__':
    main()
