"""python -m scripts.sado_plates [--reload]"""
import sys
import numpy as np
from core.architecture.sado import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(eye='e89328',pin='38bebe',head='237975',pitman='ffc160',crank='c74b28',
                  rim='c84420',spoke='dc9036',mast='743529',race='377f8c',rail='efaa66',post='9e4124')
    path = OUT/'sado.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.52,.34,-1],[0,20,0],84,None),
             ('interior',[.4,.26,-1],[-10,19,0],30,None),
             ('section',[0,0,-1],[0,20,0],73,(2,0)),
             ('joinery',[.6,.4,-1],[-8.35,24.13,-3.3],3.8,None)]

    def filters(i):
        x,y,z = tri.mean(1).T
        if i==1:
            return (tri[:,:,2].min(1)>-5)&(tri[:,:,0].max(1)<=0)&(tri[:,:,0].min(1)>-20.3)
        if i==2:
            return (abs(z)<5)|(roles=="tie")
        if i==3:
            keep = (x<0)&(y>20)&np.isin(roles,['pin','head','eye','pitman','crank'])
            tri[keep&np.isin(roles,['eye','pitman'])] += [0,0,-.45]
            tri[keep&np.isin(roles,['pin','head'])] += [0,0,-1.12]
            return keep
        return np.ones(len(tri),bool)
    compare('sado',tri,rgb,views,filters)


if __name__=='__main__':
    main()
