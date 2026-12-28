"""python -m scripts.uwa_plates [--reload]"""
import sys
import numpy as np
from core.architecture.uwa import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(kawara='396275',cap='dcaf61',fascia='c5371e',sand='deb97c',apron='776250',
                  web='e69f52',chord='a6441c',pillar='98271d',screen='b56935',ring='177272',
                  tusk='ffd829',shoe='cd5227',rail='b52c26',pale='aa5422',capital='ffbe47')
    path = OUT/'uwa.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.57,.68,1],[0,9,0],67,None),
             ('interior',[.36,.54,1],[0,8,-12],36,None),
             ('section',[1,0,0],[0,10,0],65,None),
             ('joinery',[1,.53,.59],[0,18,-7.36],6.4,None)]

    def filters(i):
        x,y,z = tri.mean(1).T
        if i==1:
            return (z<1)&~np.isin(roles,['cap','kawara','batten','fascia'])
        if i==2:
            return (tri[:,:,0].max(1)>=-3)&(tri[:,:,0].min(1)<=.25)
        if i==3:
            keep = (abs(tri[:,:,0]).max(1)<.94)&(z<-5)&np.isin(roles,['ring','shoe','tusk'])
            tri[keep&(roles=='shoe')] += [0,0,-1.78]
            tri[keep&(roles=='tusk')] += [0,1.24,.8]
            return keep
        return np.ones(len(tri),bool)
    compare('uwa',tri,rgb,views,filters)


if __name__=='__main__':
    main()
