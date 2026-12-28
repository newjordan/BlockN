"""python -m scripts.yoshinogari_plates [--reload]"""
import sys
import numpy as np
from core.architecture.yoshinogari import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(straw='dbac60',reed='c79651',honey='edc177',grass='788453',
                  tenon='cf6128',kusabi='24af97',landing='ab5c30',wall='b57744',
                  stake='864324',tip='edb667',cap='914021')
    path = OUT/'yoshinogari.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.4,.64,-1],[0,6,0],110,None),
             ('interior',[.38,.27,-1],[0,23,2],26,(2,-4)),
             ('section',[0,0,-1],[0,15,0],78,(2,0)),
             ('joinery',[.52,.65,-1],[2.4,18.7,-7.5],6.6,None)]
    def filters(i):
        x,y,z = tri.mean(1).T
        if i==3:
            keep = (x>0)&(x<6)&(abs(z+8)<1.4)&np.isin(roles,['landing','tenon','kusabi','split'])
            keep |= (roles=='split')&(x>0)&(x<2)&(y>5)&(abs(z+12)<6)
            tri[keep&(roles=='kusabi')] += [0,0,-1.6]
            tri[keep&(roles=='landing')] += [0,1.65,0]
            return keep
        if i==1:
            return (abs(x)<10)&(abs(z)<10)&~np.isin(roles,["horn","straw","honey","reed","cap","billet"])
        if i==2:
            return z<10
        return np.ones(len(tri),bool)
    compare('yoshinogari',tri,rgb,views,filters)


if __name__=='__main__':
    main()
