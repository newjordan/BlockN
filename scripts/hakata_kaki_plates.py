"""python -m scripts.hakata_kaki_plates [--reload]"""
import sys
import numpy as np
from core.architecture.hakata_kaki import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(red='c62722',jade='087873',indigo='303977',gold='ffbf21',lamp='fff4ce',
                  mast='b33516',rail='d9451b',court='b4c0ce',hemp='ffe8aa',pole='b46939',
                  head='8e3b23',sunkey='ffbd13',firekey='db3913',joist='bc8854')
    path = OUT/'hakata_kaki.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.21,.78,-1],[0,16,0],126,None),
             ('interior',[.61,.51,-1],[0,4,-2],22,(2,-.55)),
             ('section',[0,0,-1],[0,25,0],54,(2,-.1)),
             ('joinery',[-.61,.64,-1],[-3,2.4,-6],6.1,None)]
    x,y,z = tri.mean(1).T.copy()
    def filters(i):
        if i==1:
            return (abs(x)<8)&(abs(z)<12)&(y<9)&~np.isin(roles,['red','gold','kawara','taruki','fascia'])
        if i==2:
            return (abs(x)<9)&(abs(z)<12)&~np.isin(roles,['court','red','lamp','cord','cap','hook'])
        if i==3:
            keep = (abs(x+3)<1)&(abs(z+6)<1)&np.isin(roles,['hemp','sunkey','firekey'])
            keep |= ((roles=='pole')&(abs(x+3)<.5)&(abs(z)<12)) | ((roles=='head')&(abs(z+6)<.5)&(abs(x)<6.1))
            for role,shift in [('hemp',[-1.95,1,0]),('sunkey',[1.05,1.1,0]),('firekey',[.54,.72,0])]:
                tri[keep&(roles==role)] += shift
            return keep
        return np.ones(len(x),bool)
    compare('hakata_kaki',tri,rgb,views,filters)


if __name__=='__main__':
    main()
