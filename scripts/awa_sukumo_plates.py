"""python -m scripts.awa_sukumo_plates [--reload]"""
import sys
import numpy as np
from core.architecture.awa_sukumo import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(gold='ffd049',peg='ffaa34',seat='c17132',cap='ae4225',journal='593125',vermillion='d62f19',
                  lever='d27631',shaft='975630',indigo='143ea4',resist='f8eed2',dye='152657',stave='c37b44',
                  hoop='40312c',makito='d83d22',masu='ed9749',taruki='ac381c',ballast='494759')
    path = OUT/'awa_sukumo.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.69,.58,-1],[0,21,48],125,None),
             ('interior',[1,.48,-.55],[-12,13,48],17,(2,43)),
             ('section',[0,0,-1],[0,28,96],65,(2,96)),
             ('joinery',[.64,.42,-1],[-12,16.45,45.5],3.3,None)]
    x,y,z = tri.mean(1).T
    def filters(i):
        if i==1:
            return (x<-3)&(z<56)&(y<20)
        if i==2:
            return z>84
        if i==3:
            keep = (abs(z-45.5)<.51)&np.isin(roles,['seat','cap','peg','journal'])
            tri[keep&(roles=='cap')] += [0,1.18,0]
            tri[keep&(roles=='peg')] += [0,.58,0]
            return keep
        return np.ones(len(tri),bool)
    compare('awa_sukumo',tri,rgb,views,filters)


if __name__=='__main__':
    main()
