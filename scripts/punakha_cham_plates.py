"""python -m scripts.punakha_cham_plates [--reload]"""
import sys
import numpy as np
from core.architecture.punakha_cham import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(cypress='c76127',deadman='ffbe57',butterfly='15ad99',bolster='dc8929',
                  ballast='a39688',gold='ffcc47',river='39758a',flag='267daa',jade='16867d',
                  shake='394a54',vermilion='b22c19',pillar='aa4424',knee='ffb85d')
    name = 'punakha_cham'
    path = OUT/f'{name}.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,r = reload(path)
    views = [('exterior',[.46,.47,-1],[0,8,0],127,None),
             ('interior',[1,.43,-.48],[0,4,0],24,None),
             ('section',[0,0,-1],[27,9,0],83,None),
             ('joinery',[.52,.65,-1],[35,-2.4,-5.6],4.6,None)]
    x,y,z = (tri.min(1)+tri.max(1)).T/2
    def filters(i):
        if i==3:
            lo,hi = tri.min(1).T,tri.max(1).T
            keep = ((r=='cypress')&(hi[1]<=-2.799)&(lo[1]>=-3.601)&(hi[2]<-5) |
                    (r=='deadman')&(lo[1]>=-2.801)&(hi[1]<=-2.399)&(hi[0]<36) |
                    (r=='butterfly')&(lo[1]>=-3.601)&(hi[1]<=-2.399)&(hi[2]<-5)&(hi[0]<36))
            keep &= (lo[0]>0)&(hi[2]<0)
            tri[r=='deadman',:,1] += .44
            tri[r=='butterfly',:,1] += 1.9
            return keep
        if i==1:
            return (abs(x)<13)&(z>-5)&(y>0)&(y<6.5)&~np.isin(r,['kawara','rafter'])
        if i==2:
            return (x>-10)&(z>-.1)&(r!='river')
        return np.ones(len(x),bool)
    compare(name,tri,rgb,views,filters)


if __name__=='__main__':
    main()
