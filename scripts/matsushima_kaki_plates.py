"""python -m scripts.matsushima_kaki_plates [--reload]"""
import sys
import numpy as np
from core.architecture.matsushima_kaki import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(gold='ffb435',rail='cf3318',hashira='b82e13',fascia='f4ede4',slot='be642b',
                  journal='f8bc48',stop='9e2c13',shaft='ffe492',pontoon='472e25',stringer='ab4022')
    path = OUT/'matsushima_kaki.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.27,.73,-1],[0,4,0],119,None),
             ('interior',[.53,.35,-1],[0,4,-27],12,None),
             ('section',[1,0,0],[0,7,-37],37,(0,0)),
             ('joinery',[1,.57,-.7],[1.1,-2.85,-49],4.5,None)]
    x,y,z = tri.mean(1).T
    def filters(i):
        if i==1:
            return (abs(x)<5)&(z>-30.8)&(z<-22)&(y<8)&~np.isin(roles,['kawara','taruki','fascia'])
        if i==2:
            return (abs(x)<7)&(z<-19)&~((abs(x)>5)&(z>-32))
        if i==3:
            keep = ((x>0)|(roles=='shaft'))&(z<-47)&np.isin(roles,['shaft','slot','journal','stop'])
            for r,d in [('shaft',[-.45,0,0]),('journal',[.36,0,0]),('stop',[1,0,0]),('slot',[0,.9,0])]:
                tri[keep&(roles==r)] += d
            return keep
        return np.ones(len(tri),bool)
    compare('matsushima_kaki',tri,rgb,views,filters)


if __name__=='__main__':
    main()
