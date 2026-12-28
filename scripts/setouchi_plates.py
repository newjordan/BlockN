"""python -m scripts.setouchi_plates [--reload]"""
import sys
import numpy as np
from core.architecture.setouchi import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(hashira='c23620',masu='fcd685',rail='ef4922',paper='fff4d9',panel='983522',
                  cedar='435166',bark='374355',needle='215d4e',gold='eac06d',sun='d94729',
                  tongue='de6927',fork='a24326',pintle='ffce53',button='273850',plank='e9b87a',
                  pontoon='47312a',hijiki='cb4020',katsuogi='edb758')
    path = OUT/'setouchi.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.4,.69,-1],[0,2,-11],126,None),
             ('interior',[.34,.26,-1],[0,7,-27],24,None),
             ('section',[1,0,0],[0,6,-16],56,None),
             ('joinery',[.88,.74,-1],[11.5,0,0],4.6,None)]

    def filters(i):
        x,y,z = tri.mean(1).T
        if i==1:
            return (abs(x)<16)&(z<-16)&(y<11.4)&~np.isin(roles,['kawara','taruki','fascia'])
        if i==2:
            return (abs(x)<17)&(z<12)&(x<11.6)
        if i==3:
            keep = (abs(x-11.5)<1)&(abs(z)<2)&np.isin(roles,['tongue','fork','button','pintle'])
            for role,d in [('fork',.3),('button',.84)]:
                sel = keep&(roles==role)
                tri[sel,:,0] += d*np.sign(x[sel,None]-11.5)
            tri[keep&(roles=='pintle'),:,0] += .78
            return keep
        return np.ones(len(tri),bool)
    compare('setouchi',tri,rgb,views,filters)


if __name__=='__main__':
    main()
