"""python -m scripts.chua_plates [--reload]"""
import sys
import numpy as np
from core.architecture.chua import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(screen="ffe1ac",dragon='a5351f',post='bd3920',crest='f19a27',jade='179f83',gold='ffce52',
                  cotter='ffb829',king='be502a',cheek='a56d40',fork='bd542e',foot='873e25',
                  water='387888',light='ff7042',silk='d63550',kawara='39706e',fascia='cf4c28')
    path = OUT/'chua.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.52,.39,-1],[0,4,0],104,None),
             ('interior',[1,.62,-.56],[22,1.7,0],16,(0,17)),
             ('section',[0,0,-1],[0,7,0],39,(2,0)),
             ('joinery',[.66,.56,-1],[0,-.7,-5],4.8,None)]

    def filters(i):
        x,y,z = tri.mean(1).T
        if i==1:
            return ~np.isin(roles,["kawara","taruki"])&(x>12)&(x<28)&(abs(z)<4.6)
        if i==2:
            return ((z<4.5)|np.isin(roles,["board","sleeper","bolster"]))&(roles!='water')
        if i==3:
            tri[roles=='cotter',:,2] -= 1.25
            tri[roles=='foot',:,1] -= .45
            return np.isin(roles,['fork','king','foot','cotter','cheek','tie'])&(z<0)&(abs(x)<11)&~((roles=='cheek')&(z<-5))
        return np.ones(len(tri),bool)
    compare('chua',tri,rgb,views,filters)


if __name__=='__main__':
    main()
