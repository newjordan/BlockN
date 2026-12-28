"""python -m scripts.hakone_yosegi_plates [--reload]"""
import sys
import numpy as np
from core.architecture.hakone_yosegi import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(jade='237574',gold='ffba41',paper='ffeac1',court='839884',hashira='b84122',
                  runner='e74419',cheek='eab267',stop='2a8186',maple='ffd494',walnut='42252a',
                  cherry='c04a27',ash='fff6d0',masu='f49834')
    path = OUT/'hakone_yosegi.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.35,.8,1],[0,11,0],127,None),
             ('interior',[.42,.3,1],[0,4,10],16,None),
             ('section',[1,0,0],[0,19,0],53,None),
             ('joinery',[1,.38,.53],[0,1.32,10],6.7,None)]
    x,y,z = tri.mean(1).T
    def filters(i):
        if i==1:
            return (abs(x)<11)&(z>1)&(z<13)&(y<10)&~np.isin(roles,["kawara","jade","taruki","gold"])
        if i==2:
            return (x<.4)&(abs(x)*.8660254+.5*abs(z)<15)&(abs(z)<15)&(roles!="court")
        if i==3:
            keep = (abs(x)<4.2)&(z>9)&(z<11)&np.isin(roles,['bed','cheek','runner','stop'])
            tri[keep&(roles=='cheek')&(z>10),:,2] += .85
            tri[keep&(roles=='runner'),:,1] += .72
            tri[keep&(roles=='stop')&(x>0),:,0] += .45
            return keep
        return np.ones(len(tri),bool)
    compare('hakone_yosegi',tri,rgb,views,filters)


if __name__=='__main__':
    main()
