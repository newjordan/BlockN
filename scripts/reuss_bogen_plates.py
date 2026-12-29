"""python -m scripts.reuss_bogen_plates [--reload]"""
import sys
import numpy as np
from core.architecture.reuss_bogen import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(capbeam='d88036',pile='924623',drift='ffda51',gold='ffbe43',fir='177065',
                  copper='238e83',lake='3aa5d9',snow='fff7e1',kawara='ab442e',pale='cc823e')
    name = 'reuss_bogen'
    path = OUT/f'{name}.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,r = reload(path)
    views = [('exterior',[.57,.81,-1],[7,7,18],119,None),
             ('interior',[-1,.16,-.06],[5,6.8,.3],14,(0,4)),
             ('section',[-1,0,0],[0,14,0],49,(0,0)),
             ('joinery',[.64,.54,-1],[.65,.68,-4],4.6,None)]
    x,y,z = tri.mean(1).T.copy()
    def filters(i):
        if i==1:
            return (x<22)&(tri[:,:,0].max(1)>4)
        if i==2:
            return (x<6.4)&(tri[:,:,0].max(1)>0)
        if i==3:
            keep = (abs(x)<1)&((r=='capbeam')|((z<-3)&np.isin(r,['pile','drift'])))
            tri[r=='capbeam',:,1] += 1.15
            tri[r=='drift',:,0] += 1.65
            return keep
        return np.ones(len(x),bool)
    compare(name,tri,rgb,views,filters)


if __name__=='__main__':
    main()
