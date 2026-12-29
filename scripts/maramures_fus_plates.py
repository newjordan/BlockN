"""python -m scripts.maramures_fus_plates [--reload]"""
import sys
import numpy as np
from core.architecture.maramures_fus import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(grass='85965c',rise='bf4721',fall='f3ac51',wedge='ffdb39',twist='dc843b',shoe='a34324',screen='ffd476',rib='ab5837',linen='fff1bb',madder='db3221',seat='ce7935',floor='a05429',snow='cbdce4',silver='95a8b2',ash='819299',smoke='687582',copper='267575',
                  gold='ffc640',bronze='e09332',spruce='b66131',honey='d5823e',deck='85472b',
                  rail='b34424',post='954528',trim='c5361b')
    name = 'maramures_fus'
    path = OUT/f'{name}.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,r = reload(path)
    views = [('exterior',[.45,.35,-1],[0,29,0],106,None),
             ('interior',[1,.39,-.55],[12,4,-6],23,None),
             ('section',[0,0,-1],[0,35,0],85,(2,0)),
             ('joinery',[.75,.55,-1],[0,20.5,-5.5],4.2,None)]
    x,y,z = tri.mean(1).T.copy()
    def filters(i):
        if i==3:
            keep = (abs(x)<4)&(abs(y-20.5)<4)&(z<0)&np.isin(r,['rise','fall','wedge'])
            tri[keep&(r=='fall'),:,2] += 1.05
            tri[keep&(r=='wedge'),:,2] -= 1.68
            return keep
        if i==1:
            return (z>-15)&(x<19)&(x>-1)&(tri[:,:,1].min(1)<9.5)&~np.isin(r,["grass","ash","silver","smoke","rafter"])
        if i==2:
            return (tri[:,:,2].min(1)<9)&(r!="grass")
        return np.ones(len(x),bool)
    compare(name,tri,rgb,views,filters)


if __name__=='__main__':
    main()
