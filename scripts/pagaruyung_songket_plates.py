"""python -m scripts.pagaruyung_songket_plates [--reload]"""
import sys
import numpy as np
from core.architecture.pagaruyung_songket import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(court='94a480',gilt='ffbf36',lacquer='af281b',leaf='309083',screen='532c22',
                  ijuk='39414a',coal='31343c',fibre='464953',tip='ffca43',silk='e53124',
                  indigo='194475',fork='a6431a',cruck='c16a30',tongue='eaa567',kusabi='ffcf36')
    path = OUT/'pagaruyung_songket.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.66,.46,-1],[0,16,-6],145,None),
             ('interior',[.56,.24,-1],[2,11,5],19,None),
             ('section',[1,0,0],[0,23,0],52,None),
             ('joinery',[1,.37,-.68],[0,41.4,0],7.2,None)]
    x,y,z = tri.mean(1).T
    def filters(i):
        if i==1:
            return (abs(x-2)<15)&(z>0)&(z<13)&(y>5.84)&(y<24)&~np.isin(roles,['ijuk','coal','fibre'])
        if i==2:
            return (abs(x)<.6)&(abs(z)<15)
        if i==3:
            keep = (abs(x)<.6)&np.isin(roles,['fork','tongue','kusabi'])
            tri[keep&(roles=='tongue')] += [0,1.8,0]
            tri[keep&(roles=='kusabi'),:,2] -= 2.1*np.sign(x[keep&(roles=='kusabi')])[:,None]
            return keep
        return np.ones(len(x),bool)
    compare('pagaruyung_songket',tri,rgb,views,filters)


if __name__=='__main__':
    main()
