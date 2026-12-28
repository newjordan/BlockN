"""python -m scripts.shishinden_plates [--reload]"""
import sys
import numpy as np
from core.architecture.shishinden import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(court='ded3b8',flight='d8a36b',stile='cd622f',runner='ffbb51',web='8b3822',
                  giboshi='318e88',cheek='994326',panel='c4864c',gold='ffcb43',silk='9b1746',
                  veil='399485',tassel='ffae33',dais='a82b21',cord='ffc366',yoke='db3d20',
                  kawara='594536',board='dda268',seat='301b25',ridge='332921')
    path = OUT/'shishinden.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.4,.49,-1],[0,7,-6],121,None),
             ('interior',[.32,.48,-1],[0,5,3],29,(2,-6)),
             ('section',[0,0,-1],[0,12,0],75,(2,2)),
             ('joinery',[1,.52,-.68],[7.75,-1.3,-25.75],2.1,None)]

    def filters(i):
        x,y,z = tri.mean(1).T
        if i==1:
            return (abs(x)<18)&(tri[:,:,1].max(1)<13.3)&(z<14)
        if i==3:
            keep = (x>7)&np.isin(roles,['runner','stile','web','heel','giboshi'])
            face = (roles=='stile')&(x>7.75)
            tri[face,:,0] += .42
            tri[roles=='giboshi',:,1] += .19
            return keep
        return np.ones(len(tri),bool)
    compare('shishinden',tri,rgb,views,filters)


if __name__=='__main__':
    main()
