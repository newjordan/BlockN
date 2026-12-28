"""python -m scripts.petajavesi_crib_plates [--reload]"""
import sys
import numpy as np
from core.architecture.petajavesi_crib import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(pine='ba653d',log='a7492a',gold='ffd78b',jade='46908f',kawara='344a61',
                  key='ffc443',lip='ee8953',beam='854122',shoe='388a92',post='733520',rib='e0a450')
    path = OUT/'petajavesi_crib.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.68,.42,-1],[0,16,0],87,None),
             ('interior',[.17,-.29,-1],[0,13,9],30,None),
             ('section',[0,0,-1],[0,22,0],86,None),
             ('joinery',[1,.73,.45],[7.07,21.8,7.07],10,None)]
    x,y,z = np.repeat(tri.reshape(-1,36,3).mean(1),12,axis=0).T

    def filters(i):
        if i==1:
            return (z>0.1)&(abs(x)<15)&(y>.8)
        if i==2:
            return (z>-.3)&(z<10.1)
        if i==3:
            keep = (x>0)&(z>0)&(abs(x-z)<(x+z)*np.tan(np.pi/8))&np.isin(roles,['beam','shoe','lip','key'])
            tri[(y>22)&(roles!='key'),:,1] += 1.35
            tri[roles=='key',:,1] -= 2.2
            for axis in (0,2):
                mask = roles=='lip'
                tri[mask,:,axis] += np.sign(x[mask,None]+z[mask,None]-10*np.sqrt(2))*.72
            return keep
        return np.ones(len(tri),bool)
    compare('petajavesi_crib',tri,rgb,views,filters)


if __name__=='__main__':
    main()
