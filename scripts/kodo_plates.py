"""python -m scripts.kodo_plates [--reload]"""
import sys
import numpy as np
from core.architecture.kodo import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(leaf='c74923',hub='732819',drive='ffbd48',crank='c54619',rod='ffae32',
                  drivekey='ffc433',pin='f6da75',capnut='4c6166',rail='dd5528',ring='72271e',
                  baluster='ee9e42',bronze='428675',link='daa652',spire='ffb938',vent='e8aa41')
    path = OUT/'kodo.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.36,.37,-1],[0,16,0],114,None),
             ('interior',[.41,.24,-1],[0,12,0],29,(2,-3)),
             ('section',[0,0,-1],[30,20,-4],46,(2,-4)),
             ('joinery',[1,.35,.72],[31.98,15.38,-9.62],3.25,None)]

    def filters(i):
        x,y,z = tri.mean(1).T
        if i==1:
            return (abs(x)<17)&(y>0)
        if i==2:
            return x>19
        if i==3:
            keep = (x>31)&(x<32.1)&(abs(y-15.2)<1.8)&(abs(z+9.5)<.7)&np.isin(roles,['drivekey','drive','crank','pin','capnut','rod','journal'])
            tri[roles=='drivekey',:,1] += .32
            tri[roles=='rod',:,0] += .25
            tri[roles=='capnut',:,0] += .41
            return keep
        return np.ones(len(tri),bool)
    compare('kodo',tri,rgb,views,filters)


if __name__=='__main__':
    main()
