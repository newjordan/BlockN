"""python -m scripts.patan_plates [--reload]"""
import sys
import numpy as np
from core.architecture.patan import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(court="b68060",brick="a84627",jali="db9057",kawara="be5b34",reed="699246",cane="b9b34e",binding="dd2821",red="de2315",fringe="ed6721",gilt="ffbb24",tusk="ffbc23",felloe="bf4019",spoke="dc9347",packer="8b4421",shoe="41251f",deck="daa963")
    path = OUT/'patan.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[1,.46,.36],[0,14,0],86,None),
             ('interior',[.56,.46,1],[0,6,0],14,None),
             ('section',[0,0,1],[0,17,0],42,(2,0)),
             ('joinery',[.54,.45,1],[3,4.4,4.25],2.9,None)]

    def filters(i):
        x,y,z = tri.mean(1).T
        if i==1:
            return (abs(x)<6)&(abs(z)<5.1)&np.isin(roles,['deck','post','lintel','red','gilt','fringe'])&(y<10)&((z<2.5)|(roles=='deck'))
        if i==2:
            return (abs(x)<17)&(abs(z)<6)
        if i==3:
            angle = np.arctan2(tri[:,:,0]-3,tri[:,:,1]-2.46)
            keep = (z>3.8)&(z<4.7)&np.isin(roles,['spoke','felloe','tusk','packer','shoe'])
            keep &= (abs(angle-np.where(roles=='shoe',np.pi/12,0)[:,None])<.263).all(1)
            tri[keep&(roles=='tusk')] += [0,0,.85]
            tri[keep&(roles=='shoe')] += [.26,.62,0]
            tri[keep&(roles=='packer')] += [0,.19,0]
            return keep
        return np.ones(len(tri),bool)
    compare('patan',tri,rgb,views,filters)


if __name__=='__main__':
    main()
