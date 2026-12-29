"""python -m scripts.riga_daina_plates [--reload]"""
import sys
import numpy as np
from core.architecture.riga_daina import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(fork="ad4428",slider="e89947",tusk="ffca24",pine="e5b677",honey="ce8b46",
                  arch="8d4222",wine="982136",ivory="fff8d9",green="819771",riser="bca080",
                  bench="f6c675",back="9a4629",pipe="df9146",choir="b47142",arm="b96629",step="ebc796")
    path = OUT/'riga_daina.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.42,.64,-1],[0,11,-15],122,None),
             ('interior',[.65,-.19,-1],[0,16,4],44,(2,-6)),
             ('section',[-1,0,0],[0,15,0],44,(0,0)),
             ('joinery',[.8,.63,-1],[0,22.8,0],5.9,None)]
    x,y,z = tri.mean(1).T
    def filters(i):
        if i==3:
            keep = (abs(x)<2)&np.isin(roles,['fork','slider','tusk'])
            tri[keep&(roles=='slider')] += [0,1.32,0]
            tri[keep&(roles=='tusk')] += [2.15,0,0]
            return keep
        if i==2:
            return (abs(x)<5)&(abs(z)<20)
        if i==1:
            return (abs(x)<17)&(z<19)&(roles!="green")
        return np.ones(len(tri),bool)
    compare('riga_daina',tri,rgb,views,filters)


if __name__=='__main__':
    main()
