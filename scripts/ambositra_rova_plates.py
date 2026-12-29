"""python -m scripts.ambositra_rova_plates [--reload]"""
import sys
import numpy as np
from core.architecture.ambositra_rova import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(clay="aa5c38",earth="cb7649",rose="8b2632",ledger="a85427",drift="ffce47",
                  gold="f3ae47",amber="ed8731",rust="a42c18",ink="352434",copper="78403a",bark="502d30")
    name = "ambositra_rova"
    path = OUT/f'{name}.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,r = reload(path)
    views = [('exterior',[.48,.72,-1],[0,15,0],126,None),
             ('interior',[.48,.42,-1],[0,14,23],18,(2,18)),
             ('section',[1,0,0],[0,30,25],57,(0,0)),
             ('joinery',[.81,.85,-1],[0,11,18],6,None)]
    x,y,z = tri.mean(1).T.copy()
    def filters(i):
        if i==3:
            keep = (z>15)&(z<20)&(abs(x)<2)&(abs(y-11)<1.2)&np.isin(r,['rose','ledger','drift'])
            tri[keep&(r=='rose'),:,1] += .76
            tri[keep&(r=='drift'),:,1] -= 1.28
            return keep
        if i in (1,2):
            return (abs(x)<17)&(z>12)&((y<16) if i==1 else True)
        return np.ones(len(x),bool)
    compare(name,tri,rgb,views,filters)


if __name__=='__main__':
    main()
