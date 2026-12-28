"""python -m scripts.toyama_glass_plates [--reload]"""
import sys
import numpy as np
from core.architecture.toyama_glass import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(socket="af4f25",pintle="ffb330",copper="c56135",strap="4e3734",
                  fire="ff9614",clay="803729",jade="28a694",sea="28779a",ice="90dbdf",
                  gold="ffaf38",red="af2619",plate="e29240")
    path = OUT/'toyama_glass.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.48,.68,1],[0,11,0],101,None),
             ('interior',[-.64,.38,1],[0,5,1],21,None),
             ('section',[1,0,0],[0,17,0],41,None),
             ('joinery',[1,.72,.54],[-2.2,6.9,2],4.6,None)]
    x,y,z = tri.mean(1).T
    def filters(i):
        if i==1:
            return (abs(x)<11)&(z>-11)&(z<8)&(y<15)
        if i==2:
            return (x<.1)&(x>-12)&(abs(z)<12)
        if i==3:
            keep = (abs(x)<5)&(abs(z)<6)&np.isin(roles,['socket','pintle'])
            k = keep&(roles=='socket')
            tri[k,:,2] += np.where(tri[k,:,2].max(1)[:,None]>2.00001,1,-1)*.83
            return keep
        return np.ones(len(tri),bool)
    compare('toyama_glass',tri,rgb,views,filters)


if __name__=='__main__':
    main()
