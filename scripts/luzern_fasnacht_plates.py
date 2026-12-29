"""python -m scripts.luzern_fasnacht_plates [--reload]"""
import sys
import numpy as np
from core.architecture.luzern_fasnacht import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(red='c43227',ochre='ec702c',cream='ffe4ac',gold='ffb928',horn='ebad62',
                  slate='32536b',blue='468391',fork='cc7033',tongue='25978e',drawbar='ffbf16',
                  mast='984121',king='ae5228',rafter='de984f',strut='e0a452',tie='a85626')
    path = OUT/'luzern_fasnacht.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.38,.43,1],[0,15,-6],193,None),
             ('interior',[.35,.29,-1],[0,15,0],42,(2,-12.4)),
             ('section',[0,0,-1],[0,17,0],40,(2,-.4)),
             ('joinery',[1,.82,.68],[0,18.4,0],5,None)]
    x,y,z = tri.mean(1).T.copy()
    def filters(i):
        if i==1:
            return (abs(x)<16.1)&(z<29)
        if i==2:
            return (abs(x)<16.1)&(z<12)&(z>-6.4)
        if i==3:
            keep = (abs(x)<1)&(abs(z)<5)&np.isin(roles,['fork','tongue','drawbar'])
            tri[keep&(roles=='tongue')] += [0,.6,.85]
            for s in (-1,1):
                tri[keep&(roles=='drawbar')&(z*s>0)] += [s*1.45,0,0]
            return keep
        return np.ones(len(x),bool)
    compare('luzern_fasnacht',tri,rgb,views,filters)


if __name__=='__main__':
    main()
