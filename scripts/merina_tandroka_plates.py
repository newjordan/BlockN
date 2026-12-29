"""python -m scripts.merina_tandroka_plates [--reload]"""
import sys
import numpy as np
from core.architecture.merina_tandroka import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(earth="99704d",clay="ae5232",gablewood="c05b32",fork='b74c25',blade='e59347',pin='22ac95',key='ffcc42',gold='ffce42',
                  red='ed421f',blue='25518a',hay='e2a456',reed='d49241',ochre='bb7233',deck='a65d30')
    name = "merina_tandroka"
    path = OUT/f'{name}.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,r = reload(path)
    views = [('exterior',[.46,.43,-1],[0,16,0],106,None),
             ('interior',[.14,.24,-1],[0,10,19],21,(2,12)),
             ('section',[0,0,-1],[0,22,0],48,(2,0)),
             ('joinery',[.78,.36,-1],[0,37.4,-10],6,None)]
    x,y,z = tri.mean(1).T.copy()
    def filters(i):
        if i==2:
            return abs(x)<12
        if i==3:
            tri[r=="blade"] += [0,0,1.9]
            tri[r=="pin"] -= [0,0,1.85]
            return (abs(z+10)<.6)&(abs(x)<8)&np.isin(r,["fork","blade","pin"])
        return np.ones(len(x),bool)
    compare(name,tri,rgb,views,filters)


if __name__=='__main__':
    main()
