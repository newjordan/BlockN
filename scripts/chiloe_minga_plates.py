"""python -m scripts.chiloe_minga_plates [--reload]"""
import sys
import numpy as np
from core.architecture.chiloe_minga import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(cap='bb5728',heel='ffbd69',tusk='df2618',mast='743721',rib='b34418',
                  stringer='a56024',cream='ffdfac',honey='ecac50',sea='127384',blue='115499',
                  slate='234356',fog='59778a',glass='ffab39',gold='ffc331',runner='ac2114',
                  deck='b78656',seat='b65a23',flame='ffda72',plate='ffe499')
    name = 'chiloe_minga'
    path = OUT/f'{name}.glb'
    if '--reload' not in sys.argv:
        export(path,members,emission={'flame':[1,.4,.03]})
    tri,rgb,r = reload(path)
    views = [('exterior',[.92,.56,-1],[0,16,-7],102,None),
             ('interior',[.105,.08,-1],[0,11,9],30,None),
             ('section',[0,0,-1],[0,13,0],37,None),
             ('joinery',[.63,.47,1],[9.4,11.35,2],6.4,None)]
    x,y,z = tri.mean(1).T.copy()
    def filters(i):
        if i==3:
            tri[r=='heel'] += [0,2.25,0]
            tri[r=='tusk'] += [0,0,1.6]
            return np.isin(r,['cap','heel','tusk','mast'])&(abs(x-9.4)<1.1)&(abs(z-2)<1)&(y>6)
        if i==1:
            return (z>=0)&(y>=-.4)&~np.isin(r,['slate','kawara','fog','rafter'])
        if i==2:
            return (z>0)&(z<4)&(y>=-.99)
        return np.ones(len(x),bool)
    compare(name,tri,rgb,views,filters)


if __name__=='__main__':
    main()
