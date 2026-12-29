"""python -m scripts.kartli_deda_plates [--reload]"""
import sys
import numpy as np
from core.architecture.kartli_deda import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(mother="aa552e",lower="ffa143",upper="ffda75",pin="16deca",crib="aa5d32",lapis="16758a",clay="bd3d27",ochre="f68a29",gilt="ffcd58",walnut="85432a",rust="ba3722",table="e29958",deck="ce874d",fire="ff7214",coal="39485b",ground="667154")
    name = "kartli_deda"
    path = OUT/f'{name}.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,r = reload(path)
    views = [('exterior',[.54,.67,-1],[0,8,-7],104,None),
             ('interior',[.25,.3,-1],[0,11,2],38,(2,-8)),
             ('section',[0,0,-1],[0,13,0],37,(2,-.01)),
             ('joinery',[-.85,.55,-1],[-13.2,11,-13.2],7,None)]
    x,y,z = tri.mean(1).T.copy()
    def filters(i):
        if i in (1,2):
            return (abs(x)<17)&(abs(z)<17)&(r!='ground')
        if i==3:
            tri[r=='upper'] += [0,2,0]
            tri[r=='pin'] += [-2,1,0]
            return (x<0)&(x>-16)&(z<0)&(z>-16)&np.isin(r,['mother','upper','lower','pin'])
        return np.ones(len(x),bool)
    compare(name,tri,rgb,views,filters)


if __name__=='__main__':
    main()
