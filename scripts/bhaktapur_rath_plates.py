"""python -m scripts.bhaktapur_rath_plates [--reload]"""
import sys
import numpy as np
from core.architecture.bhaktapur_rath import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(drawbar='ad512b',axletree='e59648',tusk='19b899',gold='ffca40',red='c32a20',
                  blue='224a85',brick='ac6342',kawara='82422f',jali='412123',post='ab4524',felloe='522619')
    name = "bhaktapur_rath"
    path = OUT/f'{name}.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,r = reload(path)
    views = [('exterior',[.39,.39,-1],[0,14,19],102,None),
             ('interior',[.28,.23,-1],[0,6,-14],12,(2,-14.5)),
             ('section',[-1,0,0],[0,20,26],96,(0,0)),
             ('joinery',[.7,1,-1],[2.4,1.85,-16],4,None)]
    x,y,z = tri.mean(1).T.copy()
    def filters(i):
        if i==3:
            tri[r=='tusk'] += [0,1,0]
            tri[r=='drawbar'] += [1.55,0,0]
            return np.isin(r,['drawbar','axletree','tusk']) & (abs(x)<4) & (z<-10)
        if i==2:
            return (abs(x)<5)|(z>14)|(r=="brick")
        return np.ones(len(x),bool)
    compare(name,tri,rgb,views,filters)


if __name__=='__main__':
    main()
