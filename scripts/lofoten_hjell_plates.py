"""python -m scripts.lofoten_hjell_plates [--reload]"""
import sys
import numpy as np
from core.architecture.lofoten_hjell import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(spruce="dfa059",heart="ac592c",peg="eb2c13",ridge="ffcf70",rail="6d351f",
                  deck="b47949",sea="265979",red="ba2422",ochre="e47427",slate="283445",
                  tail="ac8447",cod="f6d89e",twine="e64b21",wind="954225")
    name = "lofoten_hjell"
    path = OUT/f'{name}.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,r = reload(path)
    views = [('exterior',[.49,.59,-1],[0,3,4],162,None),
             ('interior',[.26,.15,-1],[0,9,6],24,(2,-2)),
             ('section',[0,0,-1],[0,10,0],34,(2,-3)),
             ('joinery',[.64,.35,-1],[0,22,-.7],4.5,None)]
    x,y,z = tri.mean(1).T.copy()
    def filters(i):
        if i==3:
            keep = (abs(x)<13)&(abs(z)<3)&np.isin(r,['spruce','heart','peg'])
            tri[keep&(r=='peg'),:,2] -= 1.8
            tri[keep&(r=='heart'),:,2] -= .56
            tri[keep&(r=='spruce'),:,2] += .56
            return keep
        if i==2:
            return (abs(x)<13)&(z<3)
        if i==1:
            return (abs(x)<13)&(z<27)&~((x>0)&np.isin(r,['cod','tail','twine']))
        return np.ones(len(x),bool)
    compare(name,tri,rgb,views,filters)


if __name__=='__main__':
    main()
