"""python -m scripts.zaanseveld_plates [--reload]"""
import sys
import numpy as np
from core.architecture.zaanseveld import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(head='904825',stock='d99a50',peg='ffbd19',green='176050',tile='be5736',
                  rust='db7950',reed='aa8051',red='bf3218',linen='ffecbb',lath='fff3cb',
                  blade='566778',tooth='bacacf',log='ce8e45',deck='a36a47',mast='854321')
    COLORS.update(canal="497f90",shoe="c26636",gib="17c5b2",race="ebb34b",journal="ffdc51",yoke="a83223",web="42879c",boss="508495",foot="b44422")
    path = OUT/'zaanseveld.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.31,.44,-1],[0,15,2],139,None),
             ('interior',[.52,.48,-1],[0,5,0],17,(2,-5)),
             ('section',[0,0,-1],[0,18,0],41,(2,0)),
             ('joinery',[.56,.66,-1],[1.2,7.7,0],4.6,None)]

    def filters(i):
        x,y,z = tri.mean(1).T
        if i==1:
            return (abs(x)<9)&(abs(z)<9)&(y<9)&(y>0)&~np.isin(roles,["whip","lath","linen","stock","red","green"])
        if i==2:
            return (abs(x)<14)&(z<10)
        if i==3:
            keep = (abs(z)<1)&(y>5)&(x>-2)&(x<3)&np.isin(roles,['yoke','journal','race','shoe','gib','boss','web','stile'])
            tri[keep&(roles=='gib')] += [.45,1,0]
            tri[keep&(roles=='shoe')] += [0,0,-.94]
            return keep
        return np.ones(len(tri),bool)
    compare('zaanseveld',tri,rgb,views,filters)


if __name__=='__main__':
    main()
