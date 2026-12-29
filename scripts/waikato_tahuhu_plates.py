"""python -m scripts.waikato_tahuhu_plates [--reload]"""
import sys
import numpy as np
from core.architecture.waikato_tahuhu import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(fork="9c321f",heel="ed993d",nose="bc632b",cotter="ffdf45",heart="64211e",
                  shell="fff3cb",ochre="b92516",end="791c17",ink="201722",lining="b35425",
                  reed="ae7239",rush="b67c43",flax="956132",grass="597643",court="a8a259",
                  amber="da8944",mat="ebbe74",rib="aa2516")
    name = 'waikato_tahuhu'
    path = OUT/f'{name}.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,r = reload(path)
    views = [('exterior',[.22,.51,-1],[0,7,1],168,None),
             ('interior',[.32,.42,-1],[0,10,34],54,(2,8)),
             ('section',[0,0,-1],[0,13,28],46,(2,20)),
             ('joinery',[1,.68,-.54],[0,22,21.6],18,None)]
    x,y,z = tri.mean(1).T.copy()
    def filters(i):
        if i==3:
            tri[r=='cotter',:,0] += 5
            tri[r=='nose',:,1] += 4
            tri[r=='fork',:,1] -= 2.5
            return (abs(z-21.6)<6.41)&((r=="heel")&(z<24)|(r=="nose")&(z>19)|np.isin(r,["fork","cotter"]))
        if i==1:
            return (abs(x)<21)&(y<18)&~np.isin(r,['reed','rush','flax','grass','court'])
        if i==2:
            return (abs(x)<21)&(z<30)&~np.isin(r,['grass','court'])
        return np.ones(len(r),bool)
    compare(name,tri,rgb,views,filters)


if __name__=='__main__':
    main()
