"""python -m scripts.kasubi_muzibu_plates [--reload]"""
import sys
import numpy as np
from core.architecture.kasubi_muzibu import members, crown
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(earth='b57146',fork='864523',upper='e79033',lower='ad5029',bark='ffe276',
                  ivory='ffeab1',charcoal='322022',henna='b4371b',reed='d5994f',rib='aa5924',
                  palm='edb04e',grass='be8238',straw='efb853',honey='d99a46',rail='6c301a')
    name = 'kasubi_muzibu'
    path = OUT/f'{name}.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,r = reload(path)
    views = [('exterior',[.23,.26,1],[0,7,0],50,None),
             ('interior',[.4,-.12,1],[0,8,0],25,None),
             ('section',[0,0,1],[0,9,0],47,None),
             ('joinery',[.58,.52,1],[0,crown(6),6],3.6,None)]
    x,y,z = tri.mean(1).T.copy()
    def filters(i):
        if i==3:
            keep = (abs(z-6)<.61)&(((abs(x)<.48)&np.isin(r,["fork","bark"]))|((x>-.36)&(x<.84)&(r=="upper"))|((x<.36)&(x>-.84)&(r=="lower")))
            tri[r=='upper',:,1] += .46
            tri[r=='bark',:,0] -= 1.12
            tri[r=='fork',:,1] -= .48
            return keep
        if i==2:
            return (abs(z)<2.42)&(~np.isin(r,['grass','honey','straw'])|(r=='straw')&(abs(x)<1.32)&(abs(z)<1.32))
        if i==1:
            return (z<2)&(~np.isin(r,['grass','honey','straw','earth'])|((r=='straw')&(abs(x)<1.32)&(abs(z)<1.32)))
        return np.ones(len(r),bool)
    compare(name,tri,rgb,views,filters)


if __name__=='__main__':
    main()
