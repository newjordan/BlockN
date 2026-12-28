"""python -m scripts.dashi_plates [--reload]"""
import sys
import numpy as np
from core.architecture.dashi import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    COLORS.update(hub='b95219',peg='ffd536',head='ffc020',iron='242332',spoke='e49d48',
                  indigo='244294',scarlet='d52a14',jade='008375',gold='fdb32c',mask='fff3de',
                  silk='fff4ce',guide='ba3413',stile='eb9734',dog='fed428',rail='ac2811',
                  terrace='99908a',cheek='ac2e11',stage='dca06a',seat='c1844f')
    path = OUT/'dashi.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.44,.44,-1],[0,13,-11],89,None),
             ('interior',[.45,.24,-1],[0,11.5,-40],28,(2,-43.5)),
             ('section',[0,0,-1],[0,12,-40],27,(2,-40)),
             ('joinery',[1,.45,-.65],[4,2,-43],5,None)]

    def filters(i):
        x,y,z = tri.mean(1).T
        if i==3:
            tri[np.isin(roles,['peg','head']),:,1] += 1.05
            tri[roles=="axle",:,0] = np.maximum(2.5,tri[roles=="axle",:,0])
            return (x>0)&(x<6)&(z<-40)&np.isin(roles,['hub','peg','head','prong','axle','end','iron','spoke','felloe'])&(y<5)
        if i:
            return (z<-34)&(abs(x)<6)
        return np.ones(len(tri),bool)
    compare('dashi',tri,rgb,views,filters)


if __name__=='__main__':
    main()
