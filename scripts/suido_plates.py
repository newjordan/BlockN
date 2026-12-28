"""python -m scripts.suido_plates [--reload]"""
import sys
import numpy as np
from core.architecture import suido
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(pillar='b53318',mast='ac4722',water='2dbfc9',ear='bc4622',lap='daa059',
                  lock='ffcf15',heel='daa059',lining='e8973a',shore='bc713c',rail='ab2718')
    path = OUT/'suido.glb'
    if '--reload' not in sys.argv:
        export(path,suido.members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.64,.49,-1],[0,19,0],132,None),
             ('interior',[.48,.76,-1],[56,32,0],21,(2,-7)),
             ('section',[1,.17,-.22],[0,16,0],37,None),
             ('joinery',[.63,.49,-1],[0,20.4,-3.5],4.4,None)]

    def filters(i):
        x,y,z = tri.mean(1).T
        if i==1:
            return (y<36)&(y>18)
        if i==2:
            return (abs(x)<3.1)&~np.isin(roles,["lining","water","rail","shore"])
        if i==3:
            keep = (abs(x)<3)&(abs(y-20)<1.2)&(z<0)&np.isin(roles,['lap','heel','shoe','ear','lock'])
            tri[roles=="lock",:,2] -= 1.37
            tri[(roles=="ear")&(z<-3.5),:,1] -= .86
            tri[roles=='ear',:,2] += .34*np.sign(z[roles=='ear',None]+3.5)
            tri[roles=='shoe',:,1] -= .22
            return keep
        return np.ones(len(tri),bool)
    compare('suido',tri,rgb,views,filters)


if __name__=='__main__':
    main()
