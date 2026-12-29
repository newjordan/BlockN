"""python -m scripts.punakha_utse_plates [--reload]"""
import sys
import numpy as np
from core.architecture.punakha_utse import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(root='ae4824',elbow='df8b38',beak='b72d20',butterfly='47ccb5',gold='ffc74a',
                  river='418393',jade='309982',red='962422',vermilion='bc3922',shake='563641',mast='b44324')
    name = 'punakha_utse'
    path = OUT/f'{name}.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,r = reload(path)
    views = [('exterior',[.48,.43,-1],[0,16,0],128,None),
             ('interior',[.35,.32,-1],[0,17,7],16,(2,1)),
             ('section',[0,0,-1],[0,29,0],67,(2,0)),
             ('joinery',[1,.56,-.45],[1,16,-12.4],4.9,None)]
    x,y,z = tri.mean(1).T.copy()
    def filters(i):
        if i==1:
            return (tri[:,:,2].max(1)>1)&(abs(x)<14)&(z<16)&(y<20.01)&(y>14.99)
        if i==2:
            return (tri[:,:,2].max(1)>0)&(tri[:,:,2].min(1)<15)&(abs(x)<19)
        if i==3:
            keep = (abs(x-1)<.3)&(z<-10)&(abs(y-15.5)<.51)&np.isin(r,['root','elbow','beak','butterfly'])
            tri[r=='elbow',:,1] += .56
            tri[r=='beak',:,1] += 1.12
            tri[r=='butterfly',:,0] += .9
            tri[r=='butterfly',:,1] += np.where(y[r=='butterfly']>15.5,.84,.28)[:,None]
            return keep
        return np.ones(len(x),bool)
    compare(name,tri,rgb,views,filters)


if __name__=='__main__':
    main()
