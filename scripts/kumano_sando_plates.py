"""python -m scripts.kumano_sando_plates [--reload]"""
import sys
import numpy as np
from core.architecture.kumano_sando import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(gold='ffc344',scarlet='d83013',hashira='bf351d',court='786353',
                  water='287083',fall='86cbdc',foam='e6ffff',ogi='da4922',saddle='fbb633',
                  keta='193e36',masu='ffe7bb',pad='917f70')
    path = OUT/'kumano_sando.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.46,.77,-1],[0,32,44],139,None),
             ('interior',[.42,.19,-1],[0,4,2],16,(2,-4)),
             ('section',[-1,0,0],[0,16,0],38,(0,-1)),
             ('joinery',[.69,.74,-1],[3,6.93,-7],5,None)]
    x,y,z = tri.mean(1).T
    def filters(i):
        if i==1:
            return (abs(x)<10)&(z<10)&(y<9.6)
        if i==2:
            return (tri[:,:,0].min(1)<6)&(z<10)&(roles!='court')
        if i==3:
            keep = (x>1)&(x<5)&(z<0)&(y<8)&np.isin(roles,['ogi','saddle','masu'])
            tri[keep&(roles=='saddle')] += [0,1,0]
            tri[keep&(roles=='masu')] -= [0,.42,0]
            return keep
        return np.ones(len(tri),bool)
    compare('kumano_sando',tri,rgb,views,filters)


if __name__=='__main__':
    main()
