"""python -m scripts.teppo_plates"""
import numpy as np
from core.architecture.teppo import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    COLORS.update(fork='bf4727',pin='23cca4',lever='f9bb55',stoplog='e19448',
                  walk='daac7a',lining='837568',hinoki='ecbd87',mast='ab4026',
                  tie='237767',rafter='9a5941',rope='ffdb91',rail='bd3823')
    path = OUT/'teppo.glb'
    export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[-.73,.68,-1],[0,1,0],93,None),
             ('interior',[-1,.47,-.6],[-1,4,0],16,(2,-4)),
             ('section',[-1,0,0],[-2,3,0],23,(0,-2)),
             ('joinery',[-.56,.62,-1],[-2,6.2,-2.5],3.6,None)]

    def filters(i):
        x,y,z = tri.mean(1).T
        if i==1:
            return (x>-9)&(x<9)&(y<8.5)
        if i==2:
            return (x<2)&(y>-8)
        if i==3:
            keep = (z<0)&(abs(x)<10)&np.isin(roles,['fork','lever','pin'])
            tri[keep&(roles=='pin'),:,2] -= 1.05
            tri[keep&(roles=='lever'),:,1] += .72
            tri[keep&(roles=='fork'),:,2] += .28*np.sign(z[keep&(roles=='fork'),None]+2.5)
            return keep
        return np.ones(len(tri),bool)
    compare('teppo',tri,rgb,views,filters)


if __name__=='__main__':
    main()
