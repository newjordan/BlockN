"""python -m scripts.curonian_rasos_plates [--reload]"""
import sys
import numpy as np
from core.architecture.curonian_rasos import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(sunward='ef892e',moonward='b53e21',peg='16f3b3',rib='ce7c36',
                  amber='ffac10',ray='ffda48',lagoon='347388',jade='297472',sea='26555a',
                  copper='32817b',reed='984826',paint='f6be64',deck='b57745',mast='74301c')
    name = 'curonian_rasos'
    path = OUT/f'{name}.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,r = reload(path)
    views = [('exterior',[.74,.44,-1],[0,10,0],78,None),
             ('interior',[.16,.12,-1],[0,14,17],34,None),
             ('section',[0,0,-1],[0,13,0],39,(2,-.05)),
             ('joinery',[.58,.73,-1],[0,26,0],3.5,None)]
    x,y,z = tri.mean(1).T.copy()
    def filters(i):
        if i==1:
            return (z>0)&~np.isin(r,['sea','jade','copper','lath','packer','lagoon'])
        if i==2:
            return ((abs(z)<4)&(r!='lagoon')) | (r=='plate') | ((r=='beam')&(y<1))
        if i==3:
            keep = (abs(z)<1)&(abs(x)<1)&np.isin(r,['sunward','moonward','peg'])
            tri[r=='moonward',:,1] += .95
            tri[r=='peg',:,1] -= 1.1
            return keep
        return np.ones(len(x),bool)
    compare(name,tri,rgb,views,filters)


if __name__=='__main__':
    main()
