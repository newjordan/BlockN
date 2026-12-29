"""python -m scripts.neringa_plates [--reload]"""
import sys
import numpy as np
from core.architecture.neringa import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(sea='226368',foam='3a8181',flax='ffe8b3',red='ba3022',water='82b6bf',
                  mast='cd8442',partner='854327',dog='da441b',wedge='ffbc33',bench='edac63',
                  stave='94412b',rib='ac542e',keel='e49543',purlin='d39a5c')
    path = OUT/'neringa.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[1,.52,-.62],[0,14,0],123,None),
             ('interior',[.29,.17,-1],[0,9,4],30,(2,-3)),
             ('section',[0,0,-1],[0,23,0],51,(2,0)),
             ('joinery',[.45,.85,-1],[0,8.6,0],6,None)]
    x,y,z = tri.mean(1).T
    def filters(i):
        if i==1:
            return (y<23)|(roles=='mast')
        if i==2:
            return (abs(z)<3)|(roles=='board')
        if i==3:
            keep = (abs(z)<3)&np.isin(roles,['mast','partner','wedge','dog'])
            for role,dx in [('partner',.88),('wedge',.32),('dog',.32)]:
                sel = keep&(roles==role)
                tri[sel,:,0] += np.sign(x[sel])[:,None]*dx
            tri[keep&(roles=='wedge'),:,1] += .55
            return keep
        return np.ones(len(tri),bool)
    compare('neringa',tri,rgb,views,filters)


if __name__=='__main__':
    main()
