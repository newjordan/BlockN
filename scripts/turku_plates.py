"""python -m scripts.turku_plates [--reload]"""
import sys
import numpy as np
from core.architecture.turku import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(shingle='963826',slate='ba5130',copper='43877c',vane='ffcc43',water='496c83',
                  rail='944623',fork='e69947',eye='ffcd56',yarn='fff2a1',hemp='fff4b2',
                  tie='da8b50',king='ba5935',belt='f2c578',post='863522',lath='e3b26e',
                  rafter='bd733d',brace='d1894a',knee='c27b42',board='b58960')
    path = OUT/'turku.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[1,.54,-1],[0,10,-4],123,None),
             ('interior',[.46,.72,-1],[0,3,0],20,None),
             ('section',[0,0,-1],[0,11,0],42,None),
             ('joinery',[.44,.4,-1],[0,1.3,0],3.9,None)]

    original = tri.copy()
    def filters(i):
        tri[:] = original
        x,y,z = tri.mean(1).T
        if i==1:
            keep = (tri[:,:,0].max(1)<6)&(tri[:,:,0].min(1)>-6)&(tri[:,:,2].max(1)>-7)&(tri[:,:,1].min(1)<9)&(roles!="water")
            keep |= (np.isin(roles,["board","joist"]))&(abs(x)<6)&(z>-7)
            tri[keep,:,1] = np.minimum(tri[keep,:,1],9)
            tri[keep,:,2] = np.maximum(tri[keep,:,2],-7)
            return keep
        if i==2:
            keep = tri[:,:,2].max(1)>-.2
            tri[keep,:,2] = np.maximum(tri[keep,:,2],-.2)
            return keep
        if i==3:
            keep = (abs(x)<2)&np.isin(roles,['rail','fork','eye'])
            tri[keep&(roles=='rail'),:,2] = np.clip(tri[keep&(roles=='rail'),:,2],-1.3,1.4)
            tri[keep&(roles=='eye')] += [0,.35,0]
            return keep
        return np.ones(len(tri),bool)
    compare('turku',tri,rgb,views,filters)


if __name__=='__main__':
    main()
