"""python -m scripts.sanjiang_yu_plates [--reload]"""
import sys
import numpy as np
from core.architecture.sanjiang_yu import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(arm='dc8c41',comb='a44022',lock='16cbbb',gold='ffc239',hide='ffda87',
                  stave='b1281c',hand='c74422',screen='efa953',warp='dc8431',weft='f2a630',
                  band='ac3020',rib='e6a552',brace='d9924b',rail='e6ac68',deck='b77539')
    name = 'sanjiang_yu'
    path = OUT/f'{name}.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,r = reload(path)
    x,y,z = (tri.min(1)+tri.max(1)).T/2
    views = [('exterior',[1.34,.63,-1],[0,18,0],107,None),
             ('interior',[.7,.23,-1],[2,15,0],17,None),
             ('section',[0,0,-1],[0,23,0],51,None),
             ('joinery',[.59,.72,-1],[3,6.9,-3.8],4,None)]
    def filters(i):
        if i==3:
            top = np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0])[:,1]>0
            mask = (tri[:,:,1].max(1)<6.121)&((y<6.119)|top)&np.isin(r,["arm","comb","lock"])
            tri[r=='comb',:,1] += .83
            tri[r=='lock',:,1] += 1.94
            return mask
        if i==2:
            return ((abs(x)<15)|np.isin(r,["deck","span","kawara","tie","king"])&(abs(x)<21))&(tri[:,:,2].min(1)<2.1)&(tri[:,:,2].max(1)>-.1)
        if i==1:
            return (x<10)&(z>-2.4)&(y<18.2)
        return np.ones(len(x),bool)
    compare(name,tri,rgb,views,filters)


if __name__=='__main__':
    main()
