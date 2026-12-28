"""python -m scripts.capecoast_plates [--reload]"""
import sys
import numpy as np
from core.architecture.capecoast import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(green='12865a',gold='ffbf32',red='c73621',reed='ad622d',straw='d99343',
                  bed='b9602c',dog='edac61',key='16bda4',blue='245584',ivory='ffe9be',arch='cc762c')
    path = OUT/'capecoast.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.43,.48,-1],[0,9,-3],72,None),
             ('interior',[.27,.24,-1],[0,7,-4],23,None),
             ('section',[0,0,-1],[0,11,0],56,None),
             ('joinery',[.42,.68,-1],[3.5,.72,-7],4.7,None)]

    def filters(i):
        x,y,z = tri.mean(1).T
        if i==1:
            return (z>-5)&(abs(x)<8.15)&(y<19)
        if i==2:
            keep = tri[:,:,2].max(1)>1.95
            tri[keep,:,2] = np.maximum(tri[keep,:,2],1.95)
            return keep
        if i==3:
            keep = (abs(x-3.5)<2.1)&(abs(z+7)<.5)&np.isin(roles,['bed','dog','key'])
            tri[keep&(roles=='dog')] += [0,.47,0]
            tri[keep&(roles=='key')] += [0,1.12,0]
            return keep
        return np.ones(len(tri),bool)
    compare('capecoast',tri,rgb,views,filters)


if __name__=='__main__':
    main()
