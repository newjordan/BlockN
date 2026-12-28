"""python -m scripts.aotearoa_plates [--reload]"""
import sys
import numpy as np
from core.architecture.aotearoa import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(earth='697c55',pillar='a73521',reed='c08c4d',straw='dba965',
                  barge='be3923',shell='fff2cd',ink='282327',weave='ebaa48',
                  stripe='e8b965',stem='af2b18',curl='f7cd74',heel='a44426',
                  nose='db8b36',flax='ffda85',principal='ba5533',strut='f0ae52')
    path = OUT/'aotearoa.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.31,.51,-1],[0,6,1],148,None),
             ('interior',[.14,.18,-1],[0,12,10],47,None),
             ('section',[0,0,-1],[0,12,0],47,None),
             ('joinery',[1,.65,-.48],[0,2.6,-37],5.4,None)]
    x,y,z = tri.mean(1).T
    stock = tri.copy()
    def filters(i):
        if i==1:
            keep = (tri[:,:,2].max(1)>-.32)&(abs(x)<17)&(roles!="earth")
            tri[:,:,2] = np.maximum(tri[:,:,2],-.32)
            return keep
        if i==2:
            tri[:] = stock
            keep = (tri[:,:,2].max(1)>-.8)&(tri[:,:,2].min(1)<.8)&(abs(x)<21)
            tri[:,:,2] = np.clip(tri[:,:,2],-.8,.8)
            return keep
        if i==3:
            tri[:] = stock
            keep = (abs(x)<1)&(abs(z+37)<2)&np.isin(roles,['nose','heel','flax'])
            tri[roles=='nose',:,1] += .94
            tri[roles=='heel',:,1] -= .94
            return keep
        return np.ones(len(tri),bool)
    compare('aotearoa',tri,rgb,views,filters)


if __name__=='__main__':
    main()
