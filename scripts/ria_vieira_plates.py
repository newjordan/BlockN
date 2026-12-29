"""python -m scripts.ria_vieira_plates [--reload]"""
import sys
import numpy as np
from core.architecture.ria_vieira import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(shoe='247574',fork='cd5726',drift='ffdd53',keel='ffc54a',
                  sea='397889',trim='cf7e39',blue='253044',slate='405265',
                  rib='d17d3a',seat='e1ae59',back='a33425',ruby='ac3023',gold='ffba32',
                  ivory='fff2cb',copper='cf5022',teal='138783',band='d69848')
    path = OUT/'ria_vieira.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.69,.46,-1],[0,15,0],86,None),
             ('interior',[.35,.43,-1],[0,18,16],66,(2,-6)),
             ('section',[0,0,-1],[0,20,0],46,(2,0)),
             ('joinery',[.6,.52,-1],[17,8.5,0],5.8,None)]
    x,y,z = tri.mean(1).T
    def filters(i):
        if i==1:
            return ~np.isin(roles,['blue','sea','slate','trim','lining'])
        if i==3:
            keep = (x>0)&(abs(z)<1)&np.isin(roles,['shoe','fork','drift'])
            tri[keep&(roles=='fork')] += [0,1.85,0]
            tri[keep&(roles=='drift')] += [1.8,0,0]
            tri[keep] -= [.6,.85,0]
            return keep
        return np.ones(len(tri),bool)
    compare('ria_vieira',tri,rgb,views,filters)


if __name__=='__main__':
    main()
