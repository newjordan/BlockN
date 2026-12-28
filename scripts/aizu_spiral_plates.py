"""python -m scripts.aizu_spiral_plates [--reload]"""
import sys
import numpy as np
from core.architecture.aizu_spiral import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(saddle='a63920',stringer='189289',draw='ffbd28',gold='f8ba34',
                  ascent='edb877',rail='c53b19',post='943320',fascia='fff2da',
                  bracket='d18b3e',renji='bd7540',pale='c48551')
    COLORS['return'] = 'cca572'
    path = OUT/'aizu_spiral.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.36,.33,-1],[0,30,0],87,None),
             ('interior',[.65,.54,-1],[11,22,1],24,None),
             ('section',[0,0,-1],[0,34,0],80,None),
             ('joinery',[.35,.78,-1],[12,19,1.2],11,None)]
    x,y,z = tri.mean(1).T
    def filters(i):
        if i==1:
            return (x>0)&(abs(np.arctan2(z,x))<np.pi/4)&(y>13)&(y<32)&np.isin(roles,["ascent","return","rail","pale","draw","stringer","saddle"])
        if i==2:
            return (tri[:,:,2].max(1)>0)&(tri[:,:,2].min(1)<3)
        if i==3:
            keep = (x>6)&(z>0)&(np.arctan2(z,x)<np.pi/16)&(abs(y-19)<1)&np.isin(roles,['saddle','stringer','draw'])
            tri[keep&(roles=='stringer')] += [0,1.3,0]
            tri[keep&(roles=='draw')] += [0,-1.2,0]
            return keep
        return np.ones(len(tri),bool)
    compare('aizu_spiral',tri,rgb,views,filters)


if __name__=='__main__':
    main()
