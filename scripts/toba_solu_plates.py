"""python -m scripts.toba_solu_plates [--reload]"""
import sys
import numpy as np
from core.architecture.toba_solu import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(fork='b56332',seat='e39b51',lash='ffd657',lake='43919a',bone='ffefcb',
                  ink='24222d',red='c3331d',palm='51403a',fibre='413639',post='ac5223')
    name = 'toba_solu'
    path = OUT/f'{name}.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,r = reload(path)
    views = [('exterior',[.46,.66,1],[0,11,0],99,None),
             ('interior',[-1,.65,.64],[21,8,0],34,None),
             ('section',[0,0,1],[21,9,0],25,(2,0)),
             ('joinery',[1,.63,.75],[21,16.4,0],3.6,None)]
    x,y,z = tri.mean(1).T.copy()
    def filters(i):
        if i==3:
            tri[r=='seat'] += [0,.85,0]
            for s in (-1,1):
                tri[(r=='lash')&(z*s>0)] += [0,.45,.61*s]
            return (x>10)&(abs(z)<1)&np.isin(r,['fork','seat','lash'])
        if i==1:
            return (x>10)&(np.abs(tri[:,:,2]).max(1)<11.1)&~np.isin(r,['palm','fibre','rib','spine'])&((r!='ink')|(x>30))
        if i==2:
            return (x>10)&(abs(z)<2)
        return np.ones(len(r),bool)
    compare(name,tri,rgb,views,filters)


if __name__=='__main__':
    main()
