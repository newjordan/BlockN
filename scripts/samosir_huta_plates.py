"""python -m scripts.samosir_huta_plates [--reload]"""
import sys
import numpy as np
from core.architecture.samosir_huta import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(port='bd4c1f',starboard='f19338',drift='ffdc55',lake='478d98',
                  red='d73219',ink='251927',ivory='fff0d0',palm='383639',rib='62574c',
                  gold='ffb631',crest='ab3218',deck='c17e48',band='ce4921',step='db9757',
                  rafter='be6229',mast='dd7336',tie='94271b',knee='fdb449',panel='281f20')
    name = 'samosir_huta'
    path = OUT/f'{name}.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,r = reload(path)
    views = [('exterior',[.56,.43,-1],[0,17,0],114,None),
             ('interior',[-1,.21,-.3],[5,12,0],32,(0,-1)),
             ('section',[-1,0,0],[0,12,0],39,(0,-.1)),
             ('joinery',[1,.21,-.77],[0,19,0],9,None)]
    x,y,z = tri.mean(1).T.copy()
    def filters(i):
        if i==3:
            keep = (abs(x)<1)&np.isin(r,['port','starboard','drift'])
            tri[keep&(r=='port'),:,0] -= 1.3
            tri[keep&(r=='starboard'),:,0] += .65
            tri[keep&(r=='drift'),:,0] += 3
            return keep
        if i in (1,2):
            return (x< (18 if i==1 else 2))&~np.isin(r,['lake','rib','palm'] if i==1 else ['lake'])
        return np.ones(len(x),bool)
    compare(name,tri,rgb,views,filters)


if __name__=='__main__':
    main()
