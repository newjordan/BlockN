"""python -m scripts.apia_afa_plates [--reload]"""
import sys
import numpy as np
from core.architecture.apia_afa import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(breadfruit='a44e27',spine='e29045',coir='ffe19a',ochre='ffac24',umber='733319',
                  leaf='c58b43',palm='e6af5d',straw='ffd383',russet='95381e',crest='70311c',
                  mat='efc78b',rush='d69d62',cushion='ae3122',rib='b05422',ring='752919')
    name = 'apia_afa'
    path = OUT/f'{name}.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,r = reload(path)
    views = [('exterior',[.61,.46,1],[0,11,0],116,None),
             ('interior',[.62,.25,1],[0,11,-6],49,None),
             ('section',[-1,0,0],[0,13,0],72,(0,0)),
             ('joinery',[1,.56,.74],[0,25.9,0],5.4,None)]
    x,y,z = tri.mean(1).T.copy()
    def filters(i):
        if i==3:
            keep = np.isin(r,['breadfruit','coir','umber','ochre','spine','packer'])&(abs(x)<3)&(abs(z)<5)
            return keep
        if i==1:
            return (z<7)&(x<16)
        return np.ones(len(x),bool)
    compare(name,tri,rgb,views,filters)


if __name__=='__main__':
    main()
