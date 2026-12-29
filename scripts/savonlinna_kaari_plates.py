"""python -m scripts.savonlinna_kaari_plates [--reload]"""
import sys
import numpy as np
from core.architecture.savonlinna_kaari import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(fork='e49245',keel='99391c',drift='ffca31',king='db9143',cap='ffb539',
                  tar='56291e',pine='a95125',copper='dc9528',rib='ffcb7e',lake='175678',
                  mast='da984e',strut='b96426',deck='b98151',red='c32615',white='ffedcb',
                  seat='ffb92a',stand='6f3024',quay='996337',oar='ffefb4')
    name = 'savonlinna_kaari'
    path = OUT/f'{name}.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,r = reload(path)
    views = [('exterior',[.54,.57,-1],[0,6,0],132,None),
             ('interior',[.26,.19,-1],[0,10,8],32,(2,-1)),
             ('section',[0,0,-1],[0,10,0],35,(2,-1)),
             ('joinery',[.76,.46,-1],[.35,23,0],6.1,None)]
    x,y,z = tri.mean(1).T.copy()
    def filters(i):
        if i==3:
            keep = (abs(x)<2)&(abs(z)<2)&np.isin(r,['fork','keel','drift'])
            tri[keep&(r=='drift'),:,0] += 1.75
            tri[keep&(r=='keel'),:,1] += 1.5
            return keep
        if i==2:
            return (abs(x)<15)&((z<2)|np.isin(r,['beam','stand']))
        if i==1:
            return (r=='lake')|((abs(x)<15)&(z<33)&~np.isin(r,['tar','pine','copper']))
        return np.ones(len(x),bool)
    compare(name,tri,rgb,views,filters)


if __name__=='__main__':
    main()
