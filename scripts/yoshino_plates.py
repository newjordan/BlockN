"""python -m scripts.yoshino_plates [--reload]"""
import sys
import numpy as np
from core.architecture.yoshino import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(bark='533832',cedar='774837',rail='eb4622',nuki='bc321b',hashira='dd3920',
                  pile='994221',bearer='e07837',drift='873226',slope='48584a',gold='ffc548',chigi='e49e38')
    path = OUT/"yoshino.glb"
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.86,.68,-1],[0,10,40],94,None),
             ('interior',[.45,.38,-1],[10,11,32],15,None),
             ('section',[-1,.05,-.03],[0,10,39],89,(0,-10)),
             ('joinery',[.7,.65,-1],[7,-1,.75],4,None)]

    def filters(i):
        x,y,z = tri.mean(1).T
        if i==1:
            return ((x>5.6)|np.isin(roles,["board","bearer","rail"]))&(tri[:,:,2].min(1)>23.99)&(tri[:,:,2].max(1)<40.01)&~np.isin(roles,["slope","ishi"])&~np.isin(roles,['bark','cedar','ridge','taruki','fascia'])
        if i==2:
            return (x<=0)&~np.isin(roles,["slope","ishi"])&(tri[:,:,0].max(1)>-10)
        if i==3:
            keep = (z<1.4)&(x>5)&np.isin(roles,['pile','drift','kusabi'])
            keep |= (z<1.4)&(roles=='bearer')
            tri[keep&(roles=='drift')] += [-1.45,.65,0]
            tri[keep&(roles=='kusabi')] += [1.45,.65,0]
            return keep
        return np.ones(len(tri),bool)
    compare("yoshino",tri,rgb,views,filters)


if __name__=='__main__':
    main()
