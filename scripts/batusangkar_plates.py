"""python -m scripts.batusangkar_plates [--reload]"""
import sys
import numpy as np
from core.architecture.batusangkar import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(crotch='158d88',billet='ce6328',drift='ffce54',horn='ffb22a',crest='ca4520',
                  ijuk='293442',fibre='364455',slate='242a33',gilt='ffbe41',leaf='18938a',
                  lacquer='a42c19',pillar='ac431f',mat='ffdc8a',binding='f3bb42',tie='bb5122')
    path = OUT/'batusangkar.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.36,.48,-1],[0,17,-12],138,None),
             ('interior',[-.75,.8,-1],[29,7,0],48,None),
             ('section',[1,0,0],[0,20,0],46,None),
             ('joinery',[.84,.76,-1],[8,23.6,0],3.8,None)]
    x,y,z = tri.mean(1).T.copy()
    restore = []
    def filters(i):
        if i==1:
            keep = (y<14.3)&(z>-7)&((x>10)|np.isin(roles,['board','joist']))
            # Clip through-running floor stock for this view only.
            floor = keep & np.isin(roles,['board','joist','bearer'])
            saved = tri[floor].copy()
            tri[floor,:,0] = np.maximum(10,tri[floor,:,0])
            tri[floor,:,2] = np.maximum(-7,tri[floor,:,2])
            restore.append((floor,saved))
            return keep
        if i==2:
            floor,saved = restore.pop()
            tri[floor] = saved
            return ((abs(x)<.51)|np.isin(roles,['board','joist']))&(z>-12)
        if i==3:
            keep = (abs(x-8)<.6)&np.isin(roles,['crotch','billet','drift'])
            tri[roles=='billet'] += [0,1.13,0]
            for s in (-1,1):
                tri[(roles=='drift')&((x-8)*s>0)] += [s*.73,.4,s*.56]
            return keep
        return np.ones(len(x),bool)
    compare('batusangkar',tri,rgb,views,filters)


if __name__=='__main__':
    main()
