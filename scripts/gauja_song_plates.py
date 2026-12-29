"""python -m scripts.gauja_song_plates [--reload]"""
import sys
import numpy as np
from core.architecture.gauja_song import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(madder='b51f32',amber='ef951e',birch='fff0c9',lime='e8c495',gold='ffb737',
                  rib='893719',lath='bf7736',elm='ffb538',oak='94221e',fork='b56231',
                  root='e4aa64',lawn='637452',terrace='aa9181',bench='e1a777')
    path = OUT/'gauja_song.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.35,.7,-1],[0,10,2],127,None),
             ('interior',[.32,.19,-1],[0,24,44],39,(2,34)),
             ('section',[-1,0,0],[0,19,40],46,(0,0)),
             ('joinery',[.6,.45,-1],[0,5.5,52],3.6,None)]
    x,y,z = tri.mean(1).T
    def filters(i):
        if i==2:
            return abs(x)<3
        if i==3:
            keep = (abs(x)<1)&(z>51)&np.isin(roles,['fork','root','elm','oak'])
            tri[keep&(roles=='root')] += [0,.87,0]
            for role,h in [('elm',.16),('oak',-.16)]:
                sel = keep&(roles==role)
                tri[sel,:,2] += np.sign(z[sel]-52)[:,None]*.9
                tri[sel,:,1] += h
            return keep
        return np.ones(len(tri),bool)
    compare('gauja_song',tri,rgb,views,filters)


if __name__=='__main__':
    main()
