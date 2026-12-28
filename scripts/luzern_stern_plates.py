"""python -m scripts.luzern_stern_plates [--reload]"""
import sys
import numpy as np
from core.architecture.luzern_stern import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(lake='467e91',arch='ffc865',lamella='b84c23',shoe='23958f',pendant='d08748',
                  cotter='ffbd32',slate='30435c',gold='f4bd39',azure='226493',ivory='fff4ce',
                  shingle='b74725',rust='9b381e',clay='cd6434',post='bf7237',louvre='cf8034',
                  knee='e99c4d',queen='d58c42',rail='ae3b20',finial='ffca28')
    path = OUT/'luzern_stern.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.34,.85,1],[6,8,10],184,None),
             ('interior',[.43,.24,1],[0,10,42],21,None),
             ('section',[1,0,0],[0,11,48],81,None),
             ('joinery',[.55,.52,1],[7,3.4,48],5.1,None)]
    x,y,z = tri.mean(1).T
    arm = (z>11)&(abs(x)<8)&(roles!='lake')

    original = tri.copy()
    def filters(i):
        if i==1:
            long = arm&np.isin(roles,["rail","chord","plate","ridge"])
            tri[long,:,2] = tri[long,:,2].clip(35,48.5)
            return arm&(abs(x)<5.7)&(tri[:,:,2].min(1)>34)&(tri[:,:,2].max(1)<49)&~np.isin(roles,['shingle','rust','clay','rafter'])
        if i==2:
            tri[:] = original
            return arm&(x<.2)&~np.isin(roles,['shingle','rust','clay','rafter'])
        if i==3:
            keep = (x>5)&(abs(z-48)<1)&np.isin(roles,['shoe','pendant','cotter'])
            tri[keep&(roles=='shoe'),:,1] += .57
            for s in (-1,1):
                tri[keep&(roles=='cotter')&((z-48)*s>0),:,0] += s*1.31
            return keep
        return np.ones(len(tri),bool)
    compare('luzern_stern',tri,rgb,views,filters)


if __name__=='__main__':
    main()
