"""python -m scripts.karelia_runo_plates [--reload]"""
import sys
import numpy as np
from core.architecture.karelia_runo import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(linen='fff1bb',madder='db3221',seat='ce7935',floor='a05429',snow='cbdce4',silver='95a8b2',ash='819299',smoke='687582',copper='267575',
                  gold='ffc640',bronze='e09332',spruce='b66131',honey='d5823e',deck='85472b',
                  rail='b34424',transom='e69847',drift='ffe267',post='954528',trim='c5361b')
    name = 'karelia_runo'
    path = OUT/f'{name}.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,r = reload(path)
    views = [('exterior',[.54,.34,-1],[0,23,0],72,None),
             ('interior',[.45,.52,-1],[0,4,0],22,None),
             ('section',[0,0,-1],[0,27,0],62,(2,0)),
             ('joinery',[.75,.86,-1],[4,29.6,-4],3.8,None)]
    x,y,z = tri.mean(1).T.copy()
    def filters(i):
        if i==3:
            keep = (y>28)&np.isin(r,['rail','transom','drift'])
            tri[keep&(r=='transom'),:,1] += .52
            tri[keep&(r=='drift'),:,1] += 1.34
            return keep
        if i==1:
            return (z>-8)&(abs(x)<11)&(z<11)&(y<11)&(r!='snow')
        if i==2:
            return (tri[:,:,2].min(1)<11)&(r!='snow')
        return np.ones(len(x),bool)
    compare(name,tri,rgb,views,filters)


if __name__=='__main__':
    main()
