"""python -m scripts.bothnia_risti_plates [--reload]"""
import sys
import numpy as np
from core.architecture.bothnia_risti import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(fir='b54122',pine='df6935',drift='ffd73d',tar='344654',slate='516978',
                  blue='40627a',gold='ffba23',ivory='fff6df',snow='c2d7df',glass='79b6cd')
    name = 'bothnia_risti'
    path = OUT/f'{name}.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,r = reload(path)
    views = [('exterior',[1,.55,.62],[0,18,0],78,None),
             ('interior',[.4,.65,1],[0,5,-10],30,None),
             ('section',[-1,0,0],[0,22,0],68,(0,0)),
             ('joinery',[-1,.66,1],[-6,1.32,30],3.65,None)]
    x,y,z = tri.mean(1).T.copy()
    def filters(i):
        if i==3:
            keep = np.isin(r,['fir','pine','drift'])&(x<0)&(z>24)&((tri[:,:,1].max(1)<.41)|((r=='drift')&(y<2)))
            tri[keep&(r=='fir'),:,1] += .55
            tri[keep&(r=='drift'),:,1] += .93
            return keep
        if i==1:
            return (tri[:,:,1].max(1)<12.01)&(tri[:,:,2].max(1)<6.01)&(tri[:,:,0].max(1)<6.01)&~np.isin(r,['tar','slate','blue','rafter','hip'])
        return np.ones(len(x),bool)
    compare(name,tri,rgb,views,filters)


if __name__=='__main__':
    main()
