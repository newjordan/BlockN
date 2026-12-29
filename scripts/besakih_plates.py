"""python -m scripts.besakih_plates [--reload]"""
import sys
import numpy as np
from core.architecture.besakih import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(fork='ae4e28',tie='ffbd67',ridge='ea813b',peg='28dabc',
                  lava='74675b',brick='b65328',plinth='b09477',step='dcc4a1',
                  gilt='ffbc23',screen='ce3612',ijuk='242432',fibre='39333a',
                  reed='312e34',fringe='201e29',rib='c08244',post='aa2811')
    name = 'besakih'
    path = OUT/f'{name}.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,r = reload(path)
    views = [('exterior',[.29,.52,-1],[0,16,0],103,None),
             ('interior',[.56,.5,-1],[0,16,24],17,None),
             ('section',[-1,0,0],[0,27,24],63,(0,0)),
             ('joinery',[.63,.58,-1],[0,17.45,24],6,None)]
    x,y,z = tri.mean(1).T.copy()
    def filters(i):
        if i==1:
            return (abs(x)<8)&(abs(z-24)<8)&(y<20.1)&~((r=='fringe')&(y>18))&((z>=24.01)|~np.isin(r,['rib','ijuk','reed','fibre','fringe','screen']))
        if i==2:
            return ((abs(x)<8)&(z>15)) | ((r=='lava')&(z>11)) | ((r=='step')&(z>3))
        if i==3:
            keep = (abs(x)<2)&(abs(z-24)<2)&(y>15)&(y<18.21)&np.isin(r,['fork','tie','ridge','peg'])
            tri[r=='ridge',:,1] += 1.1
            tri[(r=='peg')&(y<17.6),:,2] -= 1.42
            tri[(r=='peg')&(y>17.6),:,0] += 1.42
            return keep
        return np.ones(len(x),bool)
    compare(name,tri,rgb,views,filters)


if __name__=='__main__':
    main()
