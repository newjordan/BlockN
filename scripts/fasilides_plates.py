"""python -m scripts.fasilides_plates [--reload]"""
import sys
import numpy as np
from core.architecture import fasilides
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(hub='c3522c',principal='dd9849',wedge='14bca5',gold='ffbe35',red='c43524',
                  blue='244d7c',linen='fff3ca',grille='c18440',kawara='ba8041',capital='dd672e',
                  ring='db983a',rafter='ad612e',valance='992c1a',post='aa522d')
    COLORS.update(leaf='d49047',lock='ef792d',key='ffc541',axle='ffbd16',cheek='a52d20',court='c18856',
                  bluecloth='22407f',redcloth='ac201d',goldcloth='ffbb25')
    path = OUT/'fasilides.glb'
    if '--reload' not in sys.argv:
        export(path,fasilides.members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.64,.52,1],[-20,11,0],105,None),
             ('interior',[1,.18,.46],[0,11,0],24,None),
             ('section',[1,0,0],[0,9,0],26,None),
             ('joinery',[1,.32,.42],[.6,7.24,0],4.2,None)]

    def filters(i):
        x,y,z = tri.mean(1).T
        if i==1:
            return (roles=="court") | ((x<3)&(x>-23)&(abs(z)<11)&(~np.isin(roles,['key','batten'])))
        if i==2:
            return (roles=="court") | ((abs(x)<2)&(abs(z)<11.2))
        if i==3:
            keep = (abs(x)<2)&np.isin(roles,['axle','leaf','cheek','capital','post'])
            tri[keep&(roles=='axle')] += [2.9,0,0]
            return keep
        return np.ones(len(tri),bool)
    compare('fasilides',tri,rgb,views,filters)


if __name__=='__main__':
    main()
