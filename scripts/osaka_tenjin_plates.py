"""python -m scripts.osaka_tenjin_plates [--reload]"""
import sys
import numpy as np
from core.architecture.osaka_tenjin import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(chock='158f91',crossbeam='df833a',tusk='ffe043',gold='ffc447',
                  hull='6d251a',keel='372629',lamp='ff4622',cream='ffedbd',
                  hashira='c63c22',masu='df6628',rafter='bc772c',tie='df9b55')
    path = OUT/'osaka_tenjin.glb'
    if '--reload' not in sys.argv:
        export(path,members,emission={'lamp':[.86,.14,.02]})
    tri,rgb,roles = reload(path)
    views = [('exterior',[.52,.56,1],[0,11,15],144,None),
             ('interior',[.47,.4,1],[0,3,0],22,None),
             ('section',[0,0,1],[0,17,0],44,None),
             ('joinery',[.53,.54,1],[6,.3,0],3.7,None)]
    x,y,z = tri.mean(1).T.copy()
    def filters(i):
        if i==1:
            return (abs(x)<8)&(y<8)&(z<7)&(z>-8)
        if i==2:
            return (abs(x)<8)&(z<.5)
        if i==3:
            keep = (abs(z)<.7)&np.isin(roles,['crossbeam','chock','tusk'])&(x>-6)&(x<8)
            tri[keep&(roles=='tusk'),:,2] += 1.35
            tri[keep&(roles=='chock'),:,1] += 1.06
            rgb[keep] *= 1.25
            return keep
        return np.ones(len(x),bool)
    compare('osaka_tenjin',tri,rgb,views,filters)


if __name__=='__main__':
    main()
