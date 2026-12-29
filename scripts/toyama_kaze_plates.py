"""python -m scripts.toyama_kaze_plates [--reload]"""
import sys
import numpy as np
from core.architecture.toyama_kaze import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(red='b33722',cream='ffe5b2',gold='ffb732',ochre='d87c30',glass='77c6c7',
                  heel='c44b25',wing='208e88',pin='fbb42c',paper='ffe5b0',rail='ab4724',
                  cap='dc8411',mast='b03220',bracket='ec902c',kawara='34566d')
    path = OUT/'toyama_kaze.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.43,.59,1],[7,15,-11],207,None),
             ('interior',[.43,.33,1],[0,16,2],21,None),
             ('section',[0,0,1],[0,30,22],66,None),
             ('joinery',[1,.51,.46],[5,14.3,3],7.7,None)]
    x,y,z = tri.mean(1).T.copy()
    def filters(i):
        if i==1:
            return (x<4.6)&(x>-9)&(y<21.6)&(z<6.3)&(z>-12.4)&((y>10.6)|(abs(z)<6.25))
        if i==2:
            return (abs(x)<11.1)&(z<22.1)&(z>16)
        if i==3:
            keep = (abs(x-5)<1)&(abs(z-3)<1)&np.isin(roles,['heel','wing','pin','cap'])
            tri[keep&(roles=='heel')] += [0,0,.84]
            tri[keep&(roles=='wing')] += [0,0,-.84]
            tri[keep&np.isin(roles,['pin','cap'])] += [0,.53,0]
            return keep
        return np.ones(len(x),bool)
    compare('toyama_kaze',tri,rgb,views,filters)


if __name__=='__main__':
    main()
