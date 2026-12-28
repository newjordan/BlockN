"""python -m scripts.pagaruyung_plates [--reload]"""
import sys
import numpy as np
from core.architecture.pagaruyung import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(gilt='ffc637',horn='ffbd29',crest='eaa22a',braid='ffbb24',tip='f2b72b',
                  court='beb194',lacquer='b72e1a',leaf='329083',screen='552118',fork='943121',
                  ijuk='333542',slate='464654',fibre='393c4c',fan='ab2315',plate='e99532',
                  rib='df995b',tusk='ffc32d',joist='a05d32',rail='9d2613')
    path = OUT/'pagaruyung.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.42,.39,-1],[0,21,-6],137,None),
             ('interior',[.52,.31,-1],[0,9,1],20,(2,-3)),
             ('section',[0,0,-1],[0,29,0],106,(2,0)),
             ('joinery',[1,.69,-.83],[2.55,13.55,0],4.2,None)]
    x,y,z = tri.mean(1).T
    def filters(i):
        if i==1:
            return (abs(x)<13)&(abs(z)<13)&(y<13.81)&~np.isin(roles,['ijuk','fibre','slate','rafter','braid'])
        if i==2:
            return (abs(z)<15)&(roles!='court')
        if i==3:
            keep = (abs(x-2)<1)&((abs(z)<2)|(roles=='rib'))&(y<14)&np.isin(roles,['fork','tusk','rib'])
            tri[keep&(roles=='tusk')] += [1.75,0,0]
            tri[keep&(roles=='rib')] += [0,1.16,0]
            return keep
        return np.ones(len(tri),bool)
    compare('pagaruyung',tri,rgb,views,filters)


if __name__=='__main__':
    main()
