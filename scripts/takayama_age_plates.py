"""python -m scripts.takayama_age_plates [--reload]"""
import sys
import numpy as np
from core.architecture.takayama_age import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(rack='b95c28',shoe='16a598',bolt='f7a822',tusk='fa3621',head='ffbd33',
                  gold='ffc447',silk='b21220',crest='ffd555',chochin='ff4821',lamp='fff2ad',
                  hashira='ae2b12',masu='cf4822',screen='ffdb93',spire='edaa2a')
    path = OUT/'takayama_age.glb'
    if '--reload' not in sys.argv:
        export(path,members,emission={'chochin':[.86,.14,.02]})
    tri,rgb,roles = reload(path)
    views = [('exterior',[.42,.31,1],[0,25,0],133,None),
             ('interior',[.36,.24,1],[0,33,0],19,None),
             ('section',[0,0,1],[0,28,0],63,None),
             ('joinery',[.74,.4,-1],[5,29,0],4.9,None)]
    x,y,z = tri.mean(1).T.copy()
    def filters(i):
        if i==1:
            return (abs(x)<9)&(y>23.99)&(y<41)&(z<5.55)
        if i==2:
            return (abs(x)<9)&(z<4.5)
        if i==3:
            keep = (abs(x-5)<1)&(abs(y-29)<3)&np.isin(roles,['rack','shoe','bolt','head','tusk'])
            tri[keep&(roles=='rack'),:,0] -= 1.55
            rack = keep&(roles=="rack")
            tri[rack,:,1] = tri[rack,:,1].clip(27.4,30.6)
            tri[keep&np.isin(roles,['bolt','head','tusk']),:,2] -= 1.62
            tri[keep&(roles=='tusk'),:,0] += .85
            rgb[keep] *= 1.25
            return keep
        return np.ones(len(x),bool)
    compare('takayama_age',tri,rgb,views,filters)


if __name__=='__main__':
    main()
