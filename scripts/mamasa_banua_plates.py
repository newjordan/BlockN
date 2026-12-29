"""python -m scripts.mamasa_banua_plates [--reload]"""
import sys
import numpy as np
from core.architecture.mamasa_banua import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(west='e69638',east='c34b22',king='945133',bolt='18c8c1',brass='ffbc41',
                  red='ac301c',ochre='f59b34',coal='342426',reed='807340',leaf='697040',
                  fern='545936',ivory='fff0ba',rib='bb7238',ground='878369')
    name = 'mamasa_banua'
    path = OUT/f'{name}.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,r = reload(path)
    views = [('exterior',[.83,.68,-1],[0,13,0],124,None),
             ('interior',[.3,.32,-1],[0,13,6],23,(2,-2)),
             ('section',[-1,0,0],[0,16,0],48,(0,0)),
             ('joinery',[.66,.65,-1],[0,21,0],6,None)]
    x,y,z = tri.mean(1).T.copy()
    def filters(i):
        if i==3:
            tri[r=='west'] -= [1,0,0]
            tri[r=='east'] += [1,0,0]
            tri[r=='bolt'] += [2.3,0,0]
            return (abs(z)<2.7)&(abs(x)<1)&np.isin(r,['west','east','bolt','king'])
        if i:
            return (abs(x)<10)&(abs(z)<19)&(r!='ground')
        return np.ones(len(x),bool)
    compare(name,tri,rgb,views,filters)


if __name__=='__main__':
    main()
