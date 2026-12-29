"""python -m scripts.trongsa_gar_plates [--reload]"""
import sys
import numpy as np
from core.architecture.trongsa_gar import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(pine='945233',root='ce692b',elbow='bb3021',nose='f7b649',
                  jade='216557',sea='29887b',gold='ffc447',red='b33321',
                  blue='1b5081',copper='bf753e')
    name = 'trongsa_gar'
    path = OUT/f'{name}.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,r = reload(path)
    views = [('exterior',[.38,.65,1],[0,20,17],130,None),
             ('interior',[.55,.43,1],[0,14,0],24,(0,-3)),
             ('section',[-1,.11,.32],[0,30,0],67,(0,-.1)),
             ('joinery',[1,.53,.68],[0,5.7,1],8,None)]
    x,y,z = tri.mean(1).T.copy()
    def filters(i):
        if i==3:
            tri[r=='elbow'] += [0,.9,0]
            tri[r=='nose'] += [0,1.8,0]
            return np.isin(r,['root','elbow','nose'])&(abs(x)<.5)&(y<6)&(abs(z)<5)
        if i==1:
            return (abs(x)<10)&(z<8)&(y<22)
        if i==2:
            return (abs(x)<10.1)&(z<8)
        return np.ones(len(x),bool)
    compare(name,tri,rgb,views,filters)


if __name__=='__main__':
    main()
