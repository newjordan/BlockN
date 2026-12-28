"""python -m scripts.washi_plates [--reload]"""
import sys
import numpy as np
from core.architecture.washi import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(bench='736a5a',water='398999',fall='7bcbd7',bucket='cf8a40',
                  felloe='aa4826',spoke='df9a47',sheet='fff8dc',paper='fff1ce',
                  journal='b9441a',lockbar='ffb92f',cheekpost='d68340',cam='db431c',
                  tappet='ffb92f',pestle='b8541c',pulp='fff2b8',anvil='817872',
                  helve='e69a46',axle='492c1d',gilt='edb947',rack='b8451d')
    path = OUT/'washi.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.61,.59,-1],[0,16,8],72,None),
             ('interior',[.72,.53,-1],[2,13.5,-2],12,None),
             ('section',[0,0,-1],[0,21,22],40,(2,21.9)),
             ('joinery',[.63,.51,-1],[0,14.9,-9],3.1,None)]

    def filters(i):
        x,y,z = tri.mean(1).T
        if i==1:
            return (abs(x)<6)&(z<5)&(z>-8.25)&(y<17)
        if i==3:
            keep = (abs(x)<1)&(abs(z+9)<.4)&np.isin(roles,['journal','cheekpost','lockbar','pedestal'])
            tri[roles=='lockbar',:,1] += .66
            tri[roles=='journal',:,2] -= .74
            return keep
        return np.ones(len(tri),bool)
    compare('washi',tri,rgb,views,filters)


if __name__=='__main__':
    main()
