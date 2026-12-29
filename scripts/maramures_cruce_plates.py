"""python -m scripts.maramures_cruce_plates [--reload]"""
import sys
import numpy as np
from core.architecture.maramures_cruce import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(west='ab4627',east='db9048',dog='188a87',log='985633',mast='693221',
                  bronze='bf7337',gold='ffcd55',rim='873322',green='687f67',patina='389588',
                  bench='df964a',back='af522e',rib='d57e3b',shake='455167',slate='56647c')
    name = 'maramures_cruce'
    path = OUT/f'{name}.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,r = reload(path)
    views = [('exterior',[-.55,.35,-1],[0,30,0],99,None),
             ('interior',[-.88,.32,-1],[10,11,0],32,None),
             ('section',[0,0,-1],[0,34,0],90,None),
             ('joinery',[.44,.56,-1],[5,1.6,-9],6,None)]
    x,y,z = (tri.min(1)+tri.max(1)).T/2
    def filters(i):
        if i==3:
            keep = np.isin(r,['west','east','dog'])&(abs(x-5)<5)&(z<-8)
            tri[r=='east',:,1] += 1.1
            tri[r=='dog',:,1] += 2.25
            return keep
        if i==1:
            return (x>-4)&(z>-.5)&~np.isin(r,['green','slate','shake'])
        if i==2:
            return (z>=-.5)&(r!='green')
        return np.ones(len(x),bool)
    compare(name,tri,rgb,views,filters)


if __name__=='__main__':
    main()
