"""python -m scripts.salzburg_reit_plates [--reload]"""
import sys
import numpy as np
from core.architecture.salzburg_reit import members, rib
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(sand='e7be84',kick='873721',seat='b54232',glass='8ec4d0',gold='ffbb32',
                  copper='287770',light='ffe195',gilt='fdaf21',post='a03621',wall='ffefce',
                  heel='df9042',nose='bc5224',dog='ffd026',gallery='dba875',baluster='eecc99',
                  studyheel='df9042',studynose='bc5224',studydog='ffd026')
    name = 'salzburg_reit'
    path = OUT/f'{name}.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.39,.7,-1],[0,10,0],178,None),
             ('interior',[.32,.28,-1],[0,18,4],50,None),
             ('section',[1,0,0],[0,18,0],68,None),
             ('joinery',[.48,.58,1],[0,0,0],2.55,None)]
    x,y,z = tri.mean(1).T.copy()
    central = (abs(x)<23)&(abs(z)<32)
    def filters(i):
        if i==1:
            return central&(z>0)&~np.isin(roles,['kawara','glass','gilt'])
        if i==2:
            return (x<.3)&(x>-10)&central
        if i==3:
            keep = central&np.isin(roles,['studyheel','studynose','studydog'])
            _,t = rib(0,3,1,18)
            tri[keep] = (tri[keep]-[0,10,0]-t[:3,3])@t[:3,:3]
            tri[keep&(roles=='studynose'),:,1] += .34
            tri[keep&(roles=='studyheel'),:,1] -= .34
            tri[keep&(roles=='studydog'),:,2] += .36
            rgb[keep] *= 1.18
            return keep
        return np.ones(len(x),bool)
    compare(name,tri,rgb,views,filters)


if __name__=='__main__':
    main()
