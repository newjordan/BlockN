"""python -m scripts.hida_maki_plates [--reload]"""
import sys
import numpy as np
from trimesh.transformations import rotation_matrix
from core.architecture.hida_maki import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(gold='ffc949',red='bf3019',indigo='303970',lamp='fa5524',mask='fff4cc',
                  key='ffbd28',octagon='8e3619',drum='d5914b',iron='282332',stage='ce602a')
    path = OUT/'hida_maki.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.31,.72,-1],[0,14,9],182,None),
             ('interior',[.52,.28,-1],[0,9,26],21,(2,23)),
             ('section',[0,0,-1],[0,20,26],43,(2,26)),
             ('joinery',[1,.54,-.78],[1,13.35,27],6.5,None)]
    x,y,z = tri.mean(1).T
    def filters(i):
        if i==1:
            return (abs(x)<6)&(y<15)&(z<32)&(roles!='approach')
        if i==2:
            return (abs(x)<11.3)&(roles!='approach')
        if i==3:
            keep = (abs(x)<5)&np.isin(roles,['drum','key','octagon','neck'])
            tri[keep] = (tri[keep]-[0,13,27])@rotation_matrix(4,[1,0,0])[:3,:3]+[0,13,27]
            tri[keep&(roles=='key')] += [0,1.26,0]
            tri[keep&(roles=='drum')] += [1.96,0,0]
            return keep&((roles=='octagon')|((x>0)&(roles!='neck')))
        return np.ones(len(tri),bool)
    compare('hida_maki',tri,rgb,views,filters)


if __name__=='__main__':
    main()
