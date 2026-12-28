"""python -m scripts.huanghe_plates [--reload]"""
import sys
import numpy as np
from core.architecture import huanghe
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(amber='ffbd39',ochre='dc801e',gold='ffe466',pillar='b8301c',
                  screen='96361b',frieze='286668',dou='49b6ad',gong='cd4225',
                  ang='20668c',ear='ffc146',rail='d54822',baluster='c3412a',
                  dragon='cd5327',jaw='29898d',sole='286083',spline='ffcc35',lid='71b5aa')
    path = OUT/'huanghe.glb'
    if '--reload' not in sys.argv:
        export(path,huanghe.members)
    tri,rgb,roles = reload(path)
    cx = 14*huanghe.SPLAY
    views = [('exterior',[.29,.19,-1],[0,32,0],73,None),
             ('interior',[.45,.39,-1],[0,8,-6],23,(2,-10)),
             ('section',[0,0,-1],[0,32,0],73,(2,0)),
             ('joinery',[1,.6,.08],[cx,13.1,-14],3.5,None)]

    def filters(i):
        x,y,z = tri.mean(1).T
        if i==1:
            return y<13.38
        if i==3:
            keep = (abs(x-cx)<3)&(z<-10)&((tri[:,:,1].max(1)<13.8)|(roles=='dragon'))&np.isin(roles,['jaw','sole','spline','dragon','lid','pillar'])
            for role,h in [('lid',.92),('spline',.46),('sole',-.36),('pillar',-.36)]:
                tri[keep&(roles==role),:,1] += h
            return keep
        return np.ones(len(tri),bool)
    compare('huanghe',tri,rgb,views,filters)


if __name__=='__main__':
    main()
