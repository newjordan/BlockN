"""python -m scripts.gozabune_plates [--reload]"""
import sys
import numpy as np
from core.architecture.gozabune import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(cotter="ffc52c",loom="c77538",cheek="962924",lip="269294",gold="ffcf55",strake="512329",blade="982c21",nuki="bb3920",taruki="b66039")
    path = OUT/'gozabune.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.81,.94,-1],[0,6,0],78,None),
             ('interior',[.54,.54,-1],[0,6,0],34,None),
             ('section',[-1,0,0],[0,7,0],47,None),
             ('joinery',[1,.63,-.83],[.7,3.82,-5.24],2.4,None)]
    x,y,z = tri.reshape(-1,36,3).mean(1).T

    def filters(i):
        if i==1:
            return ((z>-12)&(y<10)&(x<9)).repeat(12)
        if i==2:
            return ((x>=-.32)&(x<2)).repeat(12)
        if i==3:
            keep = ((abs(x-.7)<.71)&(z<0)).repeat(12)&np.isin(roles,['cotter','cheek','lip','loom'])
            tri[keep&(roles=='cotter'),:,1] += .63
            tri[keep&(roles=='lip'),:,2] += .45
            tri[keep&(roles=='cheek'),:,0] += np.sign(tri[keep&(roles=='cheek'),:,0]-.7)*.28
            return keep
        return np.ones(len(tri),bool)
    compare('gozabune',tri,rgb,views,filters)


if __name__ == '__main__':
    main()
