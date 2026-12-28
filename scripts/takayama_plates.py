"""python -m scripts.takayama_plates [--reload]"""
import sys
import numpy as np
from core.architecture.takayama import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(post="452522",lacquer="ce2714",gold="ffbd25",brocade="ad1a23",
                  deck="bf2e1b",baluster="e04928",door="96452c",strap="e99c36",
                  court="c6b697",base="928879",cheek="bb3617",toe="e88c16",
                  axle="ffbd24",roller="188780",track="523220",cap="cf9155")
    path = OUT/'takayama.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.32,.5,-1],[0,6,-9],108,None),
             ('interior',[.52,.26,-1],[0,4.7,8],14,None),
             ('section',[-1,0,0],[0,14,8],35,(0,.01)),
             ('joinery',[.61,.39,-1],[4.6,.5,-.7],2.25,None)]

    def filters(i):
        x,y,z = tri.mean(1).T
        if i==1:
            return (abs(x)<9)&(y<10)&(z>1)
        if i==2:
            return (abs(x)<14)&(z>-5)
        if i==3:
            keep = (abs(x-4.6)<.6)&(abs(z+.7)<.4)&np.isin(roles,['roller','axle','toe','cheek','cap'])
            tri[keep&(z<-.7)&np.isin(roles,['toe','cheek'])] += [0,0,-.55]
            tri[keep&(roles=='axle')] += [0,0,-.32]
            tri[keep&(roles=='cap')] += [0,.25,0]
            return keep | ((abs(x)<4)&(abs(z+.7)<.2)&np.isin(roles,['web','track']))
        return np.ones(len(tri),bool)
    compare('takayama',tri,rgb,views,filters)


if __name__=='__main__':
    main()
