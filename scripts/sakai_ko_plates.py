"""python -m scripts.sakai_ko_plates [--reload]"""
import sys
import numpy as np
from core.architecture.sakai_ko import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(gold='ffc343',post='b63417',arm='ed8734',rafter='c47b32',mast='ae3120',
                  bed='a43619',race='edad38',dog='1bd3bf',vane='de7623',screen='812227',
                  lintel='fcba45',bronze='476763',incense='d23716')
    file = OUT/'sakai_ko.glb'
    if '--reload' not in sys.argv:
        export(file,members)
    tri,rgb,roles = reload(file)
    views = [('exterior',[.48,.42,-1],[0,14,0],133,None),
             ('interior',[.39,.25,-1],[0,4,0],19,None),
             ('section',[0,0,-1],[0,19,0],46,None),
             ('joinery',[.52,.65,-1],[0,27.55,-2.65],3.25,None)]
    x,y,z = tri.mean(1).T
    def filters(i):
        if i==1:
            return (abs(x)<12)&(z>-7)&(z<12)&(y<9.1)
        if i==2:
            return (abs(x)<13)&(z>-.3)&(z<4)
        if i==3:
            keep = (abs(np.arctan2(x,-z))<np.pi*3.5/24)&(z<0)&(z>-4)&np.isin(roles,['bed','race','dog'])
            tri[keep&(roles=='race')] += [0,.32,0]
            tri[keep&(roles=='dog')] += [0,1.1,0]
            return keep
        return np.ones(len(tri),bool)
    compare('sakai_ko',tri,rgb,views,filters)


if __name__=='__main__':
    main()
