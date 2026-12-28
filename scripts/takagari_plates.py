"""python -m scripts.takagari_plates [--reload]"""
import sys
import numpy as np
from core.architecture.takagari import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(cane='efbf77',tail='243e55',horn='b44121',roller='bd4320',pad='426457',
                  stile='af3019',journal='bf421f',lockbar='ffbd33',trunnion='344659',
                  cheekpost='d99047',divider='ca975e',pile='854326',beam='ae391b')
    path = OUT/'takagari.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.38,.39,-1],[0,14,0],94,None),
             ('interior',[.48,.54,-1],[7,13,2],17,None),
             ('section',[0,0,-1],[0,14,0],91,(2,0)),
             ('joinery',[1,.43,-.61],[2.95,15.5,-2],3.4,None)]

    def filters(i):
        x,y,z = tri.mean(1).T
        if i==1:
            return (x>-1)&(x<15)&(y<16.35)&(y>10)&~np.isin(roles,['kawara','taruki','fascia'])
        if i==3:
            keep = (abs(x-2.95)<.6)&np.isin(roles,['journal','cheekpost','lockbar','pedestal','trunnion'])
            tri[roles=='lockbar',:,1] += .64
            tri[roles=='trunnion',:,0] += .88
            return keep
        return np.ones(len(tri),bool)
    compare('takagari',tri,rgb,views,filters)


if __name__=='__main__':
    main()
