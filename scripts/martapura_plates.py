"""python -m scripts.martapura_plates [--reload]"""
import sys
import numpy as np
from core.architecture.martapura import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(gold='ffbb42',kawara='226960',post='a63122',fret='aa2025',
                  fruit='ec4714',lime='97c535',counter='994720',float='533527',
                  pile='472926',lap='d88435',web='a73821',shoe='29baa5',anchor='864127')
    file = OUT/'martapura.glb'
    if '--reload' not in sys.argv:
        export(file,members)
    tri,rgb,roles = reload(file)
    views = [('exterior',[.52,1.15,1],[0,6,0],224,None),
             ('interior',[1,.32,.45],[54,5,0],26,None),
             ('section',[1,0,0],[40,11,0],31,None),
             ('joinery',[.58,1,1],[18,.5,11.1],4.6,None)]
    x,y,z = tri.mean(1).T
    def filters(i):
        if i==1:
            return (x>40)&(x<63)&(abs(z)<10)&np.isin(roles,["board","post","brace","tie","counter","fruit","lime","gold"])&((roles!="gold")|(y<3))
        if i==2:
            return (abs(z)<10.01)&(((x>32)&(x<43))|((roles=="float")&(tri[:,:,0].min(1)>5)))
        if i==3:
            keep = (abs(x-18)<1.2)&(abs(z-11.1)<1.3)&np.isin(roles,["pile","lap","web","shoe","anchor"])
            tri[keep&(((roles=="lap")&(y>.4))|((roles=="web")&(y<.4)&(abs(x-18)>.54)))] += [0,.72,0]
            return keep
        return np.ones(len(tri),bool)
    compare('martapura',tri,rgb,views,filters)


if __name__=='__main__':
    main()
