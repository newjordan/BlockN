"""python -m scripts.nagaoka_plates [--reload]"""
import sys
import numpy as np
from core.architecture.nagaoka import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(blade='b03c20',pin='f9d566',collar='472624',bench='ab251b',
                  indigo='233c61',lamp='ff4625',beam='a32617',king='cf7d30',slide='e69942')
    path = OUT/'nagaoka.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.22,.69,-1],[0,13,42],150,None),
             ('interior',[.52,.28,-1],[0,17,57],43,None),
             ('section',[-1,.18,-.35],[7,17,52],44,(0,0)),
             ('joinery',[.42,.3,-1],[3.08,8.5,55.15],5,None)]
    x,y,z = tri.mean(1).T
    def filters(i):
        if i==1:
            return (abs(x)<.26*z)&(z>50)&~np.isin(roles,['indigo','kawara','fascia'])
        if i==2:
            return (abs(x)<.26*z)&~np.isin(roles,['indigo','kawara'])
        if i==3:
            keep = (abs(x-3.08)<1.95)&(abs(z-55.15)<.4)&np.isin(roles,['blade','pin','collar','slide'])
            tri[keep&(roles=='blade')&(z<55.15),:,2] -= .7
            tri[keep&(roles=='pin'),:,2] -= 1.95
            tri[keep&(roles=='collar')&(z<55.15),:,2] -= 1.15
            return keep
        return np.ones(len(tri),bool)
    compare('nagaoka',tri,rgb,views,filters)


if __name__=='__main__':
    main()
