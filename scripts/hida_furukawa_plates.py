"""python -m scripts.hida_furukawa_plates [--reload]"""
import sys
import numpy as np
from core.architecture.hida_furukawa import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(rack="ad582f",tine="188987",red="cb3222",gold="ffb325",paper="ffefcc",copper="327775",hashira="9c3520",taruki="cd8541")
    path = OUT/'hida_furukawa.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.43,.59,1],[0,11,-10],208,None),
             ('interior',[.38,.33,1],[0,9,-21],31,None),
             ('section',[1,.08,.06],[0,18,-21],41,None),
             ('joinery',[.61,.48,1],[6.6,6.7,-19.4],5,None)]
    x,y,z = tri.mean(1).T.copy()
    def filters(i):
        if i==1:
            return (abs(x)<11)&(y<21)&(roles!="hashira")&~((abs(x)>9.5)&np.isin(roles,["renji","paper","ishi"]))
        if i==2:
            return (x>0)&(x<10.6)&~((abs(z+21)<9)&(x>9.5)&(y<28))
        if i==3:
            keep = (abs(x-6.6)<1)&(z>-21)&np.isin(roles,['rack','tine','kusabi'])
            tri[keep&(roles=='kusabi')] += [0,-.15,1.6]
            tri[keep&(roles=='tine')] += [0,.58,1.6]
            return keep
        return np.ones(len(x),bool)
    compare('hida_furukawa',tri,rgb,views,filters)


if __name__=='__main__':
    main()
