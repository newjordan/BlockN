"""python -m scripts.anomabo_ekur_plates [--reload]"""
import sys
import numpy as np
from core.architecture.anomabo_ekur import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(sun="ffbe26",red="ce3925",foam="fff6d9",indigo="192e4c",
                  sea="188285",water="469fae",rib="da8540",seat="e39b44",
                  sling="ae4625",tusk="ffbb00",tie="884227",screen="c88041")
    name = "anomabo_ekur"
    path = OUT/f'{name}.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,r = reload(path)
    views = [('exterior',[.47,.52,-1],[0,15,0],158,None),
             ('interior',[.4,.84,-1],[0,6,-17],48,(2,-37)),
             ('section',[0,0,-1],[0,20,0],53,(2,-1)),
             ('joinery',[.68,.62,-1],[0,19,0],12,None)]
    x,y,z = tri.mean(1).T.copy()
    def filters(i):
        if i==3:
            tri[r=='sling',:,1] -= 4
            tri[r=='tusk',:,2] += np.sign(x[r=='tusk'])[:,None]*4
            return (abs(z)<2.1)&np.isin(r,['tie','sling','tusk'])
        if i==1:
            return (abs(x)<23)&((tri[:,:,1].max(1)<10)|np.isin(r,["mast","screen","plate"]))&(tri[:,:,2].max(1)<2)&(r!="water")
        if i==2:
            return (abs(x)<23)&(tri[:,:,2].min(1)<7)&(r!="water")
        return np.ones(len(r),bool)
    compare(name,tri,rgb,views,filters)


if __name__=='__main__':
    main()
