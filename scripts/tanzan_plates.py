"""python -m scripts.tanzan_plates [--reload]"""
import sys
import numpy as np
from core.architecture import tanzan
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(shaft="c8441f",lower="bc3718",lowleaf="f7b553",highleaf="da7932",
                  keta="ab291c",dentil="ffdd92",renji="ad3619",door="a5351b",
                  bell="ffb833",lip="ffc555",sail="409783",kurin="367462",
                  lotus="efa936",hoju="ffc42f",masu="f5d197",hijiki="bd4019")
    path = OUT/'tanzan.glb'
    if '--reload' not in sys.argv:
        export(path,tanzan.members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.48,.19,-1],[0,27,0],60,None),
             ('interior',[.62,.58,-1],[0,4,0],13,(2,-3.8)),
             ('section',[0,0,-1],[0,19,0],40,(2,-1.57)),
             ('joinery',[-.84,.88,-1],[1.6,7.8,-1.6],3.9,None)]

    def filters(i):
        x,y,z = tri.mean(1).T
        if i==1:
            return ((y<8)|(roles=='shinbashira')) & ~np.isin(roles,['kawara','taruki','fascia'])
        if i==3:
            mask = (y<8)&np.isin(roles,['lower','lowleaf','highleaf'])
            tri[roles=='lowleaf',:,1] += .45
            tri[roles=='highleaf',:,1] += 1.05
            tri[roles=='highleaf',:,0] += .56
            return mask
        return np.ones(len(tri),bool)
    compare('tanzan',tri,rgb,views,filters)


if __name__=='__main__':
    main()
