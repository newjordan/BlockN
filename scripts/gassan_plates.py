"""python -m scripts.gassan_plates [--reload]"""
import sys
import numpy as np
from core.architecture.gassan import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(snow="f5fcff",ice="c8e3f2",bank="7893a6",fork="d04826",mune="33a19e",hashira="bc381c",tokyo="ee9128",lamp="ffdb71",tie="aa4622",cedar="995433")
    path = OUT/"gassan.glb"
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.38,.52,-1],[0,5,-13],91,None),
             ('interior',[.28,.25,-1],[0,6,-30],19,(2,-36)),
             ('section',[1,0,0],[0,10,0],28,None),
             ('joinery',[.74,.52,-1],[0,9.9,-38],5.4,None)]

    def filters(i):
        x,y,z = tri.mean(1).T
        if i==1:
            return (abs(x)<7)&(z<-15)&(y>-.3)&~np.isin(roles,['snow','ice','bark','cedar','ridge'])
        if i==2:
            return ((abs(x)<3.1)&(z>=-12)&(roles!="fascia")) | ((abs(z)<12)&np.isin(roles,["purlin","ridge","board"]))
        if i==3:
            keep = (abs(x)<2)&(z<-36)&np.isin(roles,['fork','mune','kusabi'])
            tri[keep&(roles=='kusabi')] += [-.9,.1,-1.1]
            tri[keep&(roles=='mune')] += [0,.94,0]
            return keep
        return np.ones(len(tri),bool)
    compare('gassan',tri,rgb,views,filters)


if __name__=='__main__':
    main()
