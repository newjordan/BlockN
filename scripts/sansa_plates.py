"""python -m scripts.sansa_plates [--reload]"""
import sys
import numpy as np
from core.architecture.sansa import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(spine="1d8077",wing="db4130",pad="ffce62",crown="268f82",pillar="a92d20",
                  beam="23645f",moktak="ea922b",fin="d5471a",gold="fff371",hide="ffe6b4",
                  drum="b61520",court="908675",step="e4c79e",fascia="faf4dd",taruki="299383")
    path = OUT/"sansa.glb"
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.48,.58,-1],[0,8,26],101,None),
             ('interior',[.18,.16,-1],[0,10,0],22,(2,-3)),
             ('section',[-1,0,0],[0,12,28],102,(0,0)),
             ('joinery',[.76,.64,-1],[2,5.98,-5.3],4.8,None)]
    def filters(i):
        x,y,z = tri.mean(1).T
        if i==1:
            return (abs(x)<11)&(z<5)&(y<13)&(y>6.8)&~np.isin(roles,['kawara','fascia','taruki'])
        if i==3:
            tri[roles=='wing',:,1] += .46
            tri[roles=='pad',:,1] += .72
            tri[roles=='crown',:,1] += .87
            return (abs(x-2)<1.7)&(abs(z+5)<2)&(y<7)&np.isin(roles,['spine','wing','pad','crown'])
        return np.ones(len(tri),bool)
    compare('sansa',tri,rgb,views,filters)


if __name__=='__main__':
    main()
