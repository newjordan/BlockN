"""python -m scripts.mawari_plates [--reload]"""
import sys
import numpy as np
from core.architecture import mawari
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(silk='f8c882',sun='df3619',moon='fff1c2',night='20365a',mat='daa660',
                  curtain='b42812',roller='3a6576',fork='ba461a',journal='ee963a',
                  tenon='ffd14e',race='d29546',diagonal='ffa53d',chord='ab3815')
    path = OUT/'mawari.glb'
    if '--reload' not in sys.argv:
        export(path,mawari.members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.56,.39,-1],[0,14,0],82,None),
             ('interior',[.24,.65,-1],[0,5,4],58,None),
             ('section',[1,.04,.02],[10,15,0],56,None),
             ('joinery',[1,.58,.53],[10,1,17],3.9,None)]

    def filters(i):
        x,y,z = tri.mean(1).T
        if i==1:
            return (y<16)&(z>-20)&(z<20.1)&(abs(x)<25)
        if i==2:
            return (x>=8)&(x<11.5)&(roles!='ishi')
        if i==3:
            keep = (abs(x-10)<.65)&(abs(z-17)<1.01)&np.isin(roles,['fork','tenon','sole','journal','roller'])
            for role,d in [('fork',.26),('tenon',.67)]:
                mask = roles==role
                tri[mask,:,2] += np.sign(z[mask]-17)[:,None]*d
            tri[roles=='roller',:,1] += .78
            return keep
        return np.ones(len(tri),bool)
    compare('mawari',tri,rgb,views,filters)


if __name__=='__main__':
    main()
