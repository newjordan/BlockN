"""python -m scripts.taki_plates [--reload]"""
import sys
import numpy as np
from core.architecture import taki
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(pool='20637a',water='61bfd0',spray='a3e0eb',foam='e6ffff',paper='fff1d3',
                  pin='ffb725',ear='b33818',tongue='e49945',seat='82441e',deck='e08239',
                  strutarm='bf501f',mast='cc3515',rail='ec321c',rope='ffc256',stay='ffc256')
    path = OUT/'taki.glb'
    if '--reload' not in sys.argv:
        export(path,taki.members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.23,.35,-1],[0,-3,1],99,None),
             ('interior',[-1,.55,-.46],[31,3,0],29,None),
             ('section',[.03,.08,-1],[0,-7,0],49,None),
             ('joinery',[.74,.48,-1],[4,-1.9,-3],4.5,None)]

    def filters(i):
        x,y,z = tri.mean(1).T
        if i==1:
            return (x>21)&(tri[:,:,1].max(1)<6.2)&(z>-8)&(y>=0)&(roles!='kawara')
        if i==2:
            return (abs(z)<3.6)&(abs(x)<=20)&~np.isin(roles,["pool","foam","spray","water","ishi"])
        if i==3:
            keep = (abs(x-4)<.6)&(abs(z+3)<.8)&np.isin(roles,['pin','ear','tongue','seat'])
            mask = roles=='ear'
            tri[mask,:,2] += np.sign(z[mask]+3)[:,None]*.42
            tri[roles=='pin',:,2] -= 1.68
            tri[roles=="pin",:,1] -= .65
            tri[roles=='seat',:,1] -= .2
            return keep
        return np.ones(len(tri),bool)
    compare('taki',tri,rgb,views,filters)


if __name__=='__main__':
    main()
