"""python -m scripts.tokoname_plates [--reload]"""
import sys
import numpy as np
from core.architecture.tokoname import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(sole='904425',shoe='358588',journal='ce612e',collar='ffc348',
                  kick='dd985a',clay='eb6d31',brick='9e4128',keta='c73b22',
                  masu='ffb548',hijiki='ce4121',cap='427e81',head='edc384')
    path = OUT/'tokoname.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.71,.65,-1],[0,12,40],104,None),
             ('interior',[.39,.52,-1],[18,2,0],16,None),
             ('section',[0,0,-1],[0,7,0],56,None),
             ('joinery',[.63,.52,-1],[18,.49,0],1.96,None)]
    x,y,z = tri.mean(1).T
    def filters(i):
        if i==1:
            return (tri[:,:,2].max(1)<5.001)&(y<5.3)&((x>9)|np.isin(roles,['board','ishi']))
        if i==2:
            return (z>=0)&(tri[:,:,2].max(1)<5.001)&((tri[:,:,2].min(1)<4.99)|((z<=5)&(y<2.01)&(abs(x)<3.51)))
        if i==3:
            keep = (abs(x-18)<1)&(abs(z)<1)&np.isin(roles,['sole','shoe','journal','collar','kick'])
            mask = roles=='shoe'
            tri[mask,:,2] += .29*np.repeat(np.sign(z[mask].reshape(-1,200).mean(1)),200)[:,None]
            tri[np.isin(roles,['journal','collar','kick']),:,1] += .19
            tri[roles=='kick',:,1] += .39
            return keep
        return np.ones(len(tri),bool)
    compare('tokoname',tri,rgb,views,filters)


if __name__=='__main__':
    main()
