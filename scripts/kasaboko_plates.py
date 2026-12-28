"""python -m scripts.kasaboko_plates [--reload]"""
import sys
import numpy as np
from core.architecture.kasaboko import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(amber='ffcf62',rose='e43528',jade='289882',indigo='554485',gold='ffbd45',
                  ground='494454',rim='432323',hashira='d33823',masu='20786f',tyre='392429',
                  runner='a74c29',shoe='e8ae65',draw='ffbd29',hub='bf3418',spoke='bd7742',
                  rail='da3219',pillar='bd3920',deck='9e4228')
    path = OUT/'kasaboko.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.43,.55,-1],[0,13,0],108,None),
             ('interior',[.78,.44,-1],[0,4.6,-26],14,None),
             ('section',[1,0,0],[0,18,0],80,None),
             ('joinery',[1,.38,-.58],[2,1.7,-28.5],6.2,None)]
    x,y,z = tri.mean(1).T
    stock = tri.copy()
    def filters(i):
        if i==1:
            return (abs(z+26)<6)&(abs(x)<6)&(y<9.21)&(roles!='ground')&(roles!='deck')
        if i==2:
            keep = (tri[:,:,0].max(1)>-2.3)&(tri[:,:,0].min(1)<2.3)
            tri[:,:,0] = np.clip(tri[:,:,0],-2.3,2.3)
            tri[np.isin(roles,["ishi","ground","deck","purlin"])] = stock[np.isin(roles,["ishi","ground","deck","purlin"])]
            return keep
        if i==3:
            tri[:] = stock
            keep = (abs(z+28.5)<3)&(x>-.1)&(x<4)&np.isin(roles,['runner','draw','shoe'])
            tri[roles=='draw',:,2] -= 1.45
            tri[roles=="draw",:,1] -= .83
            tri[roles=='runner',:,0] -= 1.15
            tri[roles=='runner',:,2] = np.clip(tri[roles=='runner',:,2],-29.9,-27.1)
            tri[np.isin(roles,['shoe','axle']),:,1] -= 1.31
            return keep
        return np.ones(len(tri),bool)
    compare('kasaboko',tri,rgb,views,filters)


if __name__=='__main__':
    main()
