"""python -m scripts.apurimac_plates [--reload]"""
import sys
import numpy as np
from core.architecture.apurimac import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(river='33879d',hemp='ffcd62',flax='c88b3a',reed='efac38',net='ca7736',
                  straw='d49b51',rush='bf8039',bed='9f492d',lid='298383',drift='ffb531',
                  post='a84c2c',red='e44529',ochre='ffdf61',capital='df8b33',floor='bc966d')
    path = OUT/'apurimac.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.52,.65,-1],[0,3,0],108,None),
             ('interior',[-1,.36,-.37],[32,6,-4],25,(0,26)),
             ('section',[-1,0,0],[34,10,0],36,(0,33)),
             ('joinery',[-1,.68,-.65],[24.6,2,-7.8],2.15,None)]

    def filters(i):
        x,y,z = tri.mean(1).T
        if i==1:
            return (x>23)&(y<17)&~np.isin(roles,['straw','rush','ishi'])
        if i==2:
            return (x>31)&((x<37)|np.isin(roles,['purlin','ridge','floor']))&(y>-1)
        if i==3:
            keep = (y>1)&(x>23.79)&(x<25.46)&(abs(z+7.8)<.45)&np.isin(roles,['bed','lid','drift','hemp','flax','reed'])
            tri[keep&(roles=='lid'),:,1] += .32
            tri[keep&(roles=='drift'),:,1] += .85
            return keep
        return np.ones(len(tri),bool)
    compare('apurimac',tri,rgb,views,filters)


if __name__=='__main__':
    main()
