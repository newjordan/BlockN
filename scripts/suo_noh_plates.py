"""python -m scripts.suo_noh_plates [--reload]"""
import sys
import numpy as np
from core.architecture.suo_noh import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(hashira="c33418",gilt="ffcc24",deck="cd9557",apron="c38848",amber='ffae27',post='bd3014',paper='ffecc6',plate='bd4e22',hijiki='cd4821',
                  sea="327888",jar="d75929",foot="8e451d",chigiri="ffcc22",throat="da9247",cedar="ffdb98",pine="246244",rail="e73712",walk="cf9354",masu="f7a337")
    path = OUT/'suo_noh.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.57,1.14,-1],[0,5,9],122,None),
             ('interior',[-.44,.34,-1],[0,2,0],21,None),
             ('section',[-1,0,0],[0,4,0],26,(0,-.01)),
             ('joinery',[.66,.74,-1],[0,-1.32,0],4.45,None)]

    def filters(i):
        x,y,z = tri.mean(1).T
        if i==1:
            return (abs(x)<6.4)&(abs(z)<6.4)&(y<6.46)&(y>=-.13)&~np.isin(roles,["walk","kawara","rail","masu","makito","hijiki","spring"])
        if i==2:
            return (abs(x)<6.4)&(abs(z)<10)&(roles!="sea")
        if i==3:
            keep = (abs(x)<1)&(abs(z)<.65)&np.isin(roles,['foot','jar','chigiri','throat'])
            tri[keep&(roles=='chigiri')] += [0,.54,0]
            tri[keep&(roles=="throat")] += np.sign(z[keep&(roles=="throat")])[:,None,None]*[0,0,.65]
            tri[keep&(roles=='jar')] += [0,1.42,0]
            return keep
        return np.ones(len(tri),bool)
    compare('suo_noh',tri,rgb,views,filters)


if __name__=='__main__':
    main()
