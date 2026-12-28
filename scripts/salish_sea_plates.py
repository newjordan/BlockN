"""python -m scripts.salish_sea_plates [--reload]"""
import sys
import numpy as np
from core.architecture.salish_sea import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(jaw="df8337",binding="20baba",spine="ffcb66",crown="8c3821",
                  lip="db4925",hull="733521",ochre="cb431c",cedar="ffbc62",shake="416575",
                  lantern="efa736",trim="da5821",seat="f7bb70",pillar="5b3121")
    path = OUT/"salish_sea.glb"
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.58,.59,1],[0,14,0],152,None),
             ('interior',[.42,.55,1],[0,16,21],58,None),
             ('section',[0,0,1],[0,18,0],44,None),
             ('joinery',[.65,.55,1],[0,36.55,0],5.6,None)]
    x,y,z = tri.mean(1).T
    def filters(i):
        if i==1:
            keep = (abs(x)<18)&(z>1)&(z<39)&~np.isin(roles,["shake","trim","lantern"])
            tiers = (abs(x)<18)&(roles=="tier")
            tri[tiers,:,2] = np.clip(tri[tiers,:,2],1,39)
            return keep|tiers
        if i==2:
            return (abs(x)<18)&((abs(z-20)<2.001)|(roles=="tier"))
        if i==3:
            keep = (abs(x)<2)&(abs(z)<2)&np.isin(roles,['jaw','binding','crown','spine'])
            tri[keep&(roles=='spine'),:,1] += 1.05
            tri[keep&(roles=='jaw'),:,0] += np.sign(x[keep&(roles=='jaw')])[:,None]*.32
            tri[keep&(roles=='binding'),:,2] += np.sign(z[keep&(roles=='binding')])[:,None]*1.12
            tri[keep&(roles=="binding"),:,1] += 1.26
            return keep
        return np.ones(len(tri),bool)
    compare('salish_sea',tri,rgb,views,filters)


if __name__=='__main__':
    main()
