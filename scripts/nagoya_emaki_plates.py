"""python -m scripts.nagoya_emaki_plates [--reload]"""
import sys
import numpy as np
from core.architecture.nagoya_emaki import fixed, groups
from .inuyama_tsuru_plates import export_rig
from .tenshukaku_plates import COLORS, OUT, compare, reload


def build(path):
    COLORS.update(street='777771',beni='cf2421',indigo='183d77',jade='008978',silk='fff2cc',gold='ffc042',ivory="fff9e1",ink="162039",vermilion="fa4821",lever="da9846",toggle="b93d22",horn="eac675",quill="87421a",ear='cb7139',mast='9e4a26',runner='a22519',spar='eaab58',stay='b34422',peg='272336',button='ffba2a',lantern='ff9e36',gilt='ffbf36')
    COLORS.update(sleeve="bd3521",cog="e8a346",barrel="965331",slat="643416",platform="923016")
    export_rig(path,fixed,groups)

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    path = OUT/'nagoya_emaki.glb'
    if '--reload' not in sys.argv:
        build(path)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.32,.43,-1],[19,10,-10],195,None),
             ('interior',[.43,.52,-1],[0,15,0],38,(2,-3)),
             ('section',[.42,.23,-1],[18,8,-25],21,None),
             ('joinery',[1,1.65,-1],[20.51,12,-25],7.4,None)]
    x,y,z = tri.mean(1).T
    def filters(i):
        if i==1:
            return (z>-11)&(y<24)&~np.isin(roles,['plaster','kawara','renji'])
        if i==2:
            lower = (abs(x-18)<5)&(z<-21)&(y<9.72)&(roles!="street")
            from core.architecture import projection
            cut,ids = projection._clip_near(tri[lower],-25)
            slots = np.flatnonzero(lower)[:len(ids)]
            tri[slots] = cut
            rgb[slots] = rgb[lower][ids]
            keep = (abs(x-18)<5)&(z<-21)&(y>=9.72)
            keep[slots] = True
            return keep
        if i==3:
            keep = (abs(x-20.51)<1)&(abs(z+25)<1)&(y>9.99)&np.isin(roles,['axle','sleeve','barrel','cog','peg'])
            for role,dx in [('axle',-1.8),('sleeve',-1.04),('barrel',1.49)]:
                tri[keep&(roles==role),:,0] += dx
            return keep
        return np.ones(len(x),bool)
    compare('nagoya_emaki',tri,rgb,views,filters)


if __name__=='__main__':
    main()
