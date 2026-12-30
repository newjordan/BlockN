"""python -m scripts.handa_cha_plates [--reload]"""
import sys
import numpy as np
from core.architecture.handa_cha import fixed, groups
from .inuyama_tsuru_plates import export_rig
from .tenshukaku_plates import COLORS, OUT, compare, reload


def build(path):
    COLORS.update(street='777771',beni='cf2421',indigo='183d77',jade='008978',silk='fff2cc',gold='ffc042',ivory="fff9e1",ink="162039",vermilion="fa4821",lever="da9846",toggle="b93d22",horn="eac675",quill="87421a",ear='cb7139',mast='9e4a26',runner='a22519',spar='eaab58',stay='b34422',peg='272336',button='ffba2a',lantern='ff9e36',gilt='ffbf36')
    COLORS.update(coupler='e89c49',rocker='af2419',spacer='ffba2a',cord='fff4ce',lacquer='941722')
    export_rig(path,fixed,groups)

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    path = OUT/'handa_cha.glb'
    if '--reload' not in sys.argv:
        build(path)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.32,.43,-1],[19,10,-10],183,None),
             ('interior',[.43,.52,-1],[0,15,0],38,(2,-3)),
             ('section',[.42,.23,-1],[19,8.5,-25],22,None),
             ('joinery',[-.59,.42,-1],[19.55,12.9,-25],7.4,None)]
    x,y,z = tri.mean(1).T
    def filters(i):
        if i==1:
            return (z>-11)&(y<24)&~np.isin(roles,['plaster','kawara','renji'])
        if i==2:
            return (x>14)&(x<24)&(z>-26.55)&(z<-20)&((y>9.75)|~np.isin(roles,['street','silk','indigo','beni','jade','gold']))
        if i==3:
            keep = (abs(x-19)<3)&(abs(z+25)<1.5)&np.isin(roles,['rocker','coupler','peg','spacer','button'])
            for role,d in [('spacer',.24),('coupler',.52),('button',.91)]:
                mask = keep&(roles==role)
                tri[mask,:,2] += d*np.sign(z[mask,None]+25)
            return keep
        return np.ones(len(x),bool)
    compare('handa_cha',tri,rgb,views,filters)


if __name__=='__main__':
    main()
