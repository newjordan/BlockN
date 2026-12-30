"""python -m scripts.inuyama_azusa_plates [--reload]"""
import sys
import numpy as np
from core.architecture.inuyama_azusa import fixed, groups
from .inuyama_tsuru_plates import export_rig
from .tenshukaku_plates import COLORS, OUT, compare, reload


def build(path):
    COLORS.update(street='777771',beni='cf2421',indigo='183d77',jade='008978',silk='fff2cc',gold='ffc042',ivory="fff9e1",ink="162039",vermilion="fa4821",lever="da9846",toggle="b93d22",horn="eac675",quill="87421a",ear='cb7139',mast='9e4a26',runner='a22519',spar='eaab58',stay='b34422',peg='272336',button='ffba2a',lantern='ff9e36',gilt='ffbf36')
    COLORS.update(bicep='e89c49',bracer='af2419',washer='ffba2a',cord='fff4ce',lacquer='941722')
    COLORS.update(bamboo="efb735",heart="923314",hinoki="ec9851",tip="242238")
    export_rig(path,fixed,groups)

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    path = OUT/'inuyama_azusa.glb'
    if '--reload' not in sys.argv:
        build(path)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.32,.43,-1],[19,10,-10],195,None),
             ('interior',[.43,.52,-1],[0,15,0],38,(2,-3)),
             ('section',[.19,.17,-1],[19,8.5,-25],22,None),
             ('joinery',[-.59,.42,-1],[21.35,16.1,-25],4.8,None)]
    x,y,z = tri.mean(1).T
    def filters(i):
        if i==1:
            return (z>-11)&(y<24)&~np.isin(roles,['plaster','kawara','renji'])
        if i==2:
            return (abs(x-18)<6)&(z>-25.6)&(z<-20)&((y>9.75)|~np.isin(roles,['street','silk','indigo','beni','jade','gold']))
        if i==3:
            keep = (abs(x-21.35)<2)&(y>14.05)&(y<18.4)&(abs(z+25)<.6)&np.isin(roles,['heart','bamboo','button','peg','tip','cord','grip'])
            for role,d in [('bamboo',.42),('button',.83)]:
                mask = keep&(roles==role)
                tri[mask,:,2] += d*np.sign(z[mask,None]+25)
            return keep
        return np.ones(len(x),bool)
    compare('inuyama_azusa',tri,rgb,views,filters)


if __name__=='__main__':
    main()
