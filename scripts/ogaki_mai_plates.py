"""python -m scripts.ogaki_mai_plates [--reload]"""
import sys
import numpy as np
from core.architecture.ogaki_mai import fixed, groups
from .inuyama_tsuru_plates import export_rig
from .tenshukaku_plates import COLORS, OUT, compare, reload


def build(path):
    COLORS.update(street='777771',beni='cf2421',indigo='183d77',jade='008978',silk='fff2cc',gold='ffc042',ivory="fff9e1",ink="162039",vermilion="fa4821",lever="da9846",toggle="b93d22",horn="eac675",quill="87421a",ear='cb7139',mast='9e4a26',runner='a22519',spar='eaab58',stay='b34422',peg='272336',button='ffba2a',lantern='ff9e36',gilt='ffbf36')
    COLORS.update(hinoki='e89c49',rocker='af2419',washer='ffba2a',cord='fff4ce',lacquer='941722')
    export_rig(path,fixed,groups)

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    path = OUT/'ogaki_mai.glb'
    if '--reload' not in sys.argv:
        build(path)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.32,.43,-1],[19,10,-10],196,None),
             ('interior',[.43,.52,-1],[0,15,0],38,(2,-3)),
             ('section',[.1,.16,-1],[18,8.5,-25],23,None),
             ('joinery',[-.75,.38,-1],[20.4,14.7,-25.88],3.9,None)]
    x,y,z = tri.mean(1).T
    def filters(i):
        if i==1:
            return (z>-11)&(y<24)&~np.isin(roles,['plaster','kawara','renji'])
        if i==2:
            return (abs(x-18)<6)&(z>-26.55)&(z<-20)&((y>9.75)|~np.isin(roles,['street','silk','indigo','beni','jade','gold']))
        if i==3:
            keep = (x>19)&(x<23)&(y>13)&(abs(z+25.88)<.4)&np.isin(roles,["hinoki","washer","button","peg"])
            stack = keep&(roles!="peg")
            # Snap triangle centroids to the part plane before exploding.
            offset = z[stack]+25.88
            step = np.where(roles[stack]=="washer",.02,0.)
            planes = np.round((offset-step)/.04)*.04+step
            planes[roles[stack]=="button"] = .31*np.sign(offset[roles[stack]=="button"])
            tri[stack,:,2] += 3*planes[:,None]
            return keep
        return np.ones(len(x),bool)
    compare('ogaki_mai',tri,rgb,views,filters)


if __name__=='__main__':
    main()
