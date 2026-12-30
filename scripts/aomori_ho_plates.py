"""python -m scripts.aomori_ho_plates [--reload]"""
import sys
import numpy as np
from core.architecture.aomori_ho import fixed, groups
from .inuyama_tsuru_plates import export_rig
from .tenshukaku_plates import COLORS, OUT, compare, reload


def build(path):
    COLORS.update(street='777771',beni='cf2421',indigo='183d77',jade='008978',silk='fff2cc',gold='ffc042',ivory="fff9e1",ink="162039",vermilion="fa4821",lever="da9846",toggle="b93d22",horn="eac675",quill="87421a",ear='cb7139',mast='9e4a26',runner='a22519',spar='eaab58',stay='b34422',peg='272336',button='ffba2a',lantern='ff9e36',gilt='ffbf36')
    COLORS.update(hinoki='e89c49',rocker='af2419',washer='ffba2a',cord='fff4ce',lacquer='941722')
    COLORS.update(water="39778b",sole="85532c",strake="b86938",comb="ad2a1c",slot="eca74d",ankle="d58039",bearing="b34622",tooth="293448",cap="ffc042",guide="be4422",shaft="fcaf38")
    export_rig(path,fixed,groups)

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    path = OUT/'aomori_ho.glb'
    if '--reload' not in sys.argv:
        build(path)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.32,.43,-1],[19,10,-10],151,None),
             ('interior',[.43,.52,-1],[0,15,0],38,(2,-3)),
             ('section',[.1,.16,-1],[18,6,-21],23,None),
             ('joinery',[-.75,.38,-1],[18,6,-21],12,None)]
    x,y,z = tri.mean(1).T
    def filters(i):
        if i==1:
            return (z>-11)&(y<24)&~np.isin(roles,['plaster','kawara','renji'])
        if i==2:
            return (abs(x-18)<10)&(z>-21.32)&(z<-18)&(roles!='water')
        if i==3:
            keep = (abs(x-18)<7)&(abs(z+21)<.35)&np.isin(roles,['comb','tooth','button','slot','ankle','bearing','peg','cap'])
            for role,d in [('comb',1.35),('button',-1),('cap',-1),('bearing',1.35)]:
                tri[keep&(roles==role),:,2] += d
            return keep
        return np.ones(len(x),bool)
    compare('aomori_ho',tri,rgb,views,filters)


if __name__=='__main__':
    main()
