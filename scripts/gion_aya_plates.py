"""python -m scripts.gion_aya_plates [--reload]"""
import sys
import numpy as np
from core.architecture.gion_aya import fixed, groups
from .inuyama_tsuru_plates import export_rig
from .tenshukaku_plates import COLORS, OUT, compare, reload


def build(path):
    COLORS.update(street='777771',beni='cf2421',indigo='183d77',jade='008978',silk='fff2cc',gold='ffc042',ivory="fff9e1",ink="162039",vermilion="fa4821",lever="da9846",toggle="b93d22",horn="eac675",quill="87421a",ear='cb7139',mast='9e4a26',runner='a22519',spar='eaab58',stay='b34422',peg='272336',button='ffba2a',lantern='ff9e36',gilt='ffbf36')
    COLORS.update(heald="ec9955",eye="b53921",guide="804022",boat="182b55",spool="ffb623",beam="cd743a")
    export_rig(path,fixed,groups)

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    path = OUT/'gion_aya.glb'
    if '--reload' not in sys.argv:
        build(path)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.61,.54,-1],[0,9,6],184,None),
             ('interior',[.48,.68,-1],[0,4,18],21,(2,10)),
             ('section',[.54,.22,-1],[0,9,0],21,(2,-.48)),
             ('joinery',[-.62,.42,-1],[0,13,0],8.6,None)]
    x,y,z = tri.mean(1).T
    def filters(i):
        if i==1:
            return (abs(x)<5)&(z>6)&(y<6)&~np.isin(roles,['plaster','tile','lath','gable','rafter'])
        if i==2:
            return (abs(x)<5)&(z>-5)&(z<5)&(roles!='street')
        if i==3:
            return (abs(x)<5)&(abs(z)<3)&(y>10.42)&(y<16)
        return np.ones(len(x),bool)
    compare('gion_aya',tri,rgb,views,filters)


if __name__=='__main__':
    main()
