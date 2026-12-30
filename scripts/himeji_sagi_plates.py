"""python -m scripts.himeji_sagi_plates [--reload]"""
import sys
import numpy as np
from core.architecture.himeji_sagi import fixed, groups
from .inuyama_tsuru_plates import export_rig
from .tenshukaku_plates import COLORS, OUT, compare, reload


def build(path):
    COLORS.update(street='777771',beni='cf2421',indigo='183d77',jade='008978',silk='fff2cc',gold='ffc042',ivory="fff9e1",ink="162039",vermilion="fa4821",lever="da9846",toggle="b93d22",horn="eac675",quill="87421a",ear='cb7139',mast='9e4a26',runner='a22519',spar='eaab58',stay='b34422',peg='272336',button='ffba2a',lantern='ff9e36',gilt='ffbf36')
    COLORS.update(socket="d68d48",tail="a62116",dog="172339",platform="923016")
    export_rig(path,fixed,groups)

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    path = OUT/'himeji_sagi.glb'
    if '--reload' not in sys.argv:
        build(path)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.32,.43,-1],[19,10,-10],195,None),
             ('interior',[.43,.52,-1],[0,15,0],38,(2,-3)),
             ('section',[.42,.23,-1],[18,10,-25],24,None),
             ('joinery',[1,1.65,-1],[18,15,-26],7.7,None)]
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
            keep = (abs(x-18)<1)&np.isin(roles,['socket','tail','dog'])
            for k in range(3):
                for role,d in [('socket',0),('dog',-.56),('tail',-.96)]:
                    depth = z+25
                    if role=="socket":
                        a,b,c = tri.transpose(1,0,2)
                        depth = depth-.08-.001*np.sign(np.cross(b-a,c-a)[:,2])
                    stage = np.rint(-depth/.48)
                    mask = keep&(roles==role)&(stage==k)
                    # Separate by stage and expose each blind chase.
                    tri[mask,:,0] += (k-1)*1.5
                    tri[mask,:,2] += d
            return keep
        return np.ones(len(x),bool)
    compare('himeji_sagi',tri,rgb,views,filters)


if __name__=='__main__':
    main()
