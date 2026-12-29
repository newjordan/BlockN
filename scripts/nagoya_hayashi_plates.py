"""python -m scripts.nagoya_hayashi_plates [--reload]"""
import sys
import numpy as np
from core.architecture.nagoya_hayashi import members, groups
from .gifu_kagari_plates import animate_groups
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def build(path):
    COLORS.update(crank="e43c19",rocker="bb4723",peg="272035",cap="f7ac24",link="e4a451",pin="392034",boss="ffa415",standard="803824",bearing="d79a50",bachi="ffca65",wrap="b32822",mallet="ffdc87",aka="b61812",beni="df3720",hide="ffe8bd",stud="402734",hoop="292135",deck="c4864a",valance="b8241a",indigo="1b3262",silk="ffeebe",lantern="ffb51a")
    export(path,members,emission={'lantern':[1,.36,.03]})
    animate_groups(path,groups)


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    path = OUT/'nagoya_hayashi.glb'
    if '--reload' not in sys.argv:
        build(path)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.32,.43,-1],[19,10,-10],141,None),
             ('interior',[.43,.52,-1],[0,15,0],38,(2,-3)),
             ('section',[.22,.45,-1],[19,4,-34],10,None),
             ('joinery',[.55,.35,-1],[17,5.45,-34.5],3.9,None)]
    x,y,z = tri.mean(1).T
    def filters(i):
        if i==1:
            return (z>-11)&(y<24)&~np.isin(roles,['plaster','kawara','renji'])
        if i==2:
            return (x>14.5)&(x<23.5)&(abs(z+34)<3.5)&(roles!='court')&~((z<-34)&np.isin(roles,['aka','beni','hoop','stud']))
        if i==3:
            keep = (x>15)&(x<18.5)&(z<-34.1)&(abs(z+34.5)<.4)&(y>4)&np.isin(roles,['crank','rocker','link','peg','cap','bearing','boss','pin','standard','bachi'])
            for role,d in [('link',-.42),('bearing',.38),('standard',.38),('peg',-.29),('pin',.18),('boss',-.3)]:
                tri[keep&(roles==role),:,2] += d
            tri[keep&(roles=='cap')&(z<-34.5),:,2] -= .78
            return keep
        return np.ones(len(x),bool)
    compare('nagoya_hayashi',tri,rgb,views,filters)


if __name__=='__main__':
    main()
