"""python -m scripts.otsu_koi_plates [--reload]"""
import sys
import numpy as np
from core.architecture.otsu_koi import members, groups
from .gifu_kagari_plates import animate_groups
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def build(path):
    COLORS.update(sun="e87424",moon="d9461f",shaft="784028",key="ffdb46",pillow="d69645",link="c9955f",lacquer="9e1a17",stud="282033",gold="ffae12",fin="ee5021",pearl="ffe396",ink="12152a",lake="174058",quay="96958a",blue="14519d",azure="22a9cd",foam="aeebff",beni="df3720",indigo="1b3262",silk="ffeebe",lantern="ffb51a")
    export(path,members,emission={'lantern':[1,.36,.03]})
    animate_groups(path,groups)


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    path = OUT/'otsu_koi.glb'
    if '--reload' not in sys.argv:
        build(path)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.32,.43,-1],[19,10,-10],141,None),
             ('interior',[.43,.52,-1],[0,15,0],38,(2,-3)),
             ('section',[.42,.23,-1],[20,7,-29],17,None),
             ('joinery',[.53,.32,-1],[20,12.64,-32],3.6,None)]
    x,y,z = tri.mean(1).T
    def filters(i):
        if i==1:
            return (z>-11)&(y<24)&~np.isin(roles,['plaster','kawara','renji'])
        if i==2:
            return (abs(x-20)<4)&(z<-23)&~np.isin(roles,['quay','lake','foam','blue','azure','silk','indigo','board','kawara'])&~((roles=='beni')&(z>-32))
        if i==3:
            keep = (abs(x-20)<1.6)&(abs(y-12.64)<1.3)&(abs(z+32)<1.5)&np.isin(roles,['shaft','key','sun','moon','trunnion','stop','pillow'])
            for role,d in [('sun',.39),('moon',-.39)]:
                tri[keep&(roles==role),:,1] += d
            tri[keep&(roles=='key'),:,2] -= .83
            return keep
        return np.ones(len(x),bool)
    compare('otsu_koi',tri,rgb,views,filters)


if __name__=='__main__':
    main()
