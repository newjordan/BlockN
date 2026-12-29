"""python -m scripts.takamatsu_tsuki_plates [--reload]"""
import sys
import numpy as np
from core.architecture.takamatsu_tsuki import members
from .nara_tokae_plates import rotate_groups
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def build(path):
    groups = []
    def stream():
        for i,(role,m) in enumerate(members()):
            if role=='pivot':
                start,pivot = i,m.bounds.mean(0)
            if role=='socket':
                groups.append((start,i,pivot))
            yield role,m
    export(path,stream,emission={'paper':[1,.63,.21]})
    rotate_groups(path,groups,'Tidal moons')


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(sea='327887',island='938168',paper='ffde93',gold='efaa27',hoop='b22614',
                  lattice='972c17',wedge='ffbc27',jaw='bb4624',bush='218b82',pivot='ebb569',
                  mast='b33722',tie='284846',hijiki='a92614',masu='edaa3a',rail='c8381b')
    path = OUT/'takamatsu_tsuki.glb'
    if '--reload' not in sys.argv:
        build(path)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.28,.64,-1],[0,6,-24],115,None),
             ('interior',[.32,.32,-1],[0,3.5,-52],24,None),
             ('section',[0,0,-1],[0,7,-48],26,None),
             ('joinery',[.65,.84,-1],[3.6,.5,-56],4.6,None)]
    x,y,z = tri.mean(1).T.copy()
    def filters(i):
        if i==1:
            return (abs(x)<9)&(abs(z+52)<9)&(y<7.02)&(y>-.2)&((z>-55)|(roles=='board'))
        if i==2:
            return (abs(x)<11)&(tri[:,:,2].max(1)>-51)&~np.isin(roles,['post','rail','beam'])&(z<-41)&(roles!='sea')
        if i==3:
            keep = (abs(x-3.6)<1.7)&(abs(z+56)<1)&np.isin(roles,['jaw','wedge','bush','pivot','collar'])
            # Coincident mating faces belong to opposite jaws; use winding at the seam.
            jaws = keep & (roles=='jaw')
            a,b,c = tri[jaws].transpose(1,0,2)
            dz = z[jaws]+56
            direction = np.where(abs(dz)<1e-6,-np.cross(b-a,c-a)[:,2],dz)
            tri[jaws,:,2] += .53*np.sign(direction)[:,None]
            tri[roles=='wedge',:,2] -= .83
            tri[roles=='bush'] += [0,.38,0]
            tri[np.isin(roles,['pivot','collar'])] += [0,1.19,0]
            return keep
        return np.ones(len(x),bool)
    compare('takamatsu_tsuki',tri,rgb,views,filters)


if __name__=='__main__':
    main()
