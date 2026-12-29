"""python -m scripts.nagasaki_jaodori_plates [--reload]"""
import sys
import numpy as np
from core.architecture.nagasaki_jaodori import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(jade='177871',scale='38a394',rib='58bfb4',ridge='edaa32',hashira='b72c17',
                  fork='db843f',leaf='e3ad67',webeye='ba521e',struteye='aa3219',axle='542e1b',
                  cotter='eb3415',tail='633724',lamp='ed3916',gold='ffcd51',ink='261c1a',
                  hijiki='dc762e',rail='e33c22',web='dd8a42',chord='b55825',strut='ce6821')
    path = OUT/"nagasaki_jaodori.glb"
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.53,.69,-1],[0,12,0],151,None),
             ('interior',[.84,.32,-1],[0,12,0],34,(2,-5.4)),
             ('section',[1,0,0],[0,14,0],32,(0,0)),
             ('joinery',[.49,.36,-1],[0,20,-5],3.8,None)]
    x,y,z = tri.mean(1).T
    def filters(i):
        if i==2:
            return (abs(z)<8)&(tri[:,:,0].min(1)<1)&(tri[:,:,0].max(1)>-1)
        if i==1:
            return (abs(z)<8)&(abs(tri[:,:,0]).max(1)<12.95)&~np.isin(roles,['jade','scale','rib','ridge'])|(roles=='board')&(abs(z)<6)&(abs(x)<17)
        if i==3:
            keep = (abs(x)<.9)&(abs(z+5)<1)&(abs(y-20)<1)&np.isin(roles,
                ['fork','leaf','webeye','struteye','axle','head','tail','cotter'])
            tri[keep&(roles=='fork')] -= [.43,0,0]
            tri[keep&(roles=='leaf')] += [.47,.05,0]
            tri[keep&(roles=='webeye')] += [.44,.43,0]
            tri[keep&(roles=='struteye')] += [0,.54,0]
            tri[keep&(roles=='cotter')] -= [.6,0,0]
            return keep
        return np.ones(len(tri),bool)
    compare('nagasaki_jaodori',tri,rgb,views,filters)


if __name__=='__main__':
    main()
