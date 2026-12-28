"""python -m scripts.falun_plates [--reload]"""
import sys
import numpy as np
from core.architecture.falun import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(red='af3928',trim='fff3cf',earth='98826a',shake='454353',copper='36877e',
                  draw='dd7c34',rocker='b64923',upright='ce5124',bow='309084',pin='ffcf43',
                  pitman='408896',ram='c45c2b',strut='945831',bearing='ad7342')
    path = OUT/'falun.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.56,.48,1],[0,15,0],106,None),
             ('interior',[.54,.37,1],[1,8,16],20,None),
             ('section',[1,0,0],[0,9,16],21,None),
             ('joinery',[.58,.32,1],[.8,11.5,16],6.7,None)]

    def filters(i):
        x,y,z = tri.mean(1).T
        if i==1:
            return (abs(x)<12)&(z>11)&(z<18.4)&~np.isin(roles,['shake','ridge','tie'])
        if i==2:
            return (z>11)&(x>=-.6)&(x<3.6)
        if i==3:
            keep = (abs(x)<4)&(z>14)&np.isin(roles,['upright','rocker','bow','pin','bearing'])&(y>9)
            tri[keep&(roles=='bow')] += [0,0,.52]
            tri[keep&(roles=='pin')] += [0,0,1.7]
            return keep
        return np.ones(len(tri),bool)
    compare('falun',tri,rgb,views,filters)


if __name__=='__main__':
    main()
