"""python -m scripts.duyet_plates [--reload]"""
import sys
import numpy as np
from core.architecture.duyet import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(fork='ba301e',arm='df8633',cotter='34b69f',pillar='b42513',tie='c03924',
                  kawara='ce7824',roll='f9b537',ridge='227465',crest='26877c',dragon='46ac87',
                  gold='ffcf4a',frieze='ad1814',curtain='ce2528',silk='952033',stage='e79f59',
                  lattice='d73523',screen='207569',seat='dc3322',principal='d76928')
    path = OUT/'duyet.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.62,.55,-1],[0,9,0],83,None),
             ('interior',[-1,.42,-.5],[12,5,2],34,None),
             ('section',[1,0,0],[0,11,0],43,(0,0)),
             ('joinery',[.72,.58,-1],[0,7.55,11.7],4.5,None)]

    def filters(i):
        x,y,z = tri.mean(1).T
        if i==1:
            return (y<12)&((z>-5)|(roles=='ishi'))&~np.isin(roles,['rafter','kawara','roll','purlin'])
        if i==2:
            return (abs(x)<2.1)|np.isin(roles,['ishi','ridge','approach'])
        if i==3:
            keep = (abs(x)<1)&((y>6)|(roles=='fork')&(y>4))&(z>5)&np.isin(roles,['fork','arm','cotter'])
            tri[keep&(roles=='cotter')] += [1.55,.15,0]
            tri[keep&(roles=='arm')] += [0,1,0]
            return keep
        return np.ones(len(tri),bool)
    compare('duyet',tri,rgb,views,filters)


if __name__=='__main__':
    main()
