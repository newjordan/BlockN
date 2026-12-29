"""python -m scripts.falun_koppar_plates [--reload]"""
import sys
import numpy as np
from core.architecture.falun_koppar import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(red='be3823',rust='92291c',glass='29455b',trim='ffedcd',post='703424',
                  copper='288575',seam='195853',gold='ffc634',flag='ec4122',ore='da6c31',
                  fork='c0632e',bed='24847d',peg='ffba21',lag='a64e20',hemp='ffd584',
                  brace='e3a660',spoke='d77934',bearing='387882',bucket='df723a')
    path = OUT/'falun_koppar.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.34,.32,-1],[0,25,7],149,None),
             ('interior',[.77,.46,-1],[0,40,0],21,None),
             ('section',[0,0,-1],[0,31,0],67,None),
             ('joinery',[.82,.47,-1],[0,41.3,-2.4],5.6,None)]
    x,y,z = tri.mean(1).T.copy()
    def filters(i):
        if i==1:
            return (abs(x)<7.1)&(z>-6)&(z<8.15)&(roles!="kawara")&(y<45.55)
        if i==2:
            return (abs(x)<9.1)&(z>-.4)&(z<8.15)&(roles!="kawara")
        if i==3:
            keep = (abs(x)<2)&(z<0)&np.isin(roles,['fork','bed','peg'])
            tri[keep&(roles=='fork'),:,1] += 1.1
            tri[keep&(roles=='bed'),:,1] -= .46
            for s in (-1,1):
                tri[keep&(roles=='peg')&(x*s>0)] += [s*.98,-.46,0]
            return keep
        return np.ones(len(x),bool)
    compare('falun_koppar',tri,rgb,views,filters)


if __name__=='__main__':
    main()
