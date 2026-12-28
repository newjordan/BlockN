"""python -m scripts.mandalay_plates [--reload]"""
import sys
import numpy as np
from core.architecture.mandalay import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    COLORS.update(comb='df672a', blade='ffaa41', drift='30cfc1', gold='ffbf38',
                  jade='147167', emerald='235550', crest='ffca52', lotus='f7b339',
                  teak='ae3720', pendant='f79230', deck='ac622e', plate='b73218',
                  shingle='206563', kawara='216a65', gilt='ffc747', flame='ffca52',
                  hti='ffce52', spire='fbb638', halo='ffc541', throne='c13723', dais='aa3120',
                  shaft='ae3720', grille='c44227', fork='ed9142', hammer='bd4826', pin='37cbbc',
                  plinth='ba7951', mat='ffdf87', screen='bd4826', transfer='de8651')
    path = OUT/'mandalay.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.48,.52,-1],[0,15,-12],112,None),
             ('interior',[.42,.26,-1],[0,7,2],29,None),
             ('section',[1,0,0],[0,21,-16],79,None),
             ('joinery',[.74,.85,-1],[0,10.94,-40],6.4,None)]
    x,y,z = tri.mean(1).T

    def filters(i):
        if i==1:
            return (z>-8)&(abs(x)<15)&(y<12)
        if i==2:
            return (tri[:,:,0].min(1)<2.25)&(tri[:,:,0].max(1)>-2.25)
        if i==3:
            keep = (abs(x)<1.5)&(z<-37)&(y<11)&np.isin(roles,['comb','blade','drift'])
            tri[keep&(roles=='drift'),:,0] += 1.65
            tri[keep&(roles=='blade'),:,1] += 1.2
            return keep
        return np.ones(len(tri),bool)
    compare('mandalay',tri,rgb,views,filters)


if __name__ == '__main__':
    main()
