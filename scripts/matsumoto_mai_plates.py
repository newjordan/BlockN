"""python -m scripts.matsumoto_mai_plates [--reload]"""
import sys
import numpy as np
from core.architecture.matsumoto_mai import members, groups
from .gifu_kagari_plates import animate_groups
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def build(path):
    COLORS.update(water='174960',strake='a95125',spindle='252136',gilt='ffb125',palm='ad3026',washer='2a534e',rib='df963c',washi='fff2ca',beni='cf231e',ai='164060',saffron='ffac23',link='fad461',knee='9d2a25',lamp='ffbb45',robe='a92434',obi='eeb337',hair='211b28',mask='ffe6c8',sleeve='ce3435')
    export(path,members,emission={'lamp':[1,.36,.03]})
    animate_groups(path,groups)


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    path = OUT/'matsumoto_mai.glb'
    if '--reload' not in sys.argv:
        build(path)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.32,.43,-1],[19,10,-4],141,None),
             ('interior',[.43,.52,-1],[0,15,0],38,(2,-3)),
             ('section',[.22,.45,-1],[20,3.9,-20],13,None),
             ('joinery',[.55,.35,-1],[20,3.65,-20],2.9,None)]
    x,y,z = tri.mean(1).T
    def filters(i):
        if i==1:
            return (z>-11)&(y<24)&~np.isin(roles,['plaster','kawara','renji'])
        if i==2:
            return (abs(x-20)<6.3)&(z<-17)&(z>-24)&(roles!='water')&~((roles=='strake')&(z<-20))
        if i==3:
            keep = (abs(x-20)<1.4)&(abs(z+20)<1)&(abs(y-3.65)<1.2)&np.isin(roles,['palm','grip','rib','spindle','washer','gilt','hilt'])
            for role,pitch in [('rib',.15),('washer',.15),('palm',.72),('grip',.72),('gilt',.84)]:
                mask = keep&(roles==role)
                offset = .075 if role=='washer' else 0
                center = pitch*np.rint((z[mask]+20-offset)/pitch)+offset
                tri[mask,:,2] += .65*center[:,None]
            tri[keep&(roles=='spindle'),:,2] -= .57
            return keep
        return np.ones(len(x),bool)
    compare('matsumoto_mai',tri,rgb,views,filters)


if __name__=='__main__':
    main()
