"""python -m scripts.ukikyo_plates [--reload]"""
import sys
import numpy as np
from core.architecture.timber_monuments import builder
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(pond='4f919b', ramp='ebb371', runner='734133', spoke='db4923', head='ffbf40',
                  rail='ea4929', baluster='be3519', column='a33722', pier='a02c24', mast='bc3921',
                  kawara='225164', fascia='fff4bf', strap='d73b1a', clasp='fac952', screen='efd38c',
                  paper='fff1ba', indigo='375594', gilt='ffb12e', desk='b64926', crown='852324')
    path = OUT/'ukikyo.glb'
    if '--reload' not in sys.argv:
        export(path,builder('ukikyo'))
    tri,rgb,roles = reload(path)
    views = [('exterior',[.4,.46,-1],[0,12,0],94,None),
             ('interior',[.55,.52,-1],[0,16,2],21,(2,-1)),
             ('section',[0,0,-1],[0,16,0],85,(2,0)),
             ('joinery',[.68,.65,-1],[-22.6,1.82,.17],6.5,None)]

    def filters(i):
        x,y,z = tri.mean(1).T
        if i==1:
            return (y<21)&(y>12)&(abs(x)<16)&(roles!="pier")
        if i==3:
            keep = (x>-26)&(x<-19)&(abs(z)<1.2)&(y<2)&np.isin(roles,['spoke','head','column'])
            # Select complete eight-vertex-profile heads, not stray faces of adjacent laps.
            heads = tri[roles=="head"].reshape(-1,28,3,3).mean((1,2))
            keep[roles=="head"] = np.repeat(np.linalg.norm(heads-[-24.3,1.34,.12],axis=1)<.2,28)
            tri[roles=='head',:,1] += .88
            return keep
        return np.ones(len(tri),bool)
    compare('ukikyo',tri,rgb,views,filters)


if __name__=='__main__':
    main()
