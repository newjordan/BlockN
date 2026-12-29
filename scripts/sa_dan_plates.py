"""python -m scripts.sa_dan_plates [--reload]"""
import sys
import numpy as np
from core.architecture.sa_dan import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(head='ca5724',blade='198882',tusk='ffc041',red='c33222',ivory='ffedca',
                  coal='252029',ochre='f8a931',bamboo='685436',rush='947143',crest='382830',
                  mat='ffbf52',bench='922f20',mast='5a2821',pale='ba6129',tie='ad3521')
    path = OUT/'sa_dan.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,r = reload(path)
    views = [('exterior',[.18,.63,-1],[0,10,29],154,None),
             ('interior',[.42,.57,-1],[0,6,57],23,None),
             ('section',[-1,0,0],[0,12,52],36,None),
             ('joinery',[.72,.54,-1],[0,15,54],5.6,None)]
    x,y,z = tri.mean(1).T.copy()
    saved = []
    def filters(i):
        if i==1:
            keep = (abs(x)<8)&(tri[:,:,2].max(1)>49)&(tri[:,:,1].min(1)<8)&~((x>5)&(r=='pale'))
            saved.append((keep,tri[keep].copy()))
            tri[keep,:,2] = np.maximum(49,tri[keep,:,2])
            tri[keep,:,1] = np.minimum(8,tri[keep,:,1])
            return keep
        if i==2:
            mask,original = saved.pop()
            tri[mask] = original
            return (x>-.4)&(x<8)&(z>33)
        if i==3:
            keep = (abs(z-54)<.75)&(abs(x)<7)&np.isin(r,['blade','head','tusk'])
            tri[r=='head'] += [0,1.38,0]
            for s in (-1,1):
                tri[(r=='tusk')&(x*s>0)] += [s*1.15,.28,0]
            return keep
        return np.ones(len(x),bool)
    compare('sa_dan',tri,rgb,views,filters)


if __name__=='__main__':
    main()
