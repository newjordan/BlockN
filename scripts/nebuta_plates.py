"""python -m scripts.nebuta_plates [--reload]"""
import sys
import numpy as np
from core.architecture.nebuta import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(red='ec3926',gold='ffbd37',paper='fff1bd',ink='242843',sun='ed711a',
                  spoke='f8b140',socket='cb4526',boss='217575',arch='c17942',kawara='265570',
                  street='a18465',hashira='b53223',axle='614434',stop='ffd46a')
    path = OUT/'nebuta.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.42,.62,1],[0,13,0],133,None),
             ('interior',[.27,.27,1],[33,7,28],25,None),
             ('section',[0,0,1],[11,16,20],35,None),
             ('joinery',[.7,.48,1],[11,20.1,49.6],3.45,None)]
    x,y,z = tri.mean(1).T
    def filters(i):
        if i==1:
            return ((x>22)&(x<44)&(z>12)&(z<37)&
                    ~np.isin(roles,['kawara','gold','arch'])&~((roles=='red')&((y>11)|(abs(x-33)>7.6))))
        if i==2:
            return (abs(x-11)<10)&(z>9)&(z<23)
        if i==3:
            keep = (abs(z-49.6)<.095)&(abs(x-11)<1)&np.isin(roles,['socket','boss','spoke'])
            tri[keep&(roles=='spoke'),:,1] += .84
            tri[keep&(roles=='boss'),:,1] -= .16
            return keep
        return np.ones(len(tri),bool)
    compare('nebuta',tri,rgb,views,filters)


if __name__=='__main__':
    main()
