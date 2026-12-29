"""python -m scripts.thimphu_cham_plates [--reload]"""
import sys
import numpy as np
from core.architecture.thimphu_cham import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(ground='506655',apron='cead92',gold='ffbf45',red='a42618',ivory='fff5db',
                  blue='204cab',ochre='ee7318',jade='138b87',mask='382634',post='932b16',
                  header='dc8e39',arm='178882',kawara='813c2b',joist='bc5130')
    path = OUT/'thimphu_cham.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.49,.84,-1],[0,12,0],212,None),
             ('interior',[.16,.37,-1],[0,6,6],31,(2,-8)),
             ('section',[-1,0,0],[0,19,0],49,(0,-.04)),
             ('joinery',[.67,.94,-1],[0,10.18,13.38],5.9,None)]
    x,y,z = tri.mean(1).T.copy()
    def filters(i):
        if i==1:
            return (abs(x)<19)&(tri[:,:,2].max(1)>-8)&(z<21)&(y<15.19)&(roles!='ground')
        if i==2:
            return (tri[:,:,0].min(1)<8)&(tri[:,:,0].max(1)>-.04)&(abs(z)<23)&(roles!='ground')
        if i==3:
            keep = (abs(x)<=1)&(z>10)&(z<16)&(abs(y-10)<1)&np.isin(roles,['header','arm'])
            tri[keep&(roles=='arm')] += [-1.15,1.28,0]
            return keep
        return np.ones(len(x),bool)
    compare('thimphu_cham',tri,rgb,views,filters)


if __name__=='__main__':
    main()
