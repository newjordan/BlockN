"""python -m scripts.fjord_plates [--reload]"""
import sys
import numpy as np
from core.architecture import fjord
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(bronze="db9942",bolt="38a299",head="38a299",tusk="ff4422",standard="c58946",tar='453638',pine='654433',pitch='513831',crest='bf7237',comb='ca8041',
                  dragon='bc672c',jaw='cf853f',horn='efaf51',eye='ffdc57',tooth='ae5c2c',
                  gablewood='884d2e',mast='ae6a37',scissor='e6a050',torus='ebad59',pin='ffe589',
                  jamb='884322',vine='ffbf56',boss='ffcf69',knee='db894b',pad='938881',saltire='d28b4b')
    COLORS.update(fjord="497b91",rock="877c73",rising="ed9c45",falling="ae4224",drift="ffdb52",stud="ce7942",screen="91603b",pile="57352b")
    path = OUT/'fjord.glb'
    if '--reload' not in sys.argv:
        export(path,fjord.members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[1,.6,-.53],[0,8,-22],99,None),
             ('interior',[.23,-.12,-1],[0,7,-37],14,(2,-42)),
             ('section',[0,0,-1],[0,.5,-30],30,(2,-34.1)),
             ('joinery',[.88,.45,-1],[0,8,-40],3.4,None)]

    def filters(i):
        x,y,z = tri.mean(1).T
        if i==3:
            keep = (abs(z+40)<.6)&np.isin(roles,['rising','falling','drift'])
            for role,offset in [('rising',.55),('falling',-.55),('drift',-1.36)]:
                tri[keep&(roles==role),:,2] += offset
            return keep
        if i in (1,2):
            return (tri[:,:,2].min(1)<=-18)&(roles!='fjord')
        return np.ones(len(tri),bool)
    compare('fjord',tri,rgb,views,filters)


if __name__=='__main__':
    main()
