"""python -m scripts.suwa_onbashira_plates [--reload]"""
import sys
import numpy as np
from core.architecture.suwa_onbashira import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(red='c33419',jade='148669',gold='ffba24',ridge='21445b',seat='a14213',
                  shear='e58437',socket='138375',cotter='ffca14',fir='a84a16',rope='ffbc49')
    path = OUT/'suwa_onbashira.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.41,.46,-1],[0,17,10],211,None),
             ('interior',[.46,.32,-1],[0,10,11],29,None),
             ('section',[0,0,-1],[0,23,18],49,None),
             ('joinery',[.84,.76,-1],[5,1.67,4],5.8,None)]
    x,y,z = tri.mean(1).T.copy()
    def filters(i):
        if i==1:
            return (abs(x)<13)&(z>1)&((y<18)|np.isin(roles,["shear","rope"]))&((x<6.4)|(y<6)|(roles=="fir")) & ~((x>5.9)&(y>5.59)&(roles=="nuki"))
        if i==2:
            log = (abs(x)<2)&(roles=='fir')
            tri[log,:,2] = np.clip(tri[log,:,2],17.4,26)
            return log | ((abs(x)<13)&(z>=17.4)&(z<26))
        if i==3:
            keep = (x>2)&(z<6)&(z>2)&(y<3.5)&np.isin(roles,['socket','shear','cotter'])
            socket = keep&(roles=='socket')
            a,b,c = tri[socket].transpose(1,0,2)
            side = np.sign(z[socket]-4)
            seam = abs(z[socket]-4)<1e-6
            side[seam] = -np.sign(np.cross(b-a,c-a)[seam,2])
            tri[socket,:,2] += side[:,None]*.87
            tri[keep&(roles=='shear'),:,1] += .8
            tri[keep&(roles=='cotter')] += [1.62,.66,0]
            rgb[keep] *= 1.3
            return keep
        return np.ones(len(x),bool)
    compare('suwa_onbashira',tri,rgb,views,filters)


if __name__=='__main__':
    main()
