"""python -m scripts.shinchi_plates [--reload]"""
import sys
import numpy as np
from core.architecture.shinchi import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(silk='e93518',jade='159783',amber='ffb523',crest='f79621',horn='ffce65',
                  ivory='fff9e8',pupil='202134',post='ae291b',arm='e9631b',baluster='bd3020',
                  fork='dc5923',pin='ffd251',tongue='299584',bridge='389b91',hoop='eda025')
    path = OUT/'shinchi.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[1,.63,-.52],[0,9,0],97,None),
             ('interior',[.42,.21,-1],[43,9,0],31,None),
             ('section',[1,0,0],[0,10,0],49,None),
             ('joinery',[.52,.44,1],[0,8,.65],4.1,None)]
    x,y,z = tri.mean(1).T
    def filters(i):
        if i==1:
            return (z>-11.9)&(x>18)&~np.isin(roles,['rafter','kawara','ridge'])
        if i==2:
            return (abs(x)<2.3)|np.isin(roles,["board","girder","plate","ridge"])
        if i==3:
            keep = (abs(x)<1.2)&(abs(z)<1)&np.isin(roles,['bridge','tongue','pin','fork'])
            mask = roles=='fork'
            tri[mask,:,2] += .65*np.sign(z[mask,None])
            tri[roles=='pin',:,2] += 1.85
            return keep
        return np.ones(len(tri),bool)
    compare('shinchi',tri,rgb,views,filters)


if __name__=='__main__':
    main()
