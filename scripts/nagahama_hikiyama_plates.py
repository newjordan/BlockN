"""python -m scripts.nagahama_hikiyama_plates [--reload]"""
import sys
import numpy as np
from core.architecture.nagahama_hikiyama import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(box='bd5b2b',heel='197d79',wedge='ffb921',hub='b53b22',journal='27a099',
                  red='c82918',gold='feba37',jade='138272',ink='243045',paper='ffeecf',
                  lamp='ff9734',deck='ecb864',plum='963662',mat='95ac78',roller='ffce42',
                  bed='994221',shoe='d98431',pillar='9f301b',seat='6f3426')
    path = OUT/'nagahama_hikiyama.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.34,.54,-1],[0,13,-9],200,None),
             ('interior',[.4,.58,-1],[0,3,3],39,None),
             ('section',[0,0,-1],[0,19,0],43,None),
             ('joinery',[.77,.55,-1],[0,1.57,0],4.65,None)]
    x,y,z = tri.mean(1).T.copy()
    original_y = tri[:,:,1].copy()
    def filters(i):
        if i==1:
            pillars = (roles=="pillar")&(abs(x)<15.4)&(z>-7.1)&(z<15.4)
            tri[pillars,:,1] = np.minimum(tri[pillars,:,1],9.98)
            return (abs(x)<15.4)&(z>-7.1)&(z<15.4)&((y<9.98)|(roles=="pillar"))
        if i==2:
            tri[:,:,1] = original_y
            return (abs(x)<19)&(z>-.3)&(z<18)
        if i==3:
            keep = (abs(x)<2)&np.isin(roles,['box','heel','wedge','journal','hub'])
            for role,delta in [('heel',[0,1,0]),('journal',[0,1,0]),('hub',[0,1.58,0]),('wedge',[.96,0,-.96])]:
                tri[keep&(roles==role)] += delta
            return keep
        return np.ones(len(x),bool)
    compare('nagahama_hikiyama',tri,rgb,views,filters)


if __name__=='__main__':
    main()
