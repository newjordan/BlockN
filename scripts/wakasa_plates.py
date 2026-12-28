"""python -m scripts.wakasa_plates [--reload]"""
import sys
import numpy as np
from core.architecture.wakasa import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(tide='417789',hashira='bf3722',pillar='bd301b',reed='dda769',weft='8e4925',
                  brace='bb6d36',gilt='ffc443',barrel='128e87',lip='c67332',key='ffca31',
                  handle='13867b',latch='13867b',axle='ecba28',left='e79739',right='e79739',
                  stop0='bd4022',stop1='bd4022',stop2='bd4022',port='ba4521',starboard='ba4521')
    path = OUT/'wakasa.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[-1,.51,-.64],[7,24,0],122,None),
             ('interior',[-.7,.43,-1],[0,18,2],17,None),
             ('section',[0,0,-1],[10,36,0],86,None),
             ('joinery',[.56,.54,-1],[0,17,0],7.5,None)]
    x,y,z = tri.mean(1).T
    def filters(i):
        if i==1:
            return ((abs(x)<5)&(z>-4.5)&(z<8.5)&(tri[:,:,1].max(1)>15.01)
                    &(tri[:,:,1].max(1)<22.8)&(~np.isin(roles,['reed','weft'])|(tri[:,:,2].min(1)>1.45))
                    | ((roles=='board')&(abs(x)<5)&(z>-4.5)&(z<8.5)&(y>14)&(y<15)))
        if i==2:
            return (tri[:,:,2].max(1)>-1.4)&(tri[:,:,2].min(1)<2)&(roles!='tide')
        if i==3:
            offsets = dict(axle=(0,0,1.1),port=(0,0,-.62),starboard=(0,0,.62),
                           left=(0,.42,0),right=(0,.42,0),key=(0,0,-1.48),
                           barrel=(0,0,0),handle=(0,0,0),lip=(0,0,0),latch=(0,0,0))
            offsets.update({'stop'+str(k):(0,0,-.62) for k in range(3)})
            keep = (abs(x)<4)&(abs(z)<2)&np.isin(roles,list(offsets))
            for role,d in offsets.items():
                tri[keep&(roles==role)] += d
            return keep
        return np.ones(len(tri),bool)
    compare('wakasa',tri,rgb,views,filters)


if __name__=='__main__':
    main()
