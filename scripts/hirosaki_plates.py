"""python -m scripts.hirosaki_plates [--reload]"""
import sys
import numpy as np
from core.architecture.hirosaki import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(snow='e4f0ff',ice='8daecb',light='ff9825',rail='ba3423',arm='984230',
                  jaw='238890',stem='ce8b54',post='ce8b54',kusabi='ffae24',taruki='b84a2c',
                  masu='ffae29',hijiki='b52e1a',brace='ca975c',tie='a63b25')
    path = OUT/'hirosaki.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.32,.52,1],[0,12,5],84,None),
             ('interior',[.4,.42,1],[0,9,0],19,None),
             ('section',[0,0,1],[0,16,0],35,None),
             ('joinery',[1,.65,.67],[4.5,9.96,0],3.7,None)]
    x,y,z = tri.mean(1).T
    local = (abs(x)<9)&(abs(z)<9)&(roles!='ice')
    def filters(i):
        if i==1:
            inside = local&(tri[:,:,2].max(1)<3.1)&(tri[:,:,1].min(1)<15)&(tri[:,:,1].max(1)>3)
            return inside
        if i==2:
            return local&(z<0)
        if i==3:
            keep = (abs(x-4.5)<.7)&(abs(z)<.8)&(abs(y-9.96)<.81)&np.isin(roles,['stem','jaw','kusabi'])
            jaw = keep&(roles=='jaw')
            tri[jaw,:,2] += .56*np.sign(z[jaw,None])
            key = keep&(roles=='kusabi')
            tri[key,:,0] += .86
            tri[key,:,2] += .43*np.sign(x[key,None]-4.5)
            return keep
        return np.ones(len(tri),bool)
    compare('hirosaki',tri,rgb,views,filters)


if __name__=='__main__':
    main()
