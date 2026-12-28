"""python -m scripts.aomori_plates [--reload]"""
import sys
import numpy as np
from core.architecture.aomori import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    COLORS.update(shingle="46677c",blade="d57c32",rail="17786d",drive="ffba29",deck="dda467",fall="e9bd7c",louvre="b85532",jamb="b75025",crown="b75025",drop="b75025")
    path = OUT/'aomori.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.78,.5,-1],[0,10,0],84,None),
             ('interior',[.42,.18,-1],[0,10,-19],24,(2,-22.5)),
             ('section',[0,0,-1],[0,12,0],52,(2,0)),
             ('joinery',[.8,.52,-1],[0,15.48,-26.5],4.4,None)]

    def filters(i):
        if i==3:
            z = tri.mean(1)[:,2]
            key = roles=='drive'
            faces = tri[key]
            normal = np.cross(faces[:,1]-faces[:,0],faces[:,2]-faces[:,0])
            offset = (faces[:,:,1]-.09*faces[:,:,0]).mean(1)-15.54
            upper = np.where(abs(offset)<1e-6,normal[:,1]<0,offset>0)
            tri[key,:,0] += np.where(upper,1.16,-1.16)[:,None]
            tri[roles=='crown',:,1] += .24
            return (np.isin(roles,['drop','jamb','crown','drive']) & (abs(z+26.5)<.35)) | (roles=='rail')
        return np.ones(len(tri),bool)
    compare('aomori',tri,rgb,views,filters)


if __name__=='__main__':
    main()
