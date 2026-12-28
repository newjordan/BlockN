"""python -m scripts.ryogoku_plates [--reload]"""
import sys
import numpy as np
from core.architecture.ryogoku import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(mat="d9ab60",zabuton="a7232a",drift="ffc324",sling="bc6026",fork="219989",clay="dd9955",tawara="ffde76",copper="438579",valance="562668",green="23b878",white="ffffff",black="222533",red="dd2921",lantern="f8431c",hijiki="b23812",finial="ffc524")
    path = OUT/'ryogoku.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.34,.5,-1],[0,11,0],78,None),
             ('interior',[.46,.73,-1],[0,5,0],32,None),
             ('section',[0,0,-1],[0,12,0],73,None),
             ('joinery',[1,.46,-.62],[2.8,12,-3.26],3.3,None)]

    def filters(i):
        x,y,z = tri.mean(1).T
        if i==1:
            return (y<11)&((z>-15)|(y<=0))
        if i==2:
            return z>=-3.5
        if i==3:
            keep = (x>0)&(z<0)&np.isin(roles,['sling','fork','drift'])
            tri[keep&(roles=='drift')] -= [0,0,1.48]
            tri[keep&(roles=='fork')&(z<-2.98)] -= [0,0,.36]
            tri[keep&(roles=='fork')&(z>-2.62)] += [0,0,.36]
            return keep
        return np.ones(len(tri),bool)
    compare('ryogoku',tri,rgb,views,filters)


if __name__=='__main__':
    main()
