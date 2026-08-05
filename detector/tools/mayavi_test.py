# import numpy as np
# from mayavi import mlab

# x,y,z,value=np.random.random((4,40))

# mlab.figure(bgcolor=(0, 0, 0))

# mlab.points3d(x, y, z, value)

# mlab.savefig('output.png')
# mlab.close()  # 关闭图形


import os
# 尝试不同的后端
os.environ['ETS_TOOLKIT'] = 'qt4'
# 或者
os.environ['ETS_TOOLKIT'] = 'qt'

import numpy as np
from mayavi import mlab

x, y, z, value = np.random.random((4, 40))
mlab.figure(bgcolor=(0, 0, 0))
mlab.points3d(x, y, z, value)
mlab.show()
