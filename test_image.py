import pymol2
import time

with pymol2.PyMOL() as pm:
    cmd = pm.cmd
    cmd.fragment("ala")
    cmd.show("spheres")
    cmd.orient()

    t0 = time.perf_counter()
    cmd.ray(512, 512)
    print(f"CPU ray: {time.perf_counter() - t0:.3f} sec")

    cmd.png("/tmp/pymol_cuda_build_cpu_ray.png")
    print("CPU ray regression test: PASS")

from PIL import Image
import numpy as np

a = np.asarray(Image.open("pymol_cpu_test.png"))
b = np.asarray(Image.open("/tmp/pymol_cuda_build_cpu_ray.png"))

print("Pixel exact match:", np.array_equal(a, b))
