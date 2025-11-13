import time
import numpy as np
from Labo1.gpu_config import setup_gpu

print("Labo1")

def code1():
    # Helper class to measure execution time
    class Timer:
        def __init__(self, msg: str):
            self.msg = msg

        def __enter__(self):
            self.start = time.perf_counter()

        def __exit__(self, exc_type, exc_value, traceback):
            print(f"{self.msg}: {time.perf_counter() - self.start}")

    # Input Data
    n = 4194240
    numpy_data = np.full(n, 3, dtype=np.int32)

    with Timer("for in range loop"):
        res = []
        for x in numpy_data:
            res.append(x * x)

    #using numpy vectorized operations
    with Timer("numpy operation"):
        res = numpy_data * numpy_data


    #using GPU computation
    with Timer("GPU computation"):
        gpu_res = setup_gpu(numpy_data)
        print("GPU result sample:", gpu_res[:5])
