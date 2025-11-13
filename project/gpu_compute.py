# gpu_compute.py
import os
import numpy as np
from wgpu import gpu, BufferUsage, ShaderStage, BufferBindingType

# Constants matching shader
WG_SIZE_X = 8
WG_SIZE_Y = 8

# Cache device/pipeline so we don't recreate on every step
class GPUContext:
    def __init__(self, width, height):
        adapter = gpu.request_adapter_sync(power_preference="high-performance")
        self.device = adapter.request_device_sync()

        # read shader file from same dir as this file
        base = os.path.dirname(__file__)
        shader_path = os.path.join(base, "compute.wgsl")
        with open(shader_path, "r") as f:
            shader_source = f.read()

        self.shader_module = self.device.create_shader_module(code=shader_source)

        # bind group layout: 0 input storage (read), 1 output storage (read_write), 2 uniform
        self.bind_group_layout = self.device.create_bind_group_layout(entries=[
            {
                "binding": 0,
                "visibility": ShaderStage.COMPUTE,
                "buffer": {"type": BufferBindingType.read_only_storage},
            },
            {
                "binding": 1,
                "visibility": ShaderStage.COMPUTE,
                "buffer": {"type": BufferBindingType.storage},
            },
            {
                "binding": 2,
                "visibility": ShaderStage.COMPUTE,
                "buffer": {"type": BufferBindingType.uniform},
            },
        ])

        pipeline_layout = self.device.create_pipeline_layout(bind_group_layouts=[self.bind_group_layout])
        self.pipeline = self.device.create_compute_pipeline(
            layout=pipeline_layout,
            compute={"module": self.shader_module, "entry_point": "main"}
        )

        # store dimensions
        self.width = width
        self.height = height
        # create uniform buffer once
        params = np.array([width, height], dtype=np.uint32)
        self.params_buffer = self.device.create_buffer_with_data(
            data=params.tobytes(),
            usage=BufferUsage.UNIFORM | BufferUsage.COPY_DST
        )

    def step(self, grid_flat: np.ndarray):
        """Performs one compute step. grid_flat: 1D uint32 array length width*height"""
        device = self.device
        nbytes = grid_flat.nbytes

        # create input buffer with data, and output buffer
        buffer_in = device.create_buffer_with_data(data=grid_flat.tobytes(), usage=BufferUsage.STORAGE)
        buffer_out = device.create_buffer(size=nbytes, usage=BufferUsage.STORAGE | BufferUsage.COPY_SRC)

        bind_group = device.create_bind_group(
            layout=self.bind_group_layout,
            entries=[
                {"binding": 0, "resource": {"buffer": buffer_in, "offset": 0, "size": buffer_in.size}},
                {"binding": 1, "resource": {"buffer": buffer_out, "offset": 0, "size": buffer_out.size}},
                {"binding": 2, "resource": {"buffer": self.params_buffer, "offset": 0, "size": self.params_buffer.size}},
            ]
        )

        # encode compute pass
        encoder = device.create_command_encoder()
        pass_encoder = encoder.begin_compute_pass()
        pass_encoder.set_pipeline(self.pipeline)
        # bind group index 0
        pass_encoder.set_bind_group(0, bind_group, [], 0, 0)

        work_x = (self.width + WG_SIZE_X - 1) // WG_SIZE_X
        work_y = (self.height + WG_SIZE_Y - 1) // WG_SIZE_Y
        pass_encoder.dispatch_workgroups(work_x, work_y, 1)
        pass_encoder.end()
        device.queue.submit([encoder.finish()])

        # copy GPU output into a MAP_READ buffer
        read_buf = device.create_buffer(size=nbytes, usage=BufferUsage.MAP_READ | BufferUsage.COPY_DST)
        encoder2 = device.create_command_encoder()
        encoder2.copy_buffer_to_buffer(buffer_out, 0, read_buf, 0, nbytes)
        device.queue.submit([encoder2.finish()])

        # wait for work done then map
        device.queue.on_submitted_work_done()
        data = read_buf.map_read()
        # convert to numpy
        result = np.frombuffer(data, dtype=np.uint32).copy()  # copy to owned memory
        read_buf.unmap()
        return result


# Simple factory function that caches per-dim GPUContext
_cached_ctx = {}

def get_ctx(width, height):
    key = (width, height)
    if key not in _cached_ctx:
        _cached_ctx[key] = GPUContext(width, height)
    return _cached_ctx[key]


def step_gpu(grid_2d: np.ndarray):
    """
    grid_2d: np.ndarray shape (h, w), dtype uint32 or convertible
    returns next generation as same shape and dtype np.uint32
    """
    h, w = grid_2d.shape
    ctx = get_ctx(w, h)
    flat = np.asarray(grid_2d.reshape(-1), dtype=np.uint32)
    out_flat = ctx.step(flat)
    return out_flat.reshape(h, w)
