import wgpu
from wgpu import gpu
import numpy as np


def setup_gpu(numpy_data: np.ndarray):
    # 1️⃣ — Sélectionne un adaptateur et un device GPU
    adapter = gpu.request_adapter_sync(canvas=None, power_preference="high-performance")
    device = adapter.request_device()

    # 2️⃣ — Crée les buffers d’entrée et de sortie
    buffer_in = device.create_buffer_with_data(
        data=numpy_data.tobytes(),
        usage=wgpu.BufferUsage.STORAGE
    )

    buffer_out = device.create_buffer(
        size=numpy_data.nbytes,
        usage=wgpu.BufferUsage.STORAGE | wgpu.BufferUsage.COPY_SRC,
    )

    # 3️⃣ — Définit la disposition (layout) du groupe de liaisons
    bind_group_layout = device.create_bind_group_layout(entries=[
        {
            "binding": 0,
            "visibility": wgpu.ShaderStage.COMPUTE,
            "buffer": {"type": wgpu.BufferBindingType.read_only_storage},
        },
        {
            "binding": 1,
            "visibility": wgpu.ShaderStage.COMPUTE,
            "buffer": {"type": wgpu.BufferBindingType.storage},
        },
    ])

    bind_group = device.create_bind_group(
        layout=bind_group_layout,
        entries=[
            {"binding": 0, "resource": {"buffer": buffer_in, "offset": 0, "size": buffer_in.size}},
            {"binding": 1, "resource": {"buffer": buffer_out, "offset": 0, "size": buffer_out.size}},
        ],
    )

    # 4️⃣ — Charge et compile le shader WGSL
    with open("Labo1/compute.wgsl", "r") as f:
        shader_source = f.read()

    shader_module = device.create_shader_module(code=shader_source)

    # 5️⃣ — Crée le pipeline de calcul
    pipeline_layout = device.create_pipeline_layout(bind_group_layouts=[bind_group_layout])
    pipeline = device.create_compute_pipeline(
        layout=pipeline_layout,
        compute={"module": shader_module, "entry_point": "main"},
    )

    # 6️⃣ — Exécute le shader sur le GPU
    command_encoder: wgpu.GPUCommandEncoder = device.create_command_encoder()

    compute_pass: wgpu.GPUComputePassEncoder = command_encoder.begin_compute_pass()

    compute_pass.set_pipeline(pipeline)
    compute_pass.set_bind_group(0, bind_group)
    compute_pass.dispatch_workgroups(n // 64, 1, 1)
    compute_pass.end()

    device.queue.submit([command_encoder.finish()])

    # 7️⃣ — Lis les données de sortie
    buffer_read = device.create_buffer(
        size=buffer_out.size,
        usage=wgpu.BufferUsage.MAP_READ | wgpu.BufferUsage.COPY_DST,
    )
    encoder = device.create_command_encoder()
    encoder.copy_buffer_to_buffer(buffer_out, 0, buffer_read, 0, buffer_out.size)
    device.queue.submit([encoder.finish()])

    # Attend que le GPU ait fini
    device.queue.on_submitted_work_done()

    data = buffer_read.map_read()
    result = np.frombuffer(data, dtype=np.int32)
    buffer_read.unmap()

    return result
