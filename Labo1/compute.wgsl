@group(0) @binding(0)
var<storage, read> input_data: array<i32>;
@group(0) @binding(1)
var<storage, read_write> output_data: array<i32>;

@compute @workgroup_size(1)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x;
    output_data[i] = input_data[i] * input_data[i];
}
