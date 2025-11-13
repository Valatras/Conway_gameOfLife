// compute.wgsl
struct Params {
    width: u32;
    height: u32;
};

@group(0) @binding(0)
var<storage, read> input_data: array<u32>;
@group(0) @binding(1)
var<storage, read_write> output_data: array<u32>;
@group(0) @binding(2)
var<uniform> params: Params;

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let x = gid.x;
    let y = gid.y;
    let w = params.width;
    let h = params.height;
    if (x >= w || y >= h) {
        return;
    }
    let idx = y * w + x;

    var sum: u32 = 0u;
    // iterate over neighbors, including diagonals
    for (var oy: i32 = -1; oy <= 1; oy = oy + 1) {
        for (var ox: i32 = -1; ox <= 1; ox = ox + 1) {
            if (ox == 0 && oy == 0) {
                continue;
            }
            // wrap-around indices
            let nx = (i32(x) + ox + i32(w)) % i32(w);
            let ny = (i32(y) + oy + i32(h)) % i32(h);
            let nidx = u32(ny) * w + u32(nx);
            sum = sum + (input_data[nidx] & 1u);
        }
    }

    let cur = input_data[idx] & 1u;
    var next: u32 = 0u;
    if (cur == 1u) {
        if (sum == 2u || sum == 3u) {
            next = 1u;
        }
    } else {
        if (sum == 3u) {
            next = 1u;
        }
    }
    output_data[idx] = next;
}
