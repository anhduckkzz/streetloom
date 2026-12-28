// Shared layouts. Must match src/scene.rs.
#extension GL_EXT_shader_explicit_arithmetic_types_int8 : require
#extension GL_EXT_shader_8bit_storage : require

const float TILE = 128.0;
const uint NONE = 0xffffffffu;

struct Instance { vec4 r0, r1, r2; uint tile, mesh, material, object_id; };   // 64 B
struct Material { uint cls, flags, graph, seed; vec4 params; uvec4 tex; };    // 48 B
struct View {                                                                 // 224 B
    mat4 vp;          // camera-relative world -> clip (reversed Z, infinite far)
    vec4 cam;         // xyz: position inside its tile, w: focal length in pixels
    ivec4 cam_tile;   // xy: tile, z: world id
    vec4 rect;        // atlas rectangle in pixels: x, y, w, h
    vec4 planes[4];   // inward side plane normals, through the camera
    vec4 fwd;         // xyz: forward, w: far distance
    vec4 ray_x;       // right * tan(half fov x)
    vec4 ray_y;       // up * tan(half fov y)
};

struct Group { uvec4 mask; uint count, offset, pad0, pad1; };                // 32 B

layout(std430, set = 0, binding = 0) readonly buffer B0 { Instance instances[]; };
layout(std430, set = 0, binding = 1) readonly buffer B1 { Material materials[]; };
layout(std430, set = 0, binding = 2) readonly buffer B2 { View views[]; };

layout(push_constant) uniform PC {
    uint first, count, per_world, cap;
    vec2 atlas; float near; float small_px;
    uint subdiv, cols, view_w, view_h;
    uint groups_per_view, group_base;
} pc;

vec3 tile_offset(uint tile, ivec2 cam_tile) {
    ivec2 t = ivec2(tile & 0xffffu, tile >> 16);
    return vec3(vec2(t - cam_tile) * TILE, 0.0);
}
