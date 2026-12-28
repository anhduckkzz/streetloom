#version 460
#extension GL_GOOGLE_include_directive : require
#include "common.glsl"
layout(std430, set = 0, binding = 4) readonly buffer B4 { uvec2 visible[]; };
layout(location = 0) flat out uvec2 vis;
out gl_PerVertex { vec4 gl_Position; float gl_ClipDistance[4]; };

void main() {
    if (gl_InstanceIndex >= pc.cap) {
        gl_Position = vec4(0, 0, 0, 1);
        for (int k = 0; k < 4; k++) gl_ClipDistance[k] = -1.0;
        vis = uvec2(NONE);
        return;
    }
    uvec2 e = visible[gl_InstanceIndex];
    View w = views[e.x];
    Instance o = instances[e.y];
    uint s = pc.subdiv + 1, face = gl_VertexIndex / (s * s), g = gl_VertexIndex % (s * s);
    vec2 uv = vec2(g % s, g / s) / float(pc.subdiv) - 0.5;
    uint axis = face >> 1;
    float side = (face & 1) != 0 ? 0.5 : -0.5;
    if (side < 0) uv.x = -uv.x;                       // keeps every face wound the same way
    vec3 p;
    p[axis] = side; p[(axis + 1) % 3] = uv.x; p[(axis + 2) % 3] = uv.y;
    vec4 h = vec4(p, 1.0);
    vec3 q = vec3(dot(o.r0, h), dot(o.r1, h), dot(o.r2, h)) + tile_offset(o.tile, w.cam_tile.xy) - w.cam.xyz;
    vec4 c = w.vp * vec4(q, 1.0);
    // Any number of views share one draw: clip to the view, then move it to its atlas cell.
    gl_ClipDistance[0] = c.w + c.x; gl_ClipDistance[1] = c.w - c.x;
    gl_ClipDistance[2] = c.w + c.y; gl_ClipDistance[3] = c.w - c.y;
    vec2 k = w.rect.zw / pc.atlas;
    vec2 m = (2.0 * w.rect.xy + w.rect.zw) / pc.atlas - 1.0;
    gl_Position = vec4(c.xy * k + c.w * m, c.zw);
    vis = uvec2(e.y, face);
}
