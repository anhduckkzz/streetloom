#version 460
#extension GL_EXT_mesh_shader : require
#extension GL_GOOGLE_include_directive : require
#include "common.glsl"
layout(set = 0, binding = 0) uniform sampler smp;
layout(set = 0, binding = 1) uniform texture2D tex[];
layout(location = 0) in vec2 uv;
layout(location = 1) perprimitiveEXT flat in uvec2 prim;
#ifndef DEPTH_PASS
layout(location = 0) out uint o;
#endif
void main() { Material m = pc.g.materials.v[prim.y]; if (texture(sampler2D(tex[nonuniformEXT(m.albedo)], smp), uv).a < m.tint.w) discard;
#ifndef DEPTH_PASS
    o = prim.x;
#endif
}
