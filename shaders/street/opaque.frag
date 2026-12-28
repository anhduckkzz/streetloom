#version 460
#extension GL_EXT_mesh_shader : require
layout(location = 1) perprimitiveEXT flat in uvec2 prim;
layout(location = 0) out uint o;
void main() { o = prim.x; }
