#version 460
layout(location = 0) flat in uvec2 vis;
layout(location = 0) out uvec2 o;
void main() { o = vis; }
