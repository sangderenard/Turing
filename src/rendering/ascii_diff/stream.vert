#version 430 core
void main() {
    vec2 vertex = vec2((gl_VertexID << 1) & 2, gl_VertexID & 2);
    gl_Position = vec4(2.0 * vertex - 1.0, 0.0, 1.0);
}
