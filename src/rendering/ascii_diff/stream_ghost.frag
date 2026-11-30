#version 430 core
uniform sampler2D currentFrame;
uniform sampler2D historyFrame;
uniform float persistence;
uniform bool lighten;
out vec4 color;
void main() {
    ivec2 xy = ivec2(gl_FragCoord.xy);
    vec3 current = texelFetch(currentFrame, xy, 0).rgb;
    vec3 history = texelFetch(historyFrame, xy, 0).rgb;
    vec3 blended = lighten ? max(current, history * persistence) : mix(current, history, persistence);
    color = vec4(blended, 1.0);
}
