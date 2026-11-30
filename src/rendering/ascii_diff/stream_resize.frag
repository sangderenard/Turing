#version 430 core
uniform sampler2D sourceImage;
uniform highp sampler2D tapTable;
uniform bool horizontal;
out vec4 color;
void main() {
    ivec2 pixel = ivec2(gl_FragCoord.xy);
    int axis = horizontal ? pixel.x : pixel.y;
    vec2 header = vec2(texelFetch(tapTable, ivec2(0, axis), 0).r,
                       texelFetch(tapTable, ivec2(1, axis), 0).r);
    int first = int(header.x);
    vec3 sum = vec3(0.0);
    float total = 0.0;
    for (int i = 0; i < int(header.y); ++i) {
        float weight = texelFetch(tapTable, ivec2(i + 2, axis), 0).r;
        ivec2 address = horizontal ? ivec2(first + i, pixel.y) : ivec2(pixel.x, first + i);
        vec4 sampleValue = texelFetch(sourceImage, address, 0);
        sum += weight * sampleValue.rgb * sampleValue.a;
        total += weight;
    }
    color = vec4(sum / total, 1.0);
}
