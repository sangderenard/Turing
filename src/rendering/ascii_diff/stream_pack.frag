#version 430 core
uniform sampler2D sourceImage;
uniform ivec2 cell;
uniform int columns;
uniform int packedWidth;
out vec4 samples;
float samplePatch(int linear) {
    int area = cell.x * cell.y;
    int patchIndex = linear / area;
    int within = linear % area;
    int tile = patchIndex / 3;
    ivec2 origin = ivec2(tile % columns, tile / columns) * cell;
    ivec2 pixel = origin + ivec2(within % cell.x, within / cell.x);
    if (pixel.y >= textureSize(sourceImage, 0).y) return 0.0;
    return texelFetch(sourceImage, pixel, 0)[patchIndex % 3];
}
void main() {
    ivec2 p = ivec2(gl_FragCoord.xy);
    int first = 4 * (p.y * packedWidth + p.x);
    samples = vec4(samplePatch(first), samplePatch(first + 1), samplePatch(first + 2), samplePatch(first + 3));
}
