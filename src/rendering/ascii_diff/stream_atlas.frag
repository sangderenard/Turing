#version 430 core
uniform highp usampler2D glyphIndices;
uniform sampler2D atlas;
uniform ivec2 cell;
out vec4 color;
void main() {
    ivec2 pixel = ivec2(gl_FragCoord.xy);
    ivec2 tile = pixel / cell;
    ivec2 within = pixel % cell;
    int offset = within.y * cell.x + within.x;
    ivec2 id = ivec2(3 * tile.x, tile.y);
    vec3 masks;
    for (int channel = 0; channel < 3; ++channel) {
        int glyph = int(texelFetch(glyphIndices, id + ivec2(channel, 0), 0).r);
        masks[channel] = texelFetch(atlas, ivec2(offset, glyph), 0).r;
    }
    color = vec4(masks, 1.0);
}
