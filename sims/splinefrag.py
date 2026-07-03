import pyray as rl
import array as arr

W = 900
H = 900

VERT = """
#version 330
in vec3 vertexPosition;
in vec2 vertexTexCoord;
out vec2 fragTexCoord;
uniform mat4 mvp;
void main() {
    fragTexCoord = vertexTexCoord;
    gl_Position = mvp * vec4(vertexPosition, 1.0);
}
"""

FRAG = """
#version 330
out vec4 finalColor;

uniform vec2 resolution;
uniform vec2 p0;
uniform vec2 p1;
uniform vec2 h0;
uniform vec2 h1;
uniform float thickness;

vec2 bezier(float t, vec2 a, vec2 b, vec2 c, vec2 d) {
    float mt = 1.0 - t;
    return mt*mt*mt*a + 3.0*mt*mt*t*b + 3.0*mt*t*t*c + t*t*t*d;
}

vec2 bezierTangent(float t, vec2 a, vec2 b, vec2 c, vec2 d) {
    float mt = 1.0 - t;
    return 3.0*mt*mt*(b-a) + 6.0*mt*t*(c-b) + 3.0*t*t*(d-c);
}

// returns vec3(dist, tParam, lateral_signed)
vec3 closestOnBezier(vec2 pos) {
    float minDist = 1e9;
    float bestT = 0.0;
    int N = 128;
    for (int i = 0; i <= N; i++) {
        float t = float(i) / float(N);
        vec2 bp = bezier(t, p0, h0, h1, p1);
        float d = length(pos - bp);
        if (d < minDist) {
            minDist = d;
            bestT = t;
        }
    }
    // Newton refine
    float t = bestT;
    for (int iter = 0; iter < 8; iter++) {
        vec2 bp   = bezier(t, p0, h0, h1, p1);
        vec2 tan  = bezierTangent(t, p0, h0, h1, p1);
        vec2 diff = bp - pos;
        float mt  = 1.0 - t;
        vec2 dtan = 6.0*mt*(h1 - 2.0*h0 + p0) + 6.0*t*(p1 - 2.0*h1 + h0);
        float num = dot(diff, tan);
        float den = dot(tan, tan) + dot(diff, dtan);
        if (abs(den) < 1e-10) break;
        t = clamp(t - num/den, 0.0, 1.0);
    }
    vec2 bp   = bezier(t, p0, h0, h1, p1);
    vec2 tan  = normalize(bezierTangent(t, p0, h0, h1, p1));
    vec2 diff = pos - bp;
    float dist    = length(diff);
    // signed lateral: cross product (tan x diff)
    float lateral = tan.x * diff.y - tan.y * diff.x;
    return vec3(dist, t, lateral);
}

float lineDist(vec2 pos, vec2 a, vec2 b) {
    vec2 ab = b - a;
    float tt = clamp(dot(pos - a, ab) / dot(ab, ab), 0.0, 1.0);
    return length(pos - (a + tt * ab));
}

void main() {
    vec2 uv = gl_FragCoord.xy / resolution;
    uv.y = 1.0 - uv.y;

    vec3 col = vec3(0.08, 0.08, 0.12);

    vec3 closest  = closestOnBezier(uv);
    float dist    = closest.x;
    float tParam  = closest.y;
    float lateral = closest.z;

    float half_th = thickness * 0.5;

    // U along spline: repeat 6 times so we see multiple tiles
    float texU = fract(tParam * 6.0);
    // V across spline width: 0=left edge, 1=right edge
    float texV = (lateral / half_th) * 0.5 + 0.5;
    texV = clamp(texV, 0.0, 1.0);

    // normalized dist from center 0..1
    float distNorm = clamp(dist / half_th, 0.0, 1.0);

    float edge0 = half_th - 0.003;
    float edge1 = half_th + 0.003;
    float alpha = 1.0 - smoothstep(edge0, edge1, dist);

    if (alpha > 0.0) {
        // RG = UV coords, B = distance from spline center
        vec3 ribbonCol = vec3(texU, texV, distNorm);
        col = mix(col, ribbonCol, alpha);
    }

    // Handle lines
    float lw = 0.003;
    if (lineDist(uv, p0, h0) < lw) col = vec3(0.8, 0.8, 0.2);
    if (lineDist(uv, p1, h1) < lw) col = vec3(0.8, 0.8, 0.2);

    // Anchor dots
    float ar = 0.022;
    if (length(uv - p0) < ar) col = vec3(1.0, 0.2, 0.2);
    if (length(uv - p1) < ar) col = vec3(1.0, 0.2, 0.2);

    // Handle dots
    float hr = 0.015;
    if (length(uv - h0) < hr) col = vec3(1.0, 0.9, 0.1);
    if (length(uv - h1) < hr) col = vec3(1.0, 0.9, 0.1);

    finalColor = vec4(col, 1.0);
}
"""

def set_vec2(shader, loc, x, y):
    v = rl.ffi.new('float[2]', [float(x), float(y)])
    rl.set_shader_value(shader, loc, v, rl.SHADER_UNIFORM_VEC2)

def set_float(shader, loc, val):
    v = rl.ffi.new('float[1]', [float(val)])
    rl.set_shader_value(shader, loc, v, rl.SHADER_UNIFORM_FLOAT)

def main():
    rl.init_window(W, H, b"Bezier Ribbon UV Shader")
    rl.set_target_fps(60)

    shader = rl.load_shader_from_memory(VERT.encode(), FRAG.encode())

    loc_res = rl.get_shader_location(shader, b"resolution")
    loc_p0  = rl.get_shader_location(shader, b"p0")
    loc_p1  = rl.get_shader_location(shader, b"p1")
    loc_h0  = rl.get_shader_location(shader, b"h0")
    loc_h1  = rl.get_shader_location(shader, b"h1")
    loc_th  = rl.get_shader_location(shader, b"thickness")

    P0 = [0.2, 0.5]
    P1 = [0.8, 0.5]
    H0 = [0.3, 0.2]
    H1 = [0.7, 0.8]
    THICKNESS = 0.12

    dragging = None
    DRAG_RADIUS = 0.04
    points_map = [('P0', P0), ('P1', P1), ('H0', H0), ('H1', H1)]

    while not rl.window_should_close():
        mx = rl.get_mouse_x() / W
        my = rl.get_mouse_y() / H

        if rl.is_mouse_button_pressed(rl.MOUSE_BUTTON_LEFT):
            best = None
            best_d = DRAG_RADIUS
            for name, p in points_map:
                d = ((mx - p[0])**2 + (my - p[1])**2)**0.5
                if d < best_d:
                    best_d = d
                    best = name
            dragging = best

        if rl.is_mouse_button_released(rl.MOUSE_BUTTON_LEFT):
            dragging = None

        if dragging and rl.is_mouse_button_down(rl.MOUSE_BUTTON_LEFT):
            for name, p in points_map:
                if name == dragging:
                    p[0] = mx
                    p[1] = my

        set_vec2(shader, loc_res, W, H)
        set_vec2(shader, loc_p0, P0[0], P0[1])
        set_vec2(shader, loc_p1, P1[0], P1[1])
        set_vec2(shader, loc_h0, H0[0], H0[1])
        set_vec2(shader, loc_h1, H1[0], H1[1])
        set_float(shader, loc_th, THICKNESS)

        rl.begin_drawing()
        rl.clear_background(rl.BLACK)

        rl.begin_shader_mode(shader)
        rl.draw_rectangle(0, 0, W, H, rl.WHITE)
        rl.end_shader_mode()

        rl.draw_text(b"Drag red anchors or yellow handles | R=U(along) G=V(across) B=dist", 10, 10, 20, rl.RAYWHITE)
        rl.end_drawing()

    rl.unload_shader(shader)
    rl.close_window()

if __name__ == "__main__":
    main()
