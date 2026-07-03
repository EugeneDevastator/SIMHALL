import pyray as rl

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

float distToBezier(vec2 pos) {
    float minDist = 1e9;
    int N = 256;
    for (int i = 0; i <= N; i++) {
        float t = float(i) / float(N);
        vec2 bp = bezier(t, p0, h0, h1, p1);
        float d = length(pos - bp);
        if (d < minDist) minDist = d;
    }
    return minDist;
}

float lineDist(vec2 pos, vec2 a, vec2 b) {
    vec2 ab = b - a;
    float t = clamp(dot(pos - a, ab) / dot(ab, ab), 0.0, 1.0);
    return length(pos - (a + t * ab));
}

void main() {
    // Use gl_FragCoord - always reliable, convert to 0..1 UV
    vec2 uv = gl_FragCoord.xy / resolution;
    // gl_FragCoord is bottom-left origin, flip Y so 0=top
    uv.y = 1.0 - uv.y;

    vec3 col = vec3(0.08, 0.08, 0.12);

    // Bezier curve
    float d = distToBezier(uv);
    float edge0 = thickness * 0.5 - 0.004;
    float edge1 = thickness * 0.5 + 0.004;
    float alpha = 1.0 - smoothstep(edge0, edge1, d);
    vec3 curveCol = mix(vec3(1.0), vec3(0.1, 0.6, 1.0), smoothstep(0.0, thickness * 0.5, d));
    col = mix(col, curveCol, alpha);

    // Handle lines
    float lw = 0.004;
    if (lineDist(uv, p0, h0) < lw) col = vec3(0.8, 0.8, 0.2);
    if (lineDist(uv, p1, h1) < lw) col = vec3(0.8, 0.8, 0.2);

    // Anchor dots
    float ar = 0.025;
    if (length(uv - p0) < ar) col = vec3(1.0, 0.2, 0.2);
    if (length(uv - p1) < ar) col = vec3(1.0, 0.2, 0.2);

    // Handle dots
    float hr = 0.018;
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
    rl.init_window(W, H, b"Bezier Spline Shader")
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
    THICKNESS = 0.15

    dragging = None
    DRAG_RADIUS = 0.04
    points_map = [('P0', P0), ('P1', P1), ('H0', H0), ('H1', H1)]

    while not rl.window_should_close():
        # Mouse UV: Y flipped to match shader (0=top)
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

        rl.draw_text(b"Drag red anchors or yellow handles", 10, 10, 22, rl.RAYWHITE)
        rl.end_drawing()

    rl.unload_shader(shader)
    rl.close_window()

if __name__ == "__main__":
    main()
