import pyray as rl
import math

W = 900
H = 900

TICK_LENGTH     = 0.29
TICK_SPACING    = 0.02
SEGMENT_OPACITY = 0.30
THICKNESS       = 0.02

cam_offset = [0.0, 0.0]
cam_zoom   = 1.0

def world_to_screen(x, y):
    sx = (x - cam_offset[0]) * cam_zoom * W + W * 0.5
    sy = (y - cam_offset[1]) * cam_zoom * H + H * 0.5
    return sx, sy

def screen_to_world(sx, sy):
    x = (sx - W * 0.5) / (cam_zoom * W) + cam_offset[0]
    y = (sy - H * 0.5) / (cam_zoom * H) + cam_offset[1]
    return x, y

def bezier(t, p0, h0, h1, p1):
    mt = 1.0 - t
    return (
        mt**3*p0[0] + 3*mt**2*t*h0[0] + 3*mt*t**2*h1[0] + t**3*p1[0],
        mt**3*p0[1] + 3*mt**2*t*h0[1] + 3*mt*t**2*h1[1] + t**3*p1[1],
    )

def bezier_tangent(t, p0, h0, h1, p1):
    mt = 1.0 - t
    tx = 3*mt**2*(h0[0]-p0[0]) + 6*mt*t*(h1[0]-h0[0]) + 3*t**2*(p1[0]-h1[0])
    ty = 3*mt**2*(h0[1]-p0[1]) + 6*mt*t*(h1[1]-h0[1]) + 3*t**2*(p1[1]-h1[1])
    return (tx, ty)

def build_curve(p0, h0, h1, p1, steps=1000):
    pts  = [bezier(i/steps, p0, h0, h1, p1)         for i in range(steps+1)]
    tans = [bezier_tangent(i/steps, p0, h0, h1, p1) for i in range(steps+1)]
    arc  = [0.0]
    for i in range(1, len(pts)):
        dx = pts[i][0] - pts[i-1][0]
        dy = pts[i][1] - pts[i-1][1]
        arc.append(arc[-1] + math.sqrt(dx*dx + dy*dy))
    return pts, tans, arc

def smooth_joint_handle(p_joint, h_incoming):
    """
    Given the joint point and the incoming handle (last handle of seg1),
    returns the outgoing handle for seg2 that gives C1 continuity.
    It is simply the reflection of h_incoming across p_joint.
    """
    return [
        2.0 * p_joint[0] - h_incoming[0],
        2.0 * p_joint[1] - h_incoming[1],
    ]

def draw_tick(x, y, tx, ty, color):
    ln = math.sqrt(tx*tx + ty*ty)
    if ln < 1e-9:
        return
    tx /= ln; ty /= ln
    nx, ny = -ty, tx
    half_len = TICK_LENGTH * 0.5
    half_w   = THICKNESS   * 0.5
    corners_world = [
        (x - nx*half_len - tx*half_w,  y - ny*half_len - ty*half_w),
        (x + nx*half_len - tx*half_w,  y + ny*half_len - ty*half_w),
        (x + nx*half_len + tx*half_w,  y + ny*half_len + ty*half_w),
        (x - nx*half_len + tx*half_w,  y - ny*half_len + ty*half_w),
    ]
    cs = [rl.Vector2(*world_to_screen(*c)) for c in corners_world]
    rl.draw_triangle(cs[0], cs[1], cs[2], color)
    rl.draw_triangle(cs[0], cs[2], cs[3], color)

def draw_ticks_with_phase(p0, h0, h1, p1, color, start_phase=0.0, steps=1000):
    pts, tans, arc = build_curve(p0, h0, h1, p1, steps)
    next_s = TICK_SPACING - start_phase
    for i in range(len(pts)):
        if arc[i] >= next_s:
            draw_tick(pts[i][0], pts[i][1], tans[i][0], tans[i][1], color)
            next_s += TICK_SPACING
    total_arc = arc[-1]
    remainder = total_arc - (next_s - TICK_SPACING)
    return remainder

def draw_sync_marker(p, phase):
    x, y = world_to_screen(*p)
    rl.draw_circle_lines(int(x), int(y), 14, rl.Color(0, 255, 120, 220))
    pct = int(100 * phase / TICK_SPACING)
    label = f"phase {pct}%".encode()
    rl.draw_text(label, int(x) + 16, int(y) - 10, 18, rl.Color(0, 255, 120, 220))

def draw_handle_line(a, b):
    ax, ay = world_to_screen(*a)
    bx, by = world_to_screen(*b)
    rl.draw_line(int(ax), int(ay), int(bx), int(by), rl.Color(200, 200, 50, 180))

def draw_dot(p, color, r=10):
    x, y = world_to_screen(*p)
    rl.draw_circle(int(x), int(y), int(r * max(cam_zoom, 0.3)), color)

def main():
    global cam_offset, cam_zoom

    rl.init_window(W, H, b"Continuous Ticks - Auto Smooth Joint")
    rl.set_target_fps(60)

    # Seg1: P0 --H0.. H1-- P1
    # Seg2: P1 --H2(auto).. H3-- P3
    # H2 is derived automatically from H1 and P1 via smooth_joint_handle()
    P0 = [0.15, 0.4];  H0 = [0.3,  0.15]
    H1 = [0.5,  0.6];  P1 = [0.55, 0.4]
    # H2 will be auto-computed — no manual H2 anymore
    H3 = [0.8,  0.7];  P3 = [0.88, 0.5]

    alpha = int(255 * SEGMENT_OPACITY)
    TICK1_COLOR = rl.Color(80,  200, 255, alpha)
    TICK2_COLOR = rl.Color(255, 160,  80, alpha)
    RED         = rl.Color(255,  60,  60, 255)
    YELLOW      = rl.Color(255, 220,  30, 255)
    GREEN       = rl.Color(80,  255, 120, 255)

    # draggable: P0, H0, H1, P1, H3, P3  (no H2 — it's auto)
    points_map = [
        ('P0', P0), ('H0', H0), ('H1', H1), ('P1', P1),
        ('H3', H3), ('P3', P3),
    ]
    dragging = None
    pan_last = None
    show_sync = True
    DRAG_R_SCREEN = 20

    while not rl.window_should_close():
        msx = rl.get_mouse_x()
        msy = rl.get_mouse_y()
        mwx, mwy = screen_to_world(msx, msy)

        if rl.is_key_pressed(rl.KEY_S):
            show_sync = not show_sync

        wheel = rl.get_mouse_wheel_move()
        if wheel != 0:
            factor = 1.12 if wheel > 0 else 1/1.12
            cam_offset[0] = mwx - (mwx - cam_offset[0]) / factor
            cam_offset[1] = mwy - (mwy - cam_offset[1]) / factor
            cam_zoom *= factor

        if rl.is_mouse_button_pressed(rl.MOUSE_BUTTON_RIGHT):
            pan_last = (msx, msy)
        if rl.is_mouse_button_down(rl.MOUSE_BUTTON_RIGHT) and pan_last:
            dx = (msx - pan_last[0]) / (cam_zoom * W)
            dy = (msy - pan_last[1]) / (cam_zoom * H)
            cam_offset[0] -= dx
            cam_offset[1] -= dy
            pan_last = (msx, msy)
        if rl.is_mouse_button_released(rl.MOUSE_BUTTON_RIGHT):
            pan_last = None

        if rl.is_mouse_button_pressed(rl.MOUSE_BUTTON_LEFT):
            best, best_d = None, DRAG_R_SCREEN
            for name, p in points_map:
                sx, sy = world_to_screen(*p)
                d = math.hypot(msx - sx, msy - sy)
                if d < best_d:
                    best_d = d; best = name
            dragging = best

        if rl.is_mouse_button_released(rl.MOUSE_BUTTON_LEFT):
            dragging = None

        if dragging and rl.is_mouse_button_down(rl.MOUSE_BUTTON_LEFT):
            for name, p in points_map:
                if name == dragging:
                    p[0] = mwx; p[1] = mwy

        # auto-compute H2 every frame
        H2 = smooth_joint_handle(P1, H1)

        # --- draw ---
        rl.begin_drawing()
        rl.clear_background(rl.Color(18, 18, 28, 255))

        phase = draw_ticks_with_phase(P0, H0, H1, P1, TICK1_COLOR, start_phase=0.0)
        draw_ticks_with_phase(P1, H2, H3, P3, TICK2_COLOR, start_phase=phase)

        if show_sync:
            draw_sync_marker(P1, phase)

        # handle lines
        draw_handle_line(P0, H0)
        draw_handle_line(P1, H1)
        draw_handle_line(P1, H2)   # auto handle shown as dashed-ish (same line, other side)
        draw_handle_line(P3, H3)

        # dots
        for p in [P0, P1, P3]:
            draw_dot(p, RED, 10)
        for p in [H0, H1, H3]:
            draw_dot(p, YELLOW, 7)
        # auto handle in green to distinguish
        draw_dot(H2, GREEN, 7)

        rl.draw_text(b"LMB drag  |  RMB pan  |  Scroll zoom  |  S toggle sync",
                     14, 14, 20, rl.RAYWHITE)
        rl.draw_text(b"green handle = auto smooth (C1 continuity, not draggable)",
                     14, 40, 18, rl.Color(80, 255, 120, 200))
        rl.draw_text(b"green circle = joint phase marker",
                     14, 62, 17, rl.Color(0, 200, 100, 200))
        rl.end_drawing()

    rl.close_window()

if __name__ == "__main__":
    main()
