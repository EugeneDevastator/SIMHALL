import pyray as rl
import math

W = 900
H = 900

SPACING         = 1.0
MIN_R           = 0.003
MAX_R           = 0.045
SEGMENT_OPACITY = 0.55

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

def dab_radius(index):
    """Deterministic pseudo-random radius from sequential index."""
    h = index * 2654435761
    h ^= (h >> 16)
    h *= 0x45d9f3b
    h ^= (h >> 16)
    h &= 0xFFFFFFFF
    t = h / 0xFFFFFFFF
    return MIN_R + (MAX_R - MIN_R) * t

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

def build_curve(p0, h0, h1, p1, steps=2000):
    pts = [bezier(i/steps, p0, h0, h1, p1) for i in range(steps+1)]
    arc = [0.0]
    for i in range(1, len(pts)):
        dx = pts[i][0] - pts[i-1][0]
        dy = pts[i][1] - pts[i-1][1]
        arc.append(arc[-1] + math.sqrt(dx*dx + dy*dy))
    return pts, arc

def arc_to_pos(s, pts, arc):
    lo, hi = 0, len(arc) - 1
    while lo < hi:
        mid = (lo + hi) // 2
        if arc[mid] < s:
            lo = mid + 1
        else:
            hi = mid
    if lo == 0:
        return pts[0]
    t = (s - arc[lo-1]) / max(arc[lo] - arc[lo-1], 1e-12)
    x = pts[lo-1][0] + t * (pts[lo][0] - pts[lo-1][0])
    y = pts[lo-1][1] + t * (pts[lo][1] - pts[lo-1][1])
    return (x, y)

def smooth_joint_handle(p_joint, h_incoming):
    return [
        2.0 * p_joint[0] - h_incoming[0],
        2.0 * p_joint[1] - h_incoming[1],
    ]

def draw_circle_dab(x, y, r, color):
    sx, sy = world_to_screen(x, y)
    sr = r * cam_zoom * W
    rl.draw_circle(int(sx), int(sy), max(sr, 1.0), color)

def draw_dabs_on_curve(p0, h0, h1, p1, color, start_index=0, gap_remaining=0.0, last_r=None):
    """
    Place circles along curve with exact spacing.
    
    gap_remaining: arc distance still needed before placing next dab
                   (carry-over from previous segment's last dab)
    last_r:        radius of the last placed dab from previous segment
                   (needed to compute exact gap for first dab here)
    start_index:   sequential dab index for deterministic radius
    
    Returns (next_start_index, gap_remaining, last_r)
    """
    pts, arc = build_curve(p0, h0, h1, p1)
    total_arc = arc[-1]

    idx = start_index
    placed = []  # (arc_s, radius)

    if last_r is None:
        # Very first dab ever — place at s=0
        r0 = dab_radius(idx)
        placed.append((0.0, r0))
        cur_s = 0.0
        cur_r = r0
        idx += 1
    else:
        # gap_remaining is how much arc we still need to consume
        # before placing the next dab (already accounts for last_r + next_r)*SPACING
        # But next_r is unknown — we know gap_remaining = (last_r + r_next)*SPACING - consumed_so_far
        # gap_remaining was stored as: needed = (last_r + r_next)*SPACING - leftover_arc_of_prev_seg
        # Since r_next = dab_radius(idx) is deterministic, we can compute exactly:
        r_next = dab_radius(idx)
        # The full required gap between last center and this center:
        full_gap = (last_r + r_next) * SPACING
        # gap_remaining = full_gap - arc_already_consumed_in_prev_seg
        # So this dab goes at: s = full_gap - (full_gap - gap_remaining) = gap_remaining
        # Wait — gap_remaining IS the remaining arc needed from start of this segment.
        s0 = gap_remaining  # arc position of first dab on this segment

        if s0 > total_arc:
            # Doesn't fit on this segment at all
            new_gap = gap_remaining - total_arc
            return idx, new_gap, last_r

        placed.append((s0, r_next))
        cur_s = s0
        cur_r = r_next
        idx += 1

    # Place subsequent dabs
    while True:
        r_next = dab_radius(idx)
        next_s = cur_s + (cur_r + r_next) * SPACING
        if next_s > total_arc:
            break
        placed.append((next_s, r_next))
        cur_s = next_s
        cur_r = r_next
        idx += 1

    # Draw
    for s, r in placed:
        px, py = arc_to_pos(s, pts, arc)
        draw_circle_dab(px, py, r, color)

    # Compute exact gap_remaining for next segment
    if placed:
        last_s, last_r_placed = placed[-1]
        # Next dab index is idx; its radius is deterministic
        r_next = dab_radius(idx)
        full_gap = (last_r_placed + r_next) * SPACING
        arc_consumed = total_arc - last_s
        gap_remaining_out = full_gap - arc_consumed
        # gap_remaining_out > 0: need that much more arc before placing dab idx
        return idx, max(gap_remaining_out, 0.0), last_r_placed
    else:
        return idx, gap_remaining - total_arc, last_r

def draw_handle_line(a, b):
    ax, ay = world_to_screen(*a)
    bx, by = world_to_screen(*b)
    rl.draw_line(int(ax), int(ay), int(bx), int(by), rl.Color(200, 200, 50, 180))

def draw_dot(p, color, r=10):
    x, y = world_to_screen(*p)
    rl.draw_circle(int(x), int(y), int(r * max(cam_zoom, 0.3)), color)

def draw_sync_marker(p):
    x, y = world_to_screen(*p)
    rl.draw_circle_lines(int(x), int(y), 14, rl.Color(0, 255, 120, 220))

def main():
    global cam_offset, cam_zoom

    rl.init_window(W, H, b"Circle Dabs on Spline")
    rl.set_target_fps(60)

    P0 = [0.15, 0.4];  H0 = [0.3,  0.15]
    H1 = [0.5,  0.6];  P1 = [0.55, 0.4]
    H3 = [0.8,  0.7];  P3 = [0.88, 0.5]

    alpha = int(255 * SEGMENT_OPACITY)
    DAB1_COLOR = rl.Color(80,  200, 255, alpha)
    DAB2_COLOR = rl.Color(255, 160,  80, alpha)
    RED        = rl.Color(255,  60,  60, 255)
    YELLOW     = rl.Color(255, 220,  30, 255)
    GREEN      = rl.Color(80,  255, 120, 255)

    points_map = [
        ('P0', P0), ('H0', H0), ('H1', H1), ('P1', P1),
        ('H3', H3), ('P3', P3),
    ]
    dragging = None
    pan_last = None
    DRAG_R_SCREEN = 20

    while not rl.window_should_close():
        msx = rl.get_mouse_x()
        msy = rl.get_mouse_y()
        mwx, mwy = screen_to_world(msx, msy)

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

        H2 = smooth_joint_handle(P1, H1)

        rl.begin_drawing()
        rl.clear_background(rl.Color(18, 18, 28, 255))

        next_idx, gap, last_r = draw_dabs_on_curve(
            P0, H0, H1, P1, DAB1_COLOR,
            start_index=0, gap_remaining=0.0, last_r=None
        )
        draw_dabs_on_curve(
            P1, H2, H3, P3, DAB2_COLOR,
            start_index=next_idx, gap_remaining=gap, last_r=last_r
        )

        draw_sync_marker(P1)

        draw_handle_line(P0, H0)
        draw_handle_line(P1, H1)
        draw_handle_line(P1, H2)
        draw_handle_line(P3, H3)

        for p in [P0, P1, P3]:
            draw_dot(p, RED, 10)
        for p in [H0, H1, H3]:
            draw_dot(p, YELLOW, 7)
        draw_dot(H2, GREEN, 7)

        rl.draw_text(b"LMB drag  |  RMB pan  |  Scroll zoom", 14, 14, 22, rl.RAYWHITE)
        rl.draw_text(b"green = auto smooth handle (C1)", 14, 42, 18, rl.Color(80, 255, 120, 200))
        rl.draw_text(f"spacing={SPACING:.2f}  idx={next_idx}  gap={gap:.5f}".encode(),
                     14, 66, 18, rl.Color(200, 200, 200, 200))
        rl.end_drawing()

    rl.close_window()

if __name__ == "__main__":
    main()
