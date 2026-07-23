"""
## The Solution in Simple Math

### What we want
Place circles along a curve so that **adjacent circles just touch** (or have gap = SPACING factor). Two circles of radii r₁ and r₂ touch when their center-to-center distance = r₁ + r₂. With spacing factor: **d = (r₁ + r₂) × SPACING**.

### Arc vs Chord distance
- **Arc distance**: distance measured *along the curve* — like measuring a road with a tape that follows every bend
- **Chord distance**: straight-line (Euclidean) distance between two points — "as the crow flies"

On a straight line they're equal. On a sharp turn, arc >> chord. **We use chord** because circles are round objects in 2D space — overlap is determined by straight-line distance between centers, not how far you walked along the path to get there.

### The algorithm
1. Place dab `i` at some position `P_i` with radius `r_i`
2. For dab `i+1` with radius `r_{i+1}`, compute `required_dist = (r_i + r_{i+1}) × SPACING`
3. **Binary search** along the curve's arc parameter `s` for the point where `|P(s) - P_i| = required_dist` exactly
4. 48 iterations → error < 1e-14, effectively exact

### Why binary search works
As `s` increases from current position, the chord distance from `P_i` to `P(s)` is **monotonically non-decreasing** (you can't get closer by going further along the curve past the minimum). So binary search is valid and converges.

### Why previous arc-based approaches failed at sharp turns
At a sharp turn, a large arc distance corresponds to a small chord distance. Arc-based placement thought "I've traveled far enough" but the centers were still close — causing overlap. Chord-based search finds the geometrically correct position regardless of curve shape.
"""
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

def find_s_at_exact_dist(last_pos, required_dist, s_min, s_max, pts, arc, iters=48):
    """
    Binary search for arc parameter s in [s_min, s_max] such that
    euclidean dist from last_pos to arc_to_pos(s) == required_dist.
    Returns s, pos or None if dist at s_max is still less than required.
    """
    pos_max = arc_to_pos(s_max, pts, arc)
    d_max = math.hypot(pos_max[0] - last_pos[0], pos_max[1] - last_pos[1])
    if d_max < required_dist:
        return None, None  # doesn't reach required dist on this segment

    pos_min = arc_to_pos(s_min, pts, arc)
    d_min = math.hypot(pos_min[0] - last_pos[0], pos_min[1] - last_pos[1])
    if d_min >= required_dist:
        # Already past required dist at s_min — place at s_min
        return s_min, pos_min

    lo, hi = s_min, s_max
    for _ in range(iters):
        mid = (lo + hi) * 0.5
        pos = arc_to_pos(mid, pts, arc)
        d = math.hypot(pos[0] - last_pos[0], pos[1] - last_pos[1])
        if d < required_dist:
            lo = mid
        else:
            hi = mid

    s = (lo + hi) * 0.5
    pos = arc_to_pos(s, pts, arc)
    return s, pos

def smooth_joint_handle(p_joint, h_incoming):
    return [
        2.0 * p_joint[0] - h_incoming[0],
        2.0 * p_joint[1] - h_incoming[1],
    ]

def draw_circle_dab(x, y, r, color):
    sx, sy = world_to_screen(x, y)
    sr = r * cam_zoom * W
    rl.draw_circle(int(sx), int(sy), max(sr, 1.0), color)

def draw_dabs_on_curve(p0, h0, h1, p1, color,
                       start_index=0,
                       s_on_segment=0.0,   # where on THIS segment we start searching
                       last_pos=None,      # world pos of last placed dab
                       last_r=None):
    """
    Spacing constraint: euclidean dist between consecutive dab centers
    == (r_a + r_b) * SPACING  (exact, via binary search)

    Returns: (next_index, s_on_segment_out, last_pos, last_r)
      s_on_segment_out: arc position on THIS segment where we stopped
                        (caller passes as s_on_segment to next segment,
                         but next segment starts at 0 so caller must handle offset)
    """
    pts, arc = build_curve(p0, h0, h1, p1)
    total_arc = arc[-1]

    idx = start_index
    cur_s = s_on_segment  # where we are on this segment

    if last_r is None:
        # Very first dab — place at cur_s (== 0)
        r0 = dab_radius(idx)
        pos = arc_to_pos(0.0, pts, arc)
        draw_circle_dab(pos[0], pos[1], r0, color)
        last_r = r0
        last_pos = pos
        cur_s = 0.0
        idx += 1

    while True:
        r_next = dab_radius(idx)
        required_dist = (last_r + r_next) * SPACING

        s_found, pos_found = find_s_at_exact_dist(
            last_pos, required_dist,
            s_min=cur_s,
            s_max=total_arc,
            pts=pts, arc=arc
        )

        if s_found is None:
            # Dab doesn't fit on remaining segment
            break

        draw_circle_dab(pos_found[0], pos_found[1], r_next, color)
        last_r = r_next
        last_pos = pos_found
        cur_s = s_found
        idx += 1

    # Return how far along this segment we got (as remaining arc from end)
    # Next segment needs to know: last_pos and last_r are the key state.
    # s_on_segment for next segment is 0 (it's a new curve), but last_pos carries over.
    return idx, last_pos, last_r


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

        next_idx, last_pos, last_r = draw_dabs_on_curve(
            P0, H0, H1, P1, DAB1_COLOR,
            start_index=0, s_on_segment=0.0, last_pos=None, last_r=None
        )
        draw_dabs_on_curve(
            P1, H2, H3, P3, DAB2_COLOR,
            start_index=next_idx, s_on_segment=0.0,
            last_pos=last_pos, last_r=last_r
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
        rl.draw_text(f"spacing={SPACING:.2f}  idx={next_idx}".encode(),
                     14, 66, 18, rl.Color(200, 200, 200, 200))
        rl.end_drawing()

    rl.close_window()

if __name__ == "__main__":
    main()
