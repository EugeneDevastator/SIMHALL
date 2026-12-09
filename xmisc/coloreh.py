import tkinter as tk
import math
import numpy as np

# ── OKLAB conversion (vectorized NumPy) ─────────────────────────────────────

def lin_np(c):
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)

def to_srgb_np(c):
    return np.where(c <= 0.0031308, 12.92 * c, 1.055 * c ** (1 / 2.4) - 0.055)

def linear_rgb_to_oklab_np(r, g, b):
    l = 0.4122214708*r + 0.5363325363*g + 0.0514459929*b
    m = 0.2119034982*r + 0.6806995451*g + 0.1073969566*b
    s = 0.0883024619*r + 0.2817188376*g + 0.6299787005*b
    l_ = np.cbrt(l); m_ = np.cbrt(m); s_ = np.cbrt(s)
    L  =  0.2104542553*l_ + 0.7936177850*m_ - 0.0040720468*s_
    a  =  1.9779984951*l_ - 2.4285922050*m_ + 0.4505937099*s_
    b_ =  0.0259040371*l_ + 0.7827717662*m_ - 0.8086757660*s_
    return L, a, b_

def oklab_to_linear_rgb_np(L, a, b_):
    l_ = L + 0.3963377774*a + 0.2158037573*b_
    m_ = L - 0.1055613458*a - 0.0638541728*b_
    s_ = L - 0.0894841775*a - 1.2914855480*b_
    l = l_**3; m = m_**3; s = s_**3
    r =  4.0767416621*l - 3.3077115913*m + 0.2309699292*s
    g = -1.2684380046*l + 2.6097574011*m - 0.3413193965*s
    b =  -0.0041960863*l - 0.7034186147*m + 1.7076147010*s
    return r, g, b

def srgb_to_oklab_np(r, g, b):
    return linear_rgb_to_oklab_np(lin_np(r), lin_np(g), lin_np(b))

# ── scalar helpers (for single-pixel ops) ───────────────────────────────────

def lin(c):
    return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4

def to_srgb(c):
    c = max(0.0, min(1.0, c))
    return 12.92 * c if c <= 0.0031308 else 1.055 * c ** (1 / 2.4) - 0.055

def linear_rgb_to_oklab(r, g, b):
    l = 0.4122214708*r + 0.5363325363*g + 0.0514459929*b
    m = 0.2119034982*r + 0.6806995451*g + 0.1073969566*b
    s = 0.0883024619*r + 0.2817188376*g + 0.6299787005*b
    l_, m_, s_ = l**(1/3), m**(1/3), s**(1/3)
    L  =  0.2104542553*l_ + 0.7936177850*m_ - 0.0040720468*s_
    a  =  1.9779984951*l_ - 2.4285922050*m_ + 0.4505937099*s_
    b_ =  0.0259040371*l_ + 0.7827717662*m_ - 0.8086757660*s_
    return L, a, b_

def oklab_to_linear_rgb(L, a, b_):
    l_ = L + 0.3963377774*a + 0.2158037573*b_
    m_ = L - 0.1055613458*a - 0.0638541728*b_
    s_ = L - 0.0894841775*a - 1.2914855480*b_
    l, m, s = l_**3, m_**3, s_**3
    r =  4.0767416621*l - 3.3077115913*m + 0.2309699292*s
    g = -1.2684380046*l + 2.6097574011*m - 0.3413193965*s
    b =  -0.0041960863*l - 0.7034186147*m + 1.7076147010*s
    return r, g, b

def srgb_to_oklab(r, g, b):
    return linear_rgb_to_oklab(lin(r), lin(g), lin(b))

def oklab_to_srgb(L, a, b_):
    r, g, b = oklab_to_linear_rgb(L, a, b_)
    return to_srgb(r), to_srgb(g), to_srgb(b)

def rgb_to_hex(r, g, b):
    return "#{:02x}{:02x}{:02x}".format(
        int(max(0.0, min(1.0, r))*255),
        int(max(0.0, min(1.0, g))*255),
        int(max(0.0, min(1.0, b))*255))

def blend_oklab(c1, c2, t):
    L1,a1,b1 = srgb_to_oklab(*c1)
    L2,a2,b2 = srgb_to_oklab(*c2)
    return oklab_to_srgb(L1+(L2-L1)*t, a1+(a2-a1)*t, b1+(b2-b1)*t)

YELLOW_L = srgb_to_oklab(1.0, 1.0, 0.0)[0]   # ≈ 0.9679

# ── Vectorized max-chroma + pad render ──────────────────────────────────────

def compute_max_chroma_row(L, hues_deg, steps=32):
    """
    For a 1-D array of hue angles (degrees) at fixed L,
    return max chroma array via vectorized binary search.
    """
    h = np.radians(hues_deg)
    cos_h = np.cos(h); sin_h = np.sin(h)
    lo = np.zeros_like(h)
    hi = np.full_like(h, 0.5)
    for _ in range(steps):
        mid = (lo + hi) / 2
        a = mid * cos_h
        b = mid * sin_h
        lr, mg, sb = oklab_to_linear_rgb_np(L, a, b)
        inside = (lr >= -1e-4) & (lr <= 1+1e-4) & \
                 (mg >= -1e-4) & (mg <= 1+1e-4) & \
                 (sb >= -1e-4) & (sb <= 1+1e-4)
        lo = np.where(inside, mid, lo)
        hi = np.where(inside, hi, mid)
    return lo

def render_pad_np(L, W, H):
    """
    Returns uint8 RGB array shape (H, W, 3).
    X = hue 0-360, Y = saturation top(1) to bottom(0).
    """
    hues = np.linspace(0, 360, W, endpoint=False)          # (W,)
    sats = np.linspace(1.0, 0.0, H)                        # (H,) top=1

    # max chroma per hue column — compute once for this L
    C_max = compute_max_chroma_row(L, hues)                 # (W,)

    # broadcast: chroma[y,x] = sat[y] * C_max[x]
    C = sats[:, None] * C_max[None, :]                     # (H, W)

    h_rad = np.radians(hues)
    a_full = C * np.cos(h_rad)[None, :]                    # (H, W)
    b_full = C * np.sin(h_rad)[None, :]                    # (H, W)
    L_full = np.full((H, W), L)

    r, g, b = oklab_to_linear_rgb_np(L_full, a_full, b_full)
    r = np.clip(to_srgb_np(r), 0, 1)
    g = np.clip(to_srgb_np(g), 0, 1)
    b = np.clip(to_srgb_np(b), 0, 1)

    rgb = np.stack([r, g, b], axis=2)                      # (H, W, 3)
    return (rgb * 255).astype(np.uint8)

def np_to_photoimage(arr):
    """Convert (H,W,3) uint8 numpy array → tk.PhotoImage without PIL."""
    H, W = arr.shape[:2]
    # Build PPM in memory — tkinter can load it directly
    header = f"P6\n{W} {H}\n255\n".encode()
    ppm = header + arr.tobytes()
    img = tk.PhotoImage(width=W, height=H)
    img.put(ppm)   # tkinter accepts raw PPM bytes
    return img

# ── App ─────────────────────────────────────────────────────────────────────

PAD_W   = 800
PAD_H   = 500
BLEND_W = 800
BLEND_H = 60

class ColorApp(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Perceptual Colour Explorer  (OKLCH + NumPy)")
        self.resizable(False, False)

        self.lum_var = tk.DoubleVar(value=0.75)
        self.mid_var = tk.DoubleVar(value=0.5)
        self.color_left    = None
        self.color_right   = None
        self._pick_left_xy  = None
        self._pick_right_xy = None
        self._pad_img  = None
        self._pad_arr  = None   # last rendered numpy array — for instant pixel lookup
        self._after_id = None

        self._build_ui()
        self.after(50, self._draw_pad)

    # ── UI ──────────────────────────────────────────────────────────────────

    def _build_ui(self):
        p = dict(padx=10, pady=3)

        tk.Label(self,
            text="Hue (X) × Saturation (Y, top=full)   left-click/drag = A   right-click/drag = B",
            font=("Helvetica", 11)).pack(**p)

        self.pad_canvas = tk.Canvas(self, width=PAD_W, height=PAD_H,
                                    cursor="crosshair", bd=0, highlightthickness=1,
                                    bg="#111")
        self.pad_canvas.pack(**p)
        self.pad_canvas.bind("<Button-1>",  self._pick_left)
        self.pad_canvas.bind("<Button-3>",  self._pick_right)
        self.pad_canvas.bind("<B1-Motion>", self._pick_left)
        self.pad_canvas.bind("<B3-Motion>", self._pick_right)

        lf = tk.Frame(self); lf.pack(**p)
        tk.Label(lf, text="Luminosity:", font=("Helvetica", 10)).pack(side=tk.LEFT)
        self.lum_label = tk.Label(lf, text="", font=("Helvetica", 10), width=10)
        self.lum_label.pack(side=tk.LEFT)
        tk.Scale(lf, variable=self.lum_var, from_=0.0, to=1.0,
                 resolution=0.005, orient=tk.HORIZONTAL, length=480,
                 showvalue=False,
                 command=lambda _: self._schedule_redraw()).pack(side=tk.LEFT)

        sf = tk.Frame(self); sf.pack(**p)
        tk.Label(sf, text="A", font=("Helvetica", 11, "bold")).grid(row=0, column=0)
        self.swatch_left = tk.Canvas(sf, width=120, height=44, bg="#888",
                                     bd=1, relief="sunken")
        self.swatch_left.grid(row=0, column=1, padx=6)
        tk.Label(sf, text="B", font=("Helvetica", 11, "bold")).grid(row=0, column=2)
        self.swatch_right = tk.Canvas(sf, width=120, height=44, bg="#888",
                                      bd=1, relief="sunken")
        self.swatch_right.grid(row=0, column=3, padx=6)
        self.hex_label = tk.Label(sf, text="Pick colours from the pad",
                                  font=("Helvetica", 10))
        self.hex_label.grid(row=0, column=4, padx=10)

        tk.Label(self, text="Blend  A → B", font=("Helvetica", 11)).pack(**p)
        self.blend_canvas = tk.Canvas(self, width=BLEND_W, height=BLEND_H,
                                      bd=0, highlightthickness=1)
        self.blend_canvas.pack(**p)

        mf = tk.Frame(self); mf.pack(**p)
        tk.Label(mf, text="Blend curve  (left=ease-in  centre=linear  right=ease-out):",
                 font=("Helvetica", 10)).pack(side=tk.LEFT)
        tk.Scale(mf, variable=self.mid_var, from_=0.0, to=1.0,
                 resolution=0.01, orient=tk.HORIZONTAL, length=380,
                 showvalue=False,
                 command=lambda _: self._draw_blend_ramp()).pack(side=tk.LEFT)
        self.power_label = tk.Label(mf, text="power=1.00",
                                    font=("Helvetica", 10), width=12)
        self.power_label.pack(side=tk.LEFT, padx=8)

        self._draw_blend_ramp()

    # ── helpers ─────────────────────────────────────────────────────────────

    def _current_L(self):
        return self.lum_var.get() * YELLOW_L

    def _blend_power(self):
        return 10 ** (2*self.mid_var.get() - 1)

    def _color_at_xy(self, x, y):
        """Read colour from the cached numpy array — instant, no recompute."""
        if self._pad_arr is None:
            return (0.5, 0.5, 0.5)
        px = max(0, min(PAD_W-1, x))
        py = max(0, min(PAD_H-1, y))
        r, g, b = self._pad_arr[py, px] / 255.0
        return (r, g, b)

    # ── drawing ─────────────────────────────────────────────────────────────

    def _schedule_redraw(self):
        if self._after_id:
            self.after_cancel(self._after_id)
        self._after_id = self.after(120, self._draw_pad)

    def _draw_pad(self):
        self._after_id = None
        L = self._current_L()
        self.lum_label.config(text=f"L={L:.4f}")

        arr = render_pad_np(L, PAD_W, PAD_H)
        self._pad_arr = arr

        img = np_to_photoimage(arr)
        self._pad_img = img

        self.pad_canvas.delete("all")
        self.pad_canvas.create_image(0, 0, anchor="nw", image=self._pad_img)

        # re-sample picks at new luminosity
        if self._pick_left_xy:
            self.color_left  = self._color_at_xy(*self._pick_left_xy)
        if self._pick_right_xy:
            self.color_right = self._color_at_xy(*self._pick_right_xy)

        self._update_swatches()
        self._redraw_markers()
        self._draw_blend_ramp()

    def _draw_blend_ramp(self):
        self.blend_canvas.delete("all")
        power = self._blend_power()
        self.power_label.config(text=f"power={power:.2f}")

        if not self.color_left or not self.color_right:
            self.blend_canvas.create_text(BLEND_W//2, BLEND_H//2,
                text="Pick two colours first", fill="grey40",
                font=("Helvetica", 12))
            return

        t_vals = np.linspace(0, 1, BLEND_W) ** power
        L1,a1,b1 = srgb_to_oklab(*self.color_left)
        L2,a2,b2 = srgb_to_oklab(*self.color_right)
        Lv = L1 + (L2-L1)*t_vals
        av = a1 + (a2-a1)*t_vals
        bv = b1 + (b2-b1)*t_vals
        r,g,b = oklab_to_linear_rgb_np(Lv, av, bv)
        r = np.clip(to_srgb_np(r), 0, 1)
        g = np.clip(to_srgb_np(g), 0, 1)
        b = np.clip(to_srgb_np(b), 0, 1)
        row = (np.stack([r,g,b], axis=1)*255).astype(np.uint8)  # (W, 3)
        arr = np.tile(row[None,:,:], (BLEND_H, 1, 1))           # (H, W, 3)

        img = np_to_photoimage(arr)
        self._blend_img = img
        self.blend_canvas.create_image(0, 0, anchor="nw", image=img)

    def _redraw_markers(self):
        self.pad_canvas.delete("marker")
        def mark(xy, label, ring, dot):
            if xy is None: return
            x, y = xy
            r = 9
            self.pad_canvas.create_oval(x-r, y-r, x+r, y+r,
                outline=ring, fill="", width=2, tags="marker")
            self.pad_canvas.create_oval(x-3, y-3, x+3, y+3,
                outline=dot, fill=dot, tags="marker")
            self.pad_canvas.create_text(x+r+5, y, text=label,
                fill=ring, font=("Helvetica", 10, "bold"),
                anchor="w", tags="marker")
        mark(self._pick_left_xy,  "A", "white", "white")
        mark(self._pick_right_xy, "B", "black", "black")

    # ── interaction ─────────────────────────────────────────────────────────

    def _pick_left(self, event):
        self._pick_left_xy = (event.x, event.y)
        self.color_left = self._color_at_xy(event.x, event.y)
        self._update_swatches(); self._redraw_markers(); self._draw_blend_ramp()

    def _pick_right(self, event):
        self._pick_right_xy = (event.x, event.y)
        self.color_right = self._color_at_xy(event.x, event.y)
        self._update_swatches(); self._redraw_markers(); self._draw_blend_ramp()

    def _update_swatches(self):
        if self.color_left:
            self.swatch_left.config(bg=rgb_to_hex(*self.color_left))
        if self.color_right:
            self.swatch_right.config(bg=rgb_to_hex(*self.color_right))
        parts = []
        if self.color_left:  parts.append(f"A = {rgb_to_hex(*self.color_left).upper()}")
        if self.color_right: parts.append(f"B = {rgb_to_hex(*self.color_right).upper()}")
        self.hex_label.config(text="   ".join(parts) or "Pick colours from the pad")


if __name__ == "__main__":
    app = ColorApp()
    app.mainloop()
