import tkinter as tk
import math

# ── OKLAB conversion ────────────────────────────────────────────────────────

def lin(c):
    return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4

def to_srgb(c):
    c = max(0.0, min(1.0, c))
    return 12.92 * c if c <= 0.0031308 else 1.055 * c ** (1 / 2.4) - 0.055

def linear_rgb_to_oklab(r, g, b):
    l = 0.4122214708 * r + 0.5363325363 * g + 0.0514459929 * b
    m = 0.2119034982 * r + 0.6806995451 * g + 0.1073969566 * b
    s = 0.0883024619 * r + 0.2817188376 * g + 0.6299787005 * b
    l_, m_, s_ = l ** (1/3), m ** (1/3), s ** (1/3)
    L  =  0.2104542553 * l_ + 0.7936177850 * m_ - 0.0040720468 * s_
    a  =  1.9779984951 * l_ - 2.4285922050 * m_ + 0.4505937099 * s_
    b_ =  0.0259040371 * l_ + 0.7827717662 * m_ - 0.8086757660 * s_
    return L, a, b_

def oklab_to_linear_rgb(L, a, b_):
    l_ = L + 0.3963377774 * a + 0.2158037573 * b_
    m_ = L - 0.1055613458 * a - 0.0638541728 * b_
    s_ = L - 0.0894841775 * a - 1.2914855480 * b_
    l, m, s = l_ ** 3, m_ ** 3, s_ ** 3
    r =  4.0767416621 * l - 3.3077115913 * m + 0.2309699292 * s
    g = -1.2684380046 * l + 2.6097574011 * m - 0.3413193965 * s
    b =  -0.0041960863 * l - 0.7034186147 * m + 1.7076147010 * s
    return r, g, b

def srgb_to_oklab(r, g, b):
    return linear_rgb_to_oklab(lin(r), lin(g), lin(b))

def oklab_to_srgb(L, a, b_):
    r, g, b = oklab_to_linear_rgb(L, a, b_)
    return to_srgb(r), to_srgb(g), to_srgb(b)

def oklch_to_oklab(L, C, h_deg):
    h = math.radians(h_deg)
    return L, C * math.cos(h), C * math.sin(h)

def oklab_to_oklch(L, a, b_):
    C = math.sqrt(a*a + b_*b_)
    h = math.degrees(math.atan2(b_, a)) % 360
    return L, C, h

# ── Gamut helpers ───────────────────────────────────────────────────────────

def in_srgb_gamut(r, g, b, tol=0.0001):
    return (-tol <= r <= 1+tol and -tol <= g <= 1+tol and -tol <= b <= 1+tol)

def max_chroma_for_LH(L, h_deg, steps=40):
    """Binary search: max C that stays in sRGB gamut."""
    lo, hi = 0.0, 0.5
    for _ in range(steps):
        mid = (lo + hi) / 2
        r, g, b = oklab_to_linear_rgb(*oklch_to_oklab(L, mid, h_deg))
        if in_srgb_gamut(r, g, b):
            lo = mid
        else:
            hi = mid
    return lo

def oklch_to_srgb_gamut(L, C, h_deg):
    C_use = min(C, max_chroma_for_LH(L, h_deg))
    r, g, b = oklab_to_linear_rgb(*oklch_to_oklab(L, C_use, h_deg))
    return to_srgb(r), to_srgb(g), to_srgb(b)

# ── Ceiling: OKLCH L of pure yellow #FFFF00 ─────────────────────────────────
# Compute it at runtime so it's exact, not a magic number.
YELLOW_L, _, _ = srgb_to_oklab(1.0, 1.0, 0.0)   # ≈ 0.9679

def rgb_to_hex(r, g, b):
    return "#{:02x}{:02x}{:02x}".format(
        int(max(0.0, min(1.0, r)) * 255),
        int(max(0.0, min(1.0, g)) * 255),
        int(max(0.0, min(1.0, b)) * 255))

def blend_oklab(c1_srgb, c2_srgb, t):
    L1, a1, b1 = srgb_to_oklab(*c1_srgb)
    L2, a2, b2 = srgb_to_oklab(*c2_srgb)
    return oklab_to_srgb(
        L1 + (L2 - L1) * t,
        a1 + (a2 - a1) * t,
        b1 + (b2 - b1) * t)

# ── App ─────────────────────────────────────────────────────────────────────

class ColorApp(tk.Tk):
    HUE_W,   HUE_H   = 800, 80
    BLEND_W, BLEND_H = 800, 80
    SWATCH_H          = 50

    def __init__(self):
        super().__init__()
        self.title(f"Perceptual Colour Explorer  (OKLCH,  yellow L={YELLOW_L:.4f})")
        self.resizable(False, False)

        self.lum_var = tk.DoubleVar(value=0.5)
        self.mid_var = tk.DoubleVar(value=0.5)

        self.color_left    = None
        self.color_right   = None
        self._pick_x_left  = None
        self._pick_x_right = None

        self._build_ui()
        self._draw_hue_ramp()
        self._draw_blend_ramp()

    # ── UI ──────────────────────────────────────────────────────────────────

    def _build_ui(self):
        pad = dict(padx=10, pady=4)

        tk.Label(self,
                 text="Perceptual hue ramp (OKLCH)   left-click = A   right-click = B",
                 font=("Helvetica", 11)).pack(**pad)

        self.hue_canvas = tk.Canvas(
            self, width=self.HUE_W, height=self.HUE_H,
            cursor="crosshair", bd=0, highlightthickness=1)
        self.hue_canvas.pack(**pad)
        self.hue_canvas.bind("<Button-1>", self._pick_left)
        self.hue_canvas.bind("<Button-3>", self._pick_right)

        lf = tk.Frame(self); lf.pack(**pad)
        tk.Label(lf, text="Luminosity:", font=("Helvetica", 10)).pack(side=tk.LEFT)
        self.lum_label = tk.Label(lf, text="", font=("Helvetica", 10), width=10)
        self.lum_label.pack(side=tk.LEFT)
        tk.Scale(lf, variable=self.lum_var, from_=0.0, to=1.0,
                 resolution=0.005, orient=tk.HORIZONTAL, length=500,
                 showvalue=False,
                 command=lambda _: self._on_lum_change()).pack(side=tk.LEFT)

        sf = tk.Frame(self); sf.pack(**pad)
        tk.Label(sf, text="A", font=("Helvetica", 11, "bold")).grid(row=0, column=0)
        self.swatch_left = tk.Canvas(sf, width=120, height=self.SWATCH_H,
                                     bg="#888", bd=1, relief="sunken")
        self.swatch_left.grid(row=0, column=1, padx=6)
        tk.Label(sf, text="B", font=("Helvetica", 11, "bold")).grid(row=0, column=2)
        self.swatch_right = tk.Canvas(sf, width=120, height=self.SWATCH_H,
                                      bg="#888", bd=1, relief="sunken")
        self.swatch_right.grid(row=0, column=3, padx=6)
        self.hex_label = tk.Label(sf, text="Pick colours from the ramp",
                                  font=("Helvetica", 10))
        self.hex_label.grid(row=0, column=4, padx=10)

        tk.Label(self, text="Blend ramp  A → B",
                 font=("Helvetica", 11)).pack(**pad)
        self.blend_canvas = tk.Canvas(
            self, width=self.BLEND_W, height=self.BLEND_H,
            bd=0, highlightthickness=1)
        self.blend_canvas.pack(**pad)

        mf = tk.Frame(self); mf.pack(**pad)
        tk.Label(mf, text="Blend curve  (left=ease-in  centre=linear  right=ease-out):",
                 font=("Helvetica", 10)).pack(side=tk.LEFT)
        tk.Scale(mf, variable=self.mid_var, from_=0.0, to=1.0,
                 resolution=0.01, orient=tk.HORIZONTAL, length=400,
                 showvalue=False,
                 command=lambda _: self._draw_blend_ramp()).pack(side=tk.LEFT)
        self.power_label = tk.Label(mf, text="power=1.00", font=("Helvetica", 10), width=12)
        self.power_label.pack(side=tk.LEFT, padx=8)

    # ── helpers ─────────────────────────────────────────────────────────────

    def _current_L(self):
        """Slider 0→1 maps to OKLCH L 0→YELLOW_L."""
        return self.lum_var.get() * YELLOW_L

    def _blend_power(self):
        return 10 ** (2 * self.mid_var.get() - 1)

    def _hue_color_at(self, x):
        h_deg = (x / self.HUE_W) * 360.0
        L = self._current_L()
        C_max = max_chroma_for_LH(L, h_deg)
        return oklch_to_srgb_gamut(L, C_max, h_deg)

    # ── drawing ─────────────────────────────────────────────────────────────

    def _draw_hue_ramp(self):
        self.hue_canvas.delete("all")
        img = tk.PhotoImage(width=self.HUE_W, height=self.HUE_H)
        row_data = [rgb_to_hex(*self._hue_color_at(x)) for x in range(self.HUE_W)]
        row_str = "{" + " ".join(row_data) + "}"
        img.put(" ".join([row_str] * self.HUE_H))
        self.hue_canvas._img = img
        self.hue_canvas.create_image(0, 0, anchor="nw", image=img)
        self._redraw_markers()

    def _draw_blend_ramp(self):
        self.blend_canvas.delete("all")
        power = self._blend_power()
        self.power_label.config(text=f"power={power:.2f}")

        if self.color_left is None or self.color_right is None:
            self.blend_canvas.create_text(
                self.BLEND_W // 2, self.BLEND_H // 2,
                text="Pick two colours first", fill="grey40",
                font=("Helvetica", 12))
            return

        img = tk.PhotoImage(width=self.BLEND_W, height=self.BLEND_H)
        row_data = []
        for x in range(self.BLEND_W):
            t = (x / (self.BLEND_W - 1)) ** power
            row_data.append(rgb_to_hex(*blend_oklab(self.color_left, self.color_right, t)))
        row_str = "{" + " ".join(row_data) + "}"
        img.put(" ".join([row_str] * self.BLEND_H))
        self.blend_canvas._img = img
        self.blend_canvas.create_image(0, 0, anchor="nw", image=img)

    def _redraw_markers(self):
        self.hue_canvas.delete("marker")
        if self._pick_x_left is not None:
            x = self._pick_x_left
            self.hue_canvas.create_polygon(
                x-6, self.HUE_H, x+6, self.HUE_H, x, self.HUE_H-12,
                fill="white", outline="black", tags="marker")
            self.hue_canvas.create_text(
                x, self.HUE_H-20, text="A", fill="white",
                font=("Helvetica", 9, "bold"), tags="marker")
        if self._pick_x_right is not None:
            x = self._pick_x_right
            self.hue_canvas.create_polygon(
                x-6, 0, x+6, 0, x, 12,
                fill="black", outline="white", tags="marker")
            self.hue_canvas.create_text(
                x, 20, text="B", fill="black",
                font=("Helvetica", 9, "bold"), tags="marker")

    # ── interaction ─────────────────────────────────────────────────────────

    def _pick_left(self, event):
        self._pick_x_left = max(0, min(self.HUE_W - 1, event.x))
        self.color_left = self._hue_color_at(self._pick_x_left)
        self._update_swatches(); self._redraw_markers(); self._draw_blend_ramp()

    def _pick_right(self, event):
        self._pick_x_right = max(0, min(self.HUE_W - 1, event.x))
        self.color_right = self._hue_color_at(self._pick_x_right)
        self._update_swatches(); self._redraw_markers(); self._draw_blend_ramp()

    def _update_swatches(self):
        if self.color_left:
            self.swatch_left.config(bg=rgb_to_hex(*self.color_left))
        if self.color_right:
            self.swatch_right.config(bg=rgb_to_hex(*self.color_right))
        parts = []
        if self.color_left:  parts.append(f"A = {rgb_to_hex(*self.color_left).upper()}")
        if self.color_right: parts.append(f"B = {rgb_to_hex(*self.color_right).upper()}")
        self.hex_label.config(text="   ".join(parts) or "Pick colours from the ramp")

    def _on_lum_change(self):
        L = self._current_L()
        self.lum_label.config(text=f"L={L:.4f}")
        if self._pick_x_left  is not None: self.color_left  = self._hue_color_at(self._pick_x_left)
        if self._pick_x_right is not None: self.color_right = self._hue_color_at(self._pick_x_right)
        self._update_swatches()
        self._draw_hue_ramp()
        self._draw_blend_ramp()


if __name__ == "__main__":
    app = ColorApp()
    app.mainloop()
