"""
vkernels wiki animations.

Render (720p30):
    animations/render.sh          # or individually:
    manim -qm scenes.py Roofline
    manim -qm scenes.py BankConflicts
    manim -qm scenes.py OccupancyVsPipelining
    manim -qm scenes.py FP8Dialects

Output lands in animations/media/videos/scenes/<quality>/<Scene>.mp4.
render.sh flattens the useful artifacts into animations/media/ and extracts
poster PNGs (last frame) for static embedding.
"""

from manim import *

ACCENT = "#58C4DD"   # bandwidth / AMD-ish blue
ORANGE = "#FF8C42"   # compute / warning
GREEN = "#83C167"
RED = "#FC6255"
GRAY = "#888888"


# ---------------------------------------------------------------- roofline
class Roofline(Scene):
    def construct(self):
        title = Text("Roofline: name the binding resource, attack only that",
                     weight=BOLD, font_size=30).to_edge(UP, buff=0.3)
        self.play(Write(title))

        ox, oy = -6.3, -2.9
        W, H = 11.4, 4.2
        origin = np.array([ox, oy, 0])
        x_end = origin + np.array([W, 0, 0])

        x_axis = Line(origin, x_end, stroke_width=3, color=WHITE)
        y_axis = Line(origin, origin + np.array([0, H, 0]), stroke_width=3, color=WHITE)
        x_lab = Text("arithmetic intensity  (FLOP / byte, log)", font_size=22
                     ).next_to(x_axis, DOWN, buff=0.2)
        y_lab = Text("attainable TFLOP/s (log)", font_size=22
                     ).rotate(PI / 2).next_to(y_axis, LEFT, buff=0.3)
        self.play(Create(x_axis), Create(y_axis), FadeIn(x_lab), FadeIn(y_lab))

        ridge_x = 0.60 * W
        top_y = H - 0.30
        bw_roof = Line(origin + np.array([0, 0.15, 0]),
                       origin + np.array([ridge_x, top_y, 0]),
                       color=ACCENT, stroke_width=4)
        compute_roof = Line(origin + np.array([ridge_x, top_y, 0]),
                            x_end + np.array([0, top_y, 0]),
                            color=ORANGE, stroke_width=4)
        bw_lab = Text("bandwidth roof\n(2400 GB/s = 45% of 5300)", font_size=20, color=ACCENT
                      ).move_to(origin + np.array([2.6, top_y - 1.15, 0]), aligned_edge=LEFT)
        cu_lab = Text("compute roof\n(MFMA peak)", font_size=20, color=ORANGE
                      ).move_to(origin + np.array([W - 1.9, top_y - 0.75, 0]))
        ridge_dot = Dot(origin + np.array([ridge_x, top_y, 0]), color=YELLOW, radius=0.07)
        ridge_lab = Text("ridge point", font_size=20, color=YELLOW
                         ).next_to(ridge_dot, UP, buff=0.12)
        self.play(Create(bw_roof), FadeIn(bw_lab))
        self.play(Create(compute_roof), FadeIn(cu_lab))
        self.play(FadeIn(ridge_dot), Write(ridge_lab))
        self.wait(0.6)

        # kernel point below the roof
        kern = origin + np.array([0.20 * W, 0.35, 0])
        kdot = Dot(kern, color=GREEN, radius=0.09)
        klab = Text("serving GEMM: 36% of the REAL roof", font_size=20, color=GREEN
                    ).next_to(kdot, RIGHT, buff=0.18)
        self.play(FadeIn(kdot, scale=0.4), Write(klab))

        gap = DashedLine(kdot.get_center(),
                         kdot.get_center() + np.array([0, (top_y - 0.15) * (0.20 * W) / ridge_x + 0.15 - 0.35, 0]),
                         color=GREEN, stroke_width=2)
        self.play(Create(gap))
        self.wait(0.5)

        # the optimistic trap
        opt_roof = DashedLine(origin + np.array([0, 0.15 + 0.80, 0]),
                              origin + np.array([ridge_x, top_y + 0.80, 0]),
                              color=RED, stroke_width=3, dash_length=0.15)
        opt_lab = Text("roof from PEAK bandwidth: 2.2× optimistic",
                       font_size=20, color=RED
                       ).move_to(origin + np.array([ridge_x + 0.2, top_y + 1.0, 0]),
                                 aligned_edge=LEFT)
        self.play(Create(opt_roof), FadeIn(opt_lab))
        self.wait(0.6)

        takeaway = Text("projections assuming peak bandwidth are lies with a straight face",
                        font_size=24, color=GRAY).to_edge(DOWN, buff=0.2)
        self.play(Write(takeaway))
        self.wait(1.6)


# ---------------------------------------------------------- bank conflicts
class BankConflicts(Scene):
    def construct(self):
        title = Text("LDS bank conflicts: stride decides the cycle count",
                     weight=BOLD, font_size=30).to_edge(UP, buff=0.25)
        subtitle = Text("32 banks \u00b7 one word per bank per cycle", font_size=22, color=GRAY
                        ).next_to(title, DOWN, buff=0.12)
        self.play(Write(title), FadeIn(subtitle))

        n_banks = 32
        banks = VGroup(*[
            Rectangle(width=0.34, height=0.34, stroke_width=1,
                      stroke_color=GRAY, fill_color="#1a1a2e", fill_opacity=1)
            for _ in range(n_banks)
        ]).arrange(RIGHT, buff=0.035).move_to(UP * 1.9)
        ids = VGroup(*[Text(str(i), font_size=11, color=GRAY)
                       .move_to(r.get_bottom() + DOWN * 0.14)
                       for i, r in enumerate(banks)])
        banks_lab = Text("banks 0\u201331", font_size=16, color=GRAY
                         ).next_to(ids, DOWN, buff=0.06)
        self.play(Create(banks), FadeIn(ids), FadeIn(banks_lab))

        def lane_row(lane_to_bank, color, y, size=14):
            row = VGroup()
            for lane, b in enumerate(lane_to_bank):
                t = Text(f"L{lane}", font_size=size, color=color)
                box = Rectangle(width=0.27, height=0.24, stroke_width=1,
                                stroke_color=color, fill_color=color, fill_opacity=0.12)
                t.move_to(box)
                row.add(VGroup(box, t))
            row.arrange(RIGHT, buff=0.06)
            row.set(width=9.6)
            row.move_to(np.array([1.5, y, 0]))
            return row

        # stride 1: every lane its own bank
        l1 = Text("stride 1:", font_size=22, color=GREEN).to_edge(LEFT, buff=0.45
                    ).shift(UP * 0.55)
        r1 = lane_row(list(range(32)), GREEN, 0.55)
        c1 = Text("1 word/cycle \u2014 every bank distinct", font_size=20, color=GREEN
                  ).next_to(r1, DOWN, buff=0.12)
        self.play(FadeIn(l1), LaggedStart(*[FadeIn(m, scale=0.5) for m in r1], lag_ratio=0.02))
        self.play(Write(c1))
        self.wait(0.7)

        # stride 8: lanes 0,8,16,24,... collapse onto 4 banks -> 8-way conflict
        stride8 = [(8 * i) % 32 for i in range(32)]
        l2 = Text("stride 8:", font_size=22, color=RED).to_edge(LEFT, buff=0.45
                    ).shift(UP * -2.1)
        stacks = VGroup()
        for b in (0, 8, 16, 24):
            stack = VGroup()
            # bank b receives the lanes L with (8*L) % 32 == b
            lanes = [L for L in range(32) if (8 * L) % 32 == b]
            for L in lanes:
                t = Text(f"L{L}", font_size=11, color=RED)
                box = Rectangle(width=0.30, height=0.17, stroke_width=1,
                                stroke_color=RED, fill_color=RED, fill_opacity=0.12)
                t.move_to(box)
                stack.add(VGroup(box, t))
            stack.arrange(DOWN, buff=0.02)
            stack.move_to(np.array([banks[b].get_x(), -0.25 - stack.height / 2, 0]))
            stacks.add(stack)
        c2 = Text("8-way conflict \u2192 8 cycles", font_size=20, color=RED
                  ).next_to(stacks, DOWN, buff=0.12)
        self.play(FadeIn(l2), LaggedStart(*[FadeIn(m, scale=0.6) for m in stacks], lag_ratio=0.05))
        self.play(Write(c2))
        self.wait(0.7)

        # swizzle: XOR high bits into low bits -> bijection, one word/cycle again
        swizzled = [(i ^ (i >> 2)) % 32 for i in range(32)]
        assert len(set(swizzled)) == 32
        l3 = Text("XOR-swizzled:", font_size=22, color=ACCENT).to_edge(LEFT, buff=0.45
                    ).shift(UP * -2.75)
        r3 = lane_row(swizzled, ACCENT, -2.75)
        c3 = Text("stride-8 access lands 1-per-bank again \u2192 1 word/cycle", font_size=20,
                  color=ACCENT).next_to(r3, DOWN, buff=0.12)
        self.play(FadeIn(l3), LaggedStart(*[FadeIn(m, scale=0.5) for m in r3], lag_ratio=0.02))
        self.play(Write(c3))
        self.wait(0.9)

        takeaway = Text("branchy decode cost 2.7\u00d7 in the GLM fp8 GEMV \u2014 layout is a contract",
                        font_size=22, color=GRAY).to_edge(DOWN, buff=0.15)
        self.play(Write(takeaway))
        self.wait(1.6)


# ------------------------------------------------ occupancy vs pipelining
class OccupancyVsPipelining(Scene):
    def construct(self):
        title = Text("Occupancy beats pipelining: more blocks, not deeper pipelines",
                     weight=BOLD, font_size=28).to_edge(UP, buff=0.25)
        self.play(Write(title))

        n_side, side = 12, 0.34
        grid = VGroup(*[
            Square(side_length=side, stroke_width=1, stroke_color=GRAY,
                   fill_color="#222233", fill_opacity=1)
            for _ in range(n_side * n_side)
        ]).arrange_in_grid(rows=n_side, cols=n_side, buff=0.04)
        grid.move_to(RIGHT * 2.6)
        cu_lab = Text("228 CUs (MI300A) — schematic", font_size=18, color=GRAY
                      ).next_to(grid, DOWN, buff=0.2)
        self.play(Create(grid), FadeIn(cu_lab))

        configs = [
            ("tile 128×128 (one wave per expert)", 18,
             "grid too small:\nthe memory bus idles during compute", RED),
            ("tile 128×64", 40,
             "2× the blocks…\n~1.5× faster already", ORANGE),
            ("tile 128×16", 144,
             "more redundant weight traffic,\nyet 1.5–2.7× faster:\nthe CUs are finally full", GREEN),
        ]
        prev = None
        for label, count, msg, color in configs:
            lab = Text(label, font_size=24, color=color).move_to(LEFT * 3.4 + UP * 2.2)
            counter = Text(f"blocks in flight: {count}", font_size=24, color=color
                           ).move_to(LEFT * 3.4 + UP * 1.4)
            note = Text(msg, font_size=22, color=color, line_spacing=0.9
                        ).move_to(LEFT * 3.4 + DOWN * 0.6)
            to_light = [g for g in grid[:count]]
            anims = [FadeIn(lab, shift=UP * 0.2), FadeIn(counter), FadeIn(note),
                     LaggedStart(*[g.animate.set_fill(color, 0.9).set_stroke(color, 1.5)
                                   for g in to_light], lag_ratio=0.02)]
            if prev is not None:
                anims.insert(0, FadeOut(prev))
            self.play(*anims, run_time=1.6)
            prev = VGroup(lab, counter, note)
            self.wait(1.0)

        takeaway = Text("double-buffering: implemented, measured, reverted twice — the counters decide",
                        font_size=22, color=GRAY).to_edge(DOWN, buff=0.2)
        self.play(Write(takeaway))
        self.wait(1.8)


# ------------------------------------------------------- fp8 dialects
class FP8Dialects(Scene):
    def construct(self):
        title = Text("e4m3fn vs e4m3fnuz: two dialects of \"fp8\"",
                     weight=BOLD, font_size=32).to_edge(UP, buff=0.3)
        self.play(Write(title))

        def byte_diagram(pos, name, s_col, e_col, m_col, facts, fact_color):
            cells = VGroup()
            pattern = [("S", s_col)] + [("E", e_col)] * 4 + [("M", m_col)] * 3
            for ch, col in pattern:
                box = Square(side_length=0.52, stroke_width=2, stroke_color=col,
                             fill_color=col, fill_opacity=0.18)
                t = Text(ch, font_size=20, color=col).move_to(box)
                cells.add(VGroup(box, t))
            cells.arrange(RIGHT, buff=0.05).move_to(pos)
            name_t = Text(name, weight=BOLD, font_size=24).next_to(cells, UP, buff=0.25)
            facts_t = Text(facts, font_size=20, color=fact_color, line_spacing=0.9
                           ).next_to(cells, DOWN, buff=0.3)
            return VGroup(cells, name_t, facts_t)

        left = byte_diagram(LEFT * 3.1 + UP * 0.7, "e4m3fn  (NVIDIA / OCP)",
                            GRAY, ACCENT, GREEN,
                            "bias 7 · max ±448 · NaN = 0x7F/0xFF\n"
                            "torch float8_e4m3fn · Triton float8e4nv", ACCENT)
        right = byte_diagram(RIGHT * 3.1 + UP * 0.7, "e4m3fnuz  (AMD / ROCm)",
                             GRAY, ORANGE, GREEN,
                             "bias 8 · max ±240 · NaN = 0x80 · no −0\n"
                             "torch float8_e4m3fnuz · Triton float8e4b8", ORANGE)
        self.play(FadeIn(left, shift=RIGHT * 0.3), FadeIn(right, shift=LEFT * 0.3))
        self.wait(0.8)

        # same byte, different value
        byte_lab = Text("byte 0x01 decodes as…", font_size=22).move_to(UP * -1.15)
        self.play(Write(byte_lab))
        v_fn = Text("2⁻⁹  (fn: 2¹⁻⁷ · 1/8)", font_size=24, color=ACCENT
                    ).move_to(LEFT * 3.1 + DOWN * 1.9)
        v_fnuz = Text("2⁻¹⁰  (fnuz: 2¹⁻⁸ · 1/8)", font_size=24, color=ORANGE
                      ).move_to(RIGHT * 3.1 + DOWN * 1.9)
        self.play(Write(v_fn), Write(v_fnuz))
        self.wait(0.4)

        warn = Text("same bytes → different numbers (≈2× small); max clips at 240 vs 448",
                    font_size=22, color=RED).move_to(DOWN * 2.40)
        warn2 = Text("NaN sentinels disagree (0x80 is finite under fn!) —",
                     font_size=22, color=RED).move_to(DOWN * 2.85)
        warn3 = Text("never memcpy fp8 across the boundary",
                     font_size=22, color=RED).move_to(DOWN * 3.30)
        self.play(FadeIn(warn), FadeIn(warn2), FadeIn(warn3))
        self.wait(0.5)

        fix = Text("convert: decode (bias 7) → clamp ±240 → re-encode (bias 8). Once. Loudly.",
                   font_size=24, color=GREEN).to_edge(DOWN, buff=0.15)
        self.play(Write(fix))
        self.wait(1.8)
