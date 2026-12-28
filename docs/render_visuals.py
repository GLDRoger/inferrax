#!/usr/bin/env python3
"""
Generate publication-grade light & dark 2x Retina PNG charts for Inferrax.

Design grammar:
- Swiss / editorial grid: flat GitHub-native canvas (#FFFFFF / #0D1117), hairline rules,
  generous whitespace, zero nested cards, zero pill badges, zero neon gradients.
- Native Apple SF Pro variable typography (Bold / Semibold / Medium / Regular).
- Brand-anchored palette matching docs/logo-{light,dark}.png:
  Light: deep ink (#0F1419) + Inferrax cobalt (#1D5BFF) + neutral slates.
  Dark:  crisp white (#F0F6FC) + Inferrax cyan (#1CCBFF) + neutral slates.
- 2x internal supersampling downscaled via LANCZOS for vector-grade lines & markers.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

from PIL import Image, ImageDraw, ImageFont

OUT = Path(__file__).resolve().parent
SF_PRO = "/System/Library/Fonts/SFNS.ttf"
SF_MONO = "/System/Library/Fonts/SFNSMono.ttf"

# Internal supersampling factor (render at 2x of the already-2x target -> 4x pixel density, then LANCZOS)
SS = 2


@dataclass(frozen=True)
class Theme:
    name: str
    bg: tuple[int, int, int]
    ink: tuple[int, int, int]
    sub: tuple[int, int, int]
    muted: tuple[int, int, int]
    rule: tuple[int, int, int]
    rule_strong: tuple[int, int, int]
    track: tuple[int, int, int]
    band: tuple[int, int, int]
    accent: tuple[int, int, int]       # Inferrax primary (cobalt / cyan)
    accent_2: tuple[int, int, int]     # Inferrax secondary (lighter cobalt / deep cyan)
    accent_soft: tuple[int, int, int]  # Subtle tint for highlight row/fill
    comp_1: tuple[int, int, int]       # Primary competitor (charcoal / silver)
    comp_2: tuple[int, int, int]       # Secondary competitor (mid slate)
    comp_3: tuple[int, int, int]       # Tertiary competitor (light slate)
    alert: tuple[int, int, int]        # Sparse alert (refusal / swap callout only)


def rgb(h: str) -> tuple[int, int, int]:
    h = h.lstrip("#")
    return (int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16))


LIGHT = Theme(
    name="light",
    bg=rgb("#FFFFFF"),
    ink=rgb("#0F1419"),
    sub=rgb("#4B5563"),
    muted=rgb("#7C8696"),
    rule=rgb("#E5E9F0"),
    rule_strong=rgb("#0F1419"),
    track=rgb("#F1F4F8"),
    band=rgb("#F8FAFC"),
    accent=rgb("#1D5BFF"),
    accent_2=rgb("#6B9AFF"),
    accent_soft=rgb("#EEF3FF"),
    comp_1=rgb("#1F2937"),
    comp_2=rgb("#738092"),
    comp_3=rgb("#AAB4C2"),
    alert=rgb("#C0392B"),
)

DARK = Theme(
    name="dark",
    bg=rgb("#0D1117"),
    ink=rgb("#F0F6FC"),
    sub=rgb("#9AA4B2"),
    muted=rgb("#6E7887"),
    rule=rgb("#21262D"),
    rule_strong=rgb("#E6EDF3"),
    track=rgb("#161B22"),
    band=rgb("#131820"),
    accent=rgb("#1CCBFF"),
    accent_2=rgb("#0E88B8"),
    accent_soft=rgb("#0E2230"),
    comp_1=rgb("#C9D1D9"),
    comp_2=rgb("#768390"),
    comp_3=rgb("#484F58"),
    alert=rgb("#F05E54"),
)

_FONT_CACHE: dict[tuple[str, int, str], ImageFont.FreeTypeFont] = {}


def font(size: float, weight: str = "Regular", mono: bool = False) -> ImageFont.FreeTypeFont:
    px = max(8, int(round(size * SS)))
    path = SF_MONO if mono else SF_PRO
    key = (path, px, weight)
    f = _FONT_CACHE.get(key)
    if f is None:
        f = ImageFont.truetype(path, px)
        try:
            f.set_variation_by_name(weight)
        except Exception:
            pass
        _FONT_CACHE[key] = f
    return f


class Canvas:
    """High-DPI supersampled drawing surface with crisp layout helpers."""

    def __init__(self, width: int, height: int, theme: Theme):
        self.w = width
        self.h = height
        self.t = theme
        self.img = Image.new("RGB", (width * SS, height * SS), theme.bg)
        self.d = ImageDraw.Draw(self.img)

    def s(self, v: float) -> float:
        return v * SS

    def tw(self, text: str, f: ImageFont.FreeTypeFont) -> float:
        bb = self.d.textbbox((0, 0), text, font=f)
        return (bb[2] - bb[0]) / SS

    def th(self, text: str, f: ImageFont.FreeTypeFont) -> float:
        bb = self.d.textbbox((0, 0), text, font=f)
        return (bb[3] - bb[1]) / SS

    def text(
        self,
        x: float,
        y: float,
        s: str,
        size: float,
        weight: str = "Regular",
        color: tuple[int, int, int] | None = None,
        align: str = "left",
        valign: str = "top",
        mono: bool = False,
    ) -> float:
        f = font(size, weight, mono=mono)
        c = color if color is not None else self.t.ink
        anchor_h = {"left": "l", "center": "m", "right": "r"}[align]
        anchor_v = {"top": "a", "middle": "m", "bottom": "d", "baseline": "s"}[valign]
        self.d.text((self.s(x), self.s(y)), s, font=f, fill=c, anchor=anchor_h + anchor_v)
        return self.tw(s, f)

    def hline(
        self,
        x0: float,
        x1: float,
        y: float,
        color: tuple[int, int, int] | None = None,
        width: float = 1.0,
        dashed: bool = False,
    ) -> None:
        c = color if color is not None else self.t.rule
        pw = max(1, int(round(width * SS)))
        if not dashed:
            self.d.line([(self.s(x0), self.s(y)), (self.s(x1), self.s(y))], fill=c, width=pw)
        else:
            step = 10.0
            dash = 5.0
            x = x0
            while x < x1:
                xe = min(x + dash, x1)
                self.d.line([(self.s(x), self.s(y)), (self.s(xe), self.s(y))], fill=c, width=pw)
                x += step

    def vline(
        self,
        x: float,
        y0: float,
        y1: float,
        color: tuple[int, int, int] | None = None,
        width: float = 1.0,
        dashed: bool = False,
    ) -> None:
        c = color if color is not None else self.t.rule
        pw = max(1, int(round(width * SS)))
        if not dashed:
            self.d.line([(self.s(x), self.s(y0)), (self.s(x), self.s(y1))], fill=c, width=pw)
        else:
            step = 10.0
            dash = 5.0
            y = y0
            while y < y1:
                ye = min(y + dash, y1)
                self.d.line([(self.s(x), self.s(y)), (self.s(x), self.s(ye))], fill=c, width=pw)
                y += step

    def rect(
        self,
        x0: float,
        y0: float,
        x1: float,
        y1: float,
        fill: tuple[int, int, int] | None = None,
        outline: tuple[int, int, int] | None = None,
        width: float = 1.0,
        radius: float = 0.0,
    ) -> None:
        if x1 <= x0 or y1 <= y0:
            return
        box = [self.s(x0), self.s(y0), self.s(x1), self.s(y1)]
        pw = max(1, int(round(width * SS)))
        if radius > 0:
            self.d.rounded_rectangle(box, radius=self.s(radius), fill=fill, outline=outline, width=pw if outline else 0)
        else:
            self.d.rectangle(box, fill=fill, outline=outline, width=pw if outline else 0)

    def line(
        self,
        pts: Sequence[tuple[float, float]],
        color: tuple[int, int, int],
        width: float = 2.5,
        dashed: bool = False,
    ) -> None:
        if len(pts) < 2:
            return
        pw = max(1, int(round(width * SS)))
        if not dashed:
            spts = [(self.s(x), self.s(y)) for x, y in pts]
            self.d.line(spts, fill=color, width=pw, joint="curve")
        else:
            for (x0, y0), (x1, y1) in zip(pts[:-1], pts[1:]):
                dist = math.hypot(x1 - x0, y1 - y0)
                if dist < 1e-3:
                    continue
                ux, uy = (x1 - x0) / dist, (y1 - y0) / dist
                pos = 0.0
                while pos < dist:
                    e = min(pos + 7.0, dist)
                    self.d.line(
                        [(self.s(x0 + ux * pos), self.s(y0 + uy * pos)),
                         (self.s(x0 + ux * e), self.s(y0 + uy * e))],
                        fill=color,
                        width=pw,
                    )
                    pos += 13.0

    def dot(
        self,
        x: float,
        y: float,
        r: float,
        fill: tuple[int, int, int],
        ring: tuple[int, int, int] | None = None,
        ring_w: float = 2.0,
    ) -> None:
        if ring is not None:
            rr = r + ring_w
            self.d.ellipse(
                [self.s(x - rr), self.s(y - rr), self.s(x + rr), self.s(y + rr)],
                fill=ring,
            )
        self.d.ellipse(
            [self.s(x - r), self.s(y - r), self.s(x + r), self.s(y + r)],
            fill=fill,
        )

    def header(self, title: str, subtitle: str, right_meta: str = "Apple M5 Max · 64 GB · Metal 4.1") -> float:
        pad = 56
        # Small crisp brand mark bar on left of title
        self.rect(pad, 44, pad + 6, 76, fill=self.t.accent)
        self.text(pad + 18, 42, title, 30, weight="Bold", color=self.t.ink)
        self.text(self.w - pad, 52, right_meta, 16, weight="Medium", color=self.t.sub, align="right")
        self.text(pad + 18, 80, subtitle, 15.5, weight="Regular", color=self.t.sub)
        self.hline(pad, self.w - pad, 114, color=self.t.rule_strong, width=2.0)
        return 134.0

    def footer(self, lines: Sequence[str]) -> None:
        pad = 56
        y = self.h - 24 - len(lines) * 20
        self.hline(pad, self.w - pad, y - 14, color=self.t.rule, width=1.0)
        for i, ln in enumerate(lines):
            self.text(pad, y + i * 20, ln, 13, weight="Regular", color=self.t.muted)

    def legend(self, x: float, y: float, items: Sequence[tuple[str, tuple[int, int, int], bool]]) -> None:
        """Horizontal minimalist legend: (label, color, is_dashed)."""
        cx = x
        for label, col, dashed in items:
            if dashed:
                self.hline(cx, cx + 22, y + 9, color=col, width=2.5, dashed=True)
            else:
                self.rect(cx, y + 4, cx + 18, y + 14, fill=col, radius=1.5)
            cx += 26
            w = self.text(cx, y, label, 14.5, weight="Medium", color=self.t.sub)
            cx += w + 26

    def save(self, filename: str) -> None:
        out = self.img.resize((self.w, self.h), Image.Resampling.LANCZOS)
        path = OUT / filename
        out.save(path, format="PNG", optimize=True)


# ---------------------------------------------------------------------------
# 1. Overview Scorecard (Hero chart for README)
# ---------------------------------------------------------------------------
def render_overview(t: Theme) -> None:
    w, h = 1520, 870
    c = Canvas(w, h, t)
    pad = 56
    y = c.header(
        "Inferrax — Apple Silicon Inference Overview",
        "Native Rust + Metal 4.1 NAX · greedy decoding · 0 B macOS swap across every Inferrax run",
    )

    # Column anchors
    col_model = pad
    col_bar0 = 370
    col_bar1 = 860
    col_val = 1090
    col_sec = 1290
    col_mem = w - pad

    # Column headers
    c.text(col_model, y, "MODEL & WORKLOAD", 12.5, weight="Semibold", color=t.muted)
    c.text(col_bar0, y, "THROUGHPUT COMPARISON", 12.5, weight="Semibold", color=t.muted)
    c.text(col_val, y, "DECODE", 12.5, weight="Semibold", color=t.muted, align="right")
    c.text(col_sec, y, "PREFILL / TTFT", 12.5, weight="Semibold", color=t.muted, align="right")
    c.text(col_mem, y, "PEAK RAM", 12.5, weight="Semibold", color=t.muted, align="right")
    y += 28
    c.hline(pad, w - pad, y, color=t.rule, width=1.2)
    y += 16

    # (model_title, model_sub, bars: [(label, val, max_val, is_inferrax)], primary_str, sec_str, mem_str, note_alert)
    rows = [
        (
            "Qwen4-35B-A3B",
            "4-bit MoE · 128 tok · INT8 KV + DFlash2",
            [
                ("Inferrax", 320.6, 330.0, True),
                ("LM Studio", 258.4, 330.0, False),
                ("Apple MLX", 81.5, 330.0, False),
            ],
            "320.6 tok/s",
            "4,918 pp · 0.22s boot",
            "12.5–19.0 GiB",
            None,
        ),
        (
            "Inkling-2-Mini",
            "48-visit looped MoE · DFlash2 tree",
            [
                ("Inferrax", 207.0, 220.0, True),
                ("LM Studio", 57.8, 220.0, False),
                ("Apple MLX", 43.5, 220.0, False),
            ],
            "207.0 tok/s",
            "1.26s @ 4K · 5.27s @ 16K",
            "17.0–19.0 GiB",
            None,
        ),
        (
            "Mistral 5 95B-A7B",
            "46.6 GiB MoE · MXFP4 + MTP (bounded SLRU)",
            [
                ("Inferrax (28G cap)", 160.1, 170.0, True),
                ("Inferrax (19G cap)", 91.1, 170.0, True),
                ("Apple MLX (full)", 58.8, 170.0, False),
            ],
            "91–160 tok/s",
            "1,585 pp @ 56K",
            "23.2–25.0 GiB",
            "MLX: 42.6 GiB (+5.2G swap)",
        ),
        (
            "Muse Glimmer 1.5 30B",
            "4-bit dense · 131K context · DFlash2",
            [
                ("Inferrax 4K", 87.5, 95.0, True),
                ("Inferrax 131K", 68.7, 95.0, True),
                ("MLX 0.32.5 131K", 39.6, 95.0, False),
            ],
            "68.7–87.5 tok/s",
            "1,188 pp @ 4K · 745 @ 131K",
            "15.1–24.4 GiB",
            None,
        ),
        (
            "DeepSeek-V4.1 763B",
            "1.4-bit (all 384 experts) · SSD Engram + DSpark",
            [
                ("Inferrax bench", 36.7, 42.0, True),
                ("Inferrax serve", 29.8, 42.0, True),
                ("Inferrax 3-bit", 10.6, 42.0, False),
            ],
            "29.8–36.7 tok/s",
            "460 pp @ 32K",
            "~33–39 GiB",
            "763B in 64 GiB · 0 B swap",
        ),
    ]

    row_h = 114
    for idx, (m_title, m_sub, bars, v_dec, v_pp, v_mem, extra_note) in enumerate(rows):
        if idx > 0:
            c.hline(pad, w - pad, y - 8, color=t.rule, width=1.0)

        # Left label
        c.text(col_model, y + 8, m_title, 19, weight="Bold", color=t.ink)
        c.text(col_model, y + 36, m_sub, 13.5, weight="Regular", color=t.sub)
        if extra_note:
            c.text(col_model, y + 58, extra_note, 12.5, weight="Medium", color=t.muted)

        # Stacked clean mini comparison bars
        by = y + 8
        bar_h = 17
        gap = 9
        for bi, (blabel, bval, bmax, is_inf) in enumerate(bars):
            bar_end = col_bar1 - 155
            bw = max(6.0, (bval / bmax) * (bar_end - col_bar0))
            fill = (t.accent if bi == 0 else t.accent_2) if is_inf else (t.comp_1 if bi == 1 else t.comp_2)
            # Track
            c.rect(col_bar0, by, bar_end, by + bar_h, fill=t.track)
            # Bar
            c.rect(col_bar0, by, col_bar0 + bw, by + bar_h, fill=fill)
            # Direct value + tiny label on right of track
            val_col = t.accent if (is_inf and bi == 0) else (t.ink if is_inf else t.sub)
            c.text(
                bar_end + 12,
                by + 1,
                f"{bval:.1f}  {blabel}",
                12.5,
                weight="Semibold" if (is_inf and bi == 0) else "Regular",
                color=val_col,
            )
            by += bar_h + gap

        # Right-hand numeric scorecard columns
        c.text(col_val, y + 18, v_dec, 20, weight="Bold", color=t.accent, align="right")
        c.text(col_sec, y + 22, v_pp, 14.5, weight="Medium", color=t.ink, align="right")
        c.text(col_mem, y + 22, v_mem, 15, weight="Semibold", color=t.ink, align="right")

        y += row_h

    c.footer([
        "All numbers measured on Apple M5 Max (40-core GPU, 64 GiB unified memory, macOS 27.3, Metal 4.1), release builds, greedy decoding.",
        "Peak memory is macOS Mach phys_footprint. Every Inferrax run recorded 0 B macOS swap growth. Full sweeps and KLD tables in BENCHMARKS.md.",
    ])
    c.save(f"bench-overview-{t.name}.png")


# ---------------------------------------------------------------------------
# 2. Persistent Zero-RAM SSD Prefix KV Cache (Cross-Restart TTFT)
# ---------------------------------------------------------------------------
def render_ssd_cache(t: Theme) -> None:
    w, h = 1520, 740
    c = Canvas(w, h, t)
    pad = 56
    y = c.header(
        "Persistent SSD Prefix Cache — Cross-Restart TTFT",
        "Zero-RAM lazy-loaded IRXKV001 cache (--prefix-cache-entries 0) · kill server, restart fresh, 100% bit-exact greedy parity",
    )

    c.legend(pad, y, [
        ("Inferrax SSD-Restored TTFT (fresh process)", t.accent, False),
        ("Cold Prefill TTFT (no cache)", t.comp_2, False),
    ])
    y += 40

    col_model = pad
    col_bar0 = 420
    col_bar1 = 1040
    col_cold = 1165
    col_hit = 1280
    col_mult = 1385
    col_stat = w - pad

    c.text(col_model, y, "MODEL & RESTORED PREFIX", 12.5, weight="Semibold", color=t.muted)
    c.text(col_bar0, y, "TIME TO FIRST TOKEN (SECONDS · LOWER IS BETTER)", 12.5, weight="Semibold", color=t.muted)
    c.text(col_cold, y, "COLD", 12.5, weight="Semibold", color=t.muted, align="right")
    c.text(col_hit, y, "SSD HIT", 12.5, weight="Semibold", color=t.muted, align="right")
    c.text(col_mult, y, "SPEEDUP", 12.5, weight="Semibold", color=t.muted, align="right")
    c.text(col_stat, y, "PARITY", 12.5, weight="Semibold", color=t.muted, align="right")
    y += 26
    c.hline(pad, w - pad, y, color=t.rule, width=1.2)
    y += 16

    rows = [
        ("DeepSeek-V4.1 763B (1.4-bit)", "25,308 / 25,330 tok · 105.5 MiB read", 71.97, 3.72, "19.3×"),
        ("Muse Glimmer 1.5 30B", "24,296 / 24,344 tok · 464.5 MiB read", 29.84, 0.65, "45.6×"),
        ("DeepSeek-V4.1 763B (1.4-bit)", "6,245 / 6,300 tok · 105.4 MiB read", 15.63, 1.60, "9.8×"),
        ("Muse Glimmer 1.5 30B", "5,883 / 5,900 tok · 253.1 MiB read", 6.99, 0.43, "16.2×"),
        ("Qwen4-35B-A3B (cross-session)", "6,979 / 7,000 tok · system prompt", 4.54, 1.05, "4.3×"),
        ("Inkling-2-Mini (48-visit)", "6,787 / 6,800 tok · 844 MiB read", 4.33, 1.41, "3.1×"),
    ]

    max_s = 74.0
    row_h = 74
    for idx, (name, sub, cold_s, hit_s, mult) in enumerate(rows):
        if idx > 0:
            c.hline(pad, w - pad, y - 8, color=t.rule, width=1.0)
        c.text(col_model, y + 4, name, 17, weight="Bold", color=t.ink)
        c.text(col_model, y + 30, sub, 13, weight="Regular", color=t.sub)

        # Paired horizontal bars (cold top muted, SSD hit bottom accent)
        bar_span = col_bar1 - col_bar0
        w_cold = max(8.0, (cold_s / max_s) * bar_span)
        w_hit = max(5.0, (hit_s / max_s) * bar_span)

        c.rect(col_bar0, y + 6, col_bar1, y + 23, fill=t.track)
        c.rect(col_bar0, y + 6, col_bar0 + w_cold, y + 23, fill=t.comp_2)

        c.rect(col_bar0, y + 29, col_bar1, y + 46, fill=t.track)
        c.rect(col_bar0, y + 29, col_bar0 + w_hit, y + 46, fill=t.accent)

        c.text(col_cold, y + 16, f"{cold_s:.2f}s", 15, weight="Medium", color=t.sub, align="right")
        c.text(col_hit, y + 16, f"{hit_s:.2f}s", 16.5, weight="Bold", color=t.accent, align="right")
        c.text(col_mult, y + 16, mult, 17, weight="Bold", color=t.ink, align="right")
        c.text(col_stat, y + 18, "Exact", 13.5, weight="Semibold", color=t.sub, align="right")

        y += row_h

    c.footer([
        "Protocol: Server #1 prefills and exits cleanly; Server #2 boots cold (disk_bytes_read = 0, ram_entries = 0) and lazily loads matching prefix from SSD.",
        "Every file is CRC32C-verified, 0o600, atomically written with a hard LRU disk cap (default 32 GiB). Corrupt files unlink and fall back transparently; 0 B swap.",
    ])
    c.save(f"bench-ssd-cache-{t.name}.png")


# ---------------------------------------------------------------------------
# 3. DeepSeek-V4.1 763B (1.4-bit & 3-bit on 64 GiB Mac, 0 B Swap)
# ---------------------------------------------------------------------------
def render_deepseek(t: Theme) -> None:
    w, h = 1520, 700
    c = Canvas(w, h, t)
    pad = 56
    y = c.header(
        "DeepSeek-V4.1 (763B, 384 Experts) on 64 GiB Apple Silicon",
        "Bounded SLRU expert residency + SSD-streamed Engram + single-pass Metal 4.1 NAX prefill · 0 B macOS swap",
    )

    mid = w // 2 + 10
    # Left panel: Decode (TG)
    lx0, lx1 = pad, mid - 46
    c.text(lx0, y, "DECODE THROUGHPUT (TOK/S · HIGHER IS BETTER)", 13.5, weight="Bold", color=t.ink)
    c.text(lx0, y + 22, "DSpark MTP adaptive horizon + resident draft experts · 64/64 bit-exact parity", 13.5, weight="Regular", color=t.sub)

    dec_rows = [
        ("1.4-bit · INT8 KV", "bench-decode · 256 tok", 36.68, True, False),
        ("1.4-bit · FP16 KV", "bench-decode · 256 tok", 35.37, True, False),
        ("1.4-bit · live serve (warm)", "FP16 KV · 28.8G dyn cap", 29.80, True, True),
        ("1.4-bit · live serve (cold)", "FP16 KV · 0 B swap", 24.94, True, True),
        ("1.4-bit · 4K / 32K post-PP", "Needle pass · 0 B swap", 13.96, False, False),
        ("3-bit · warm adaptive", "355 GiB ckpt · 29G cap", 10.56, False, False),
        ("3-bit · cold adaptive", "355 GiB ckpt · 0 B swap", 8.21, False, False),
    ]
    by = y + 60
    bar_x0 = lx0 + 235
    bar_x1 = lx1 - 96
    max_tg = 40.0
    for label, sub, val, is_primary, is_sec in dec_rows:
        c.text(lx0, by + 2, label, 15, weight="Semibold" if is_primary else "Regular", color=t.ink if is_primary else t.sub)
        c.text(lx0, by + 22, sub, 12, weight="Regular", color=t.muted)
        bw = max(6.0, (val / max_tg) * (bar_x1 - bar_x0))
        fill = (t.accent_2 if is_sec else t.accent) if is_primary else t.comp_2
        c.rect(bar_x0, by + 6, bar_x1, by + 26, fill=t.track)
        c.rect(bar_x0, by + 6, bar_x0 + bw, by + 26, fill=fill)
        c.text(
            lx1,
            by + 7,
            f"{val:.1f} tok/s",
            15,
            weight="Bold" if is_primary else "Medium",
            color=t.accent if (is_primary and not is_sec) else (t.ink if is_primary else t.sub),
            align="right",
        )
        by += 58

    # Subtle vertical separator
    c.vline(mid - 16, y, h - 102, color=t.rule, width=1.0)

    # Right panel: Long-Context Needle Prefill (PP)
    rx0, rx1 = mid + 18, w - pad
    c.text(rx0, y, "LONG-CONTEXT PREFILL (TOK/S · SINGLE-PASS NAX)", 13.5, weight="Bold", color=t.ink)
    c.text(rx0, y + 22, "Needle-in-a-Haystack at 35% depth · 100% recall · 0 B swap", 13.5, weight="Regular", color=t.sub)

    c.legend(rx0, y + 54, [
        ("3-bit single-pass NAX", t.accent, False),
        ("1.4-bit single-pass NAX", t.accent_2, False),
        ("3-bit prior multi-pass", t.comp_2, True),
    ])

    px0, px1 = rx0 + 48, rx1 - 24
    py0, py1 = y + 96, h - 146
    ymax = 560.0
    xs_lbl = ["4K", "16K", "32K"]
    xs_pos = [px0 + i * (px1 - px0) / (len(xs_lbl) - 1) for i in range(len(xs_lbl))]

    for tick in [0, 150, 300, 450, 560]:
        ty = py1 - (tick / ymax) * (py1 - py0)
        c.hline(px0, px1, ty, color=t.rule, width=1.0)
        if tick < 560:
            c.text(px0 - 10, ty, f"{tick}", 12.5, color=t.muted, align="right", valign="middle")

    for lx, lbl in zip(xs_pos, xs_lbl):
        c.text(lx, py1 + 12, lbl, 13.5, weight="Medium", color=t.sub, align="center")

    def plot_series(vals: Sequence[float], col: tuple[int, int, int], dashed: bool, dy_offsets: Sequence[float], bold: bool):
        pts = [(xs_pos[i], py1 - (vals[i] / ymax) * (py1 - py0)) for i in range(len(vals))]
        c.line(pts, col, width=3.0 if not dashed else 2.2, dashed=dashed)
        for i, (px, py) in enumerate(pts):
            c.dot(px, py, 4.5 if not dashed else 3.5, col, ring=t.bg, ring_w=2.0)
            align = "left" if i == 0 else ("right" if i == len(pts) - 1 else "center")
            dx = 8 if i == 0 else (-8 if i == len(pts) - 1 else 0)
            c.text(px + dx, py + dy_offsets[i], f"{vals[i]:.0f}", 13.5, weight="Bold" if bold else "Medium", color=col, align=align)

    plot_series([230.3, 447.9, 502.7], t.accent, False, [12, -28, -28], True)
    plot_series([351.5, 361.5, 459.9], t.accent_2, False, [-28, 12, 14], True)
    plot_series([56.5, 73.2, 74.6], t.comp_2, True, [-24, -24, -24], False)

    # Compact verified note under chart
    c.text(rx0, py1 + 42, "32K single-pass peak RAM: 18.5 GiB (3-bit) · 12g tight-cap 2.3K: 144 tok/s in 16.7 GiB", 12.5, color=t.muted)

    c.footer([
        "1.4-bit JANGHT backbone: 94.6 GiB (83.7 GiB routed experts + 2.6 GiB resident DSpark MTP) + 189.1 GiB SSD-streamed FP8 Engram tables.",
        "64/64 bit-exact greedy parity across Metal 4.1 L0 / adaptive and Metal 3.2; 256/256 identical FP16 vs INT8 KV.",
    ])
    c.save(f"bench-deepseek-{t.name}.png")


# ---------------------------------------------------------------------------
# 4. Muse Glimmer 1.5 30B (30 tok -> 131K Prefill & Decode)
# ---------------------------------------------------------------------------
def render_muse(t: Theme) -> None:
    w, h = 1520, 680
    c = Canvas(w, h, t)
    pad = 56
    y = c.header(
        "Muse Glimmer 1.5 30B — 30 Tokens to 131K Context",
        "4-bit dense MLX checkpoint + DFlash2 (block_size=16) · 0.00001 decode KLD · 100% bit-exact Plain == DFlash2 · 0 B swap",
    )

    c.legend(pad, y, [
        ("Inferrax + DFlash2 (FP16 KV)", t.accent, False),
        ("Inferrax Plain (FP16 KV)", t.accent_2, False),
        ("Apple MLX 0.32.5 NAX + DFlash2", t.comp_1, True),
        ("Apple MLX 0.32.5 NAX Plain", t.comp_3, True),
    ])
    y += 42

    ctxs = ["30", "4K", "16K", "32K", "65K", "131K"]
    mid = w // 2

    # Helper for clean editorial line panel
    def draw_panel(x0: float, x1: float, title: str, unit: str, ymax: float, yticks: list[int], series: list[tuple[list[float], tuple[int, int, int], bool, list[float], bool]]):
        c.text(x0, y, title, 14, weight="Bold", color=t.ink)
        c.text(x1, y, unit, 13, weight="Medium", color=t.muted, align="right")
        px0, px1 = x0 + 52, x1 - 14
        py0, py1 = y + 36, h - 122
        xs = [px0 + i * (px1 - px0) / (len(ctxs) - 1) for i in range(len(ctxs))]

        for tk in yticks:
            ty = py1 - (tk / ymax) * (py1 - py0)
            c.hline(px0, px1, ty, color=t.rule, width=1.0)
            lbl = f"{tk/1000:.1f}k" if tk >= 1000 else f"{tk}"
            c.text(px0 - 10, ty, lbl, 12.5, color=t.muted, align="right", valign="middle")

        for lx, cl in zip(xs, ctxs):
            c.text(lx, py1 + 12, cl, 13, weight="Medium", color=t.sub, align="center")

        for vals, col, dashed, dys, bold in series:
            pts = [(xs[i], py1 - (vals[i] / ymax) * (py1 - py0)) for i in range(len(vals))]
            c.line(pts, col, width=3.0 if not dashed else 2.2, dashed=dashed)
            for i, (px, py) in enumerate(pts):
                c.dot(px, py, 4.2 if not dashed else 3.2, col, ring=t.bg, ring_w=1.8)
                dy = dys[i]
                if dy is not None:
                    if i == 0:
                        al, dx = ("right", -8) if ymax > 200 and vals[i] > 350 else ("left", 6)
                    elif i == len(pts) - 1:
                        al, dx = "right", -6
                    else:
                        al, dx = "center", 0
                    txt = f"{vals[i]:,.0f}" if ymax > 200 else f"{vals[i]:.1f}"
                    c.text(px + dx, py + dy, txt, 12.5, weight="Bold" if bold else "Regular", color=col, align=al)

    draw_panel(
        pad,
        mid - 32,
        "PREFILL THROUGHPUT",
        "tokens / sec (higher is better)",
        1300.0,
        [0, 300, 600, 900, 1200],
        [
            ([371.1, 1187.8, 1109.4, 1018.0, 897.5, 770.2], t.accent_2, False, [-16, -24, -24, -24, -24, -24], True),
            ([323.5, 1149.3, 1105.5, 972.9, 875.4, 745.3], t.accent, False, [None, None, None, None, None, 10], True),
            ([299.6, 781.9, 723.6, 646.8, 692.0, 628.4], t.comp_1, True, [None, 12, 12, -22, -22, 12], False),
            ([230.5, 915.5, 758.0, 618.8, 591.8, 586.3], t.comp_3, True, [12, None, None, None, None, None], False),
        ],
    )

    c.vline(mid, y, h - 102, color=t.rule, width=1.0)

    draw_panel(
        mid + 32,
        w - pad,
        "DECODE THROUGHPUT",
        "tokens / sec (higher is better)",
        100.0,
        [0, 25, 50, 75, 100],
        [
            ([85.9, 87.5, 87.2, 79.2, 78.0, 68.7], t.accent, False, [-24, -24, -24, -24, -24, -24], True),
            ([65.0, 74.4, 58.3, 49.6, 50.6, 39.6], t.comp_1, True, [10, 10, 10, 10, 10, 10], False),
            ([32.1, 30.8, 30.3, 29.7, 28.3, 26.7], t.accent_2, False, [-22, None, None, None, None, -22], True),
            ([28.8, 27.9, 29.5, 25.1, 25.0, 19.7], t.comp_3, True, [10, None, None, None, None, 10], False),
        ],
    )

    c.footer([
        "Inferrax DFlash2 beats MLX 0.32.5 NAX + DFlash2 at every context from 30 tok to 131K: +19% to +53% faster prefill, +18% to +73% faster decode (+73% at 131K).",
        "INT8 KV peaks at 17.3 GiB at 131K (-2.9 GiB vs baseline), 0.00016 decode KLD, 100% needle recall across 4K-131K. Cold boot: 1.68s plain / 4.0s warm DF2.",
    ])
    c.save(f"bench-muse-{t.name}.png")


# ---------------------------------------------------------------------------
# 5. Qwen4-35B-A3B Full Sweep (Short, 4K->113K Prefill & Decode, Memory)
# ---------------------------------------------------------------------------
def render_qwen4(t: Theme) -> None:
    w, h = 1520, 880
    c = Canvas(w, h, t)
    pad = 56
    y = c.header(
        "Qwen4-35B-A3B — Short Decode & 4K–113K Long-Context Scaling",
        "4-bit MoE (3B active) · greedy decoding · prefix cache disabled for 4K–113K sweeps · 0 B macOS swap on Inferrax",
    )

    # Top half: Short decode horizontal bars (full width, ultra clean)
    c.text(pad, y, "SHORT-PROMPT CODING DECODE (128 TOKENS)", 13.5, weight="Bold", color=t.ink)
    c.text(w - pad, y, "BOOT · PEAK RAM", 12.5, weight="Semibold", color=t.muted, align="right")
    y += 28

    short_rows = [
        ("Inferrax + DFlash2 (INT8 KV)", 320.6, "0.22s · 19.0 GiB", t.accent, True),
        ("Inferrax + DFlash2 (FP16 KV)", 288.0, "0.22s · 13.0 GiB", t.accent_2, True),
        ("LM Studio (Splash 1.8 + DF2)", 258.4, "16.7–24.6s · 22.5 GiB", t.comp_1, False),
        ("Inferrax (ordinary, no draft)", 182.8, "0.22s · 11.0 GiB", t.accent_2, True),
        ("Apple MLX (0.32.5, full load)", 81.5, "~4.5s · 19.7 GiB", t.comp_2, False),
        ("mlx-rs (SSD PLE)", 77.1, "2.7s · 19.8 GiB", t.comp_3, False),
    ]
    bx0, bx1 = 365, 1140
    for name, val, meta, col, is_inf in short_rows:
        c.text(pad, y + 4, name, 15, weight="Semibold" if is_inf else "Regular", color=t.ink if is_inf else t.sub)
        bw = (val / 340.0) * (bx1 - bx0)
        c.rect(bx0, y + 4, bx1, y + 23, fill=t.track)
        c.rect(bx0, y + 4, bx0 + bw, y + 23, fill=col)
        c.text(bx1 + 18, y + 3, f"{val:.1f} tok/s", 15, weight="Bold" if is_inf else "Medium", color=col if col == t.accent else (t.ink if is_inf else t.sub))
        c.text(w - pad, y + 4, meta, 13.5, weight="Regular", color=t.muted, align="right")
        y += 35

    y += 18
    c.hline(pad, w - pad, y, color=t.rule, width=1.2)
    y += 22

    # Bottom half: 2 side-by-side line charts (Prefill 4K-113K | Decode 4K-113K)
    c.legend(pad, y, [
        ("Inferrax + DF2 (FP16 KV)", t.accent, False),
        ("Inferrax (INT8 KV)", t.accent_2, False),
        ("LM Studio Splash 1.8", t.comp_1, True),
        ("Apple MLX 0.32.5", t.comp_2, True),
        ("mlx-rs (stopped @ 15K: +6.6G swap)", t.alert, True),
    ])
    y += 38

    ctxs = ["3.7K", "15.2K", "30.5K", "61.3K", "113.2K"]
    mid = w // 2

    def draw_lc(x0: float, x1: float, title: str, unit: str, ymax: float, ticks: list[int], series):
        c.text(x0, y, title, 14, weight="Bold", color=t.ink)
        c.text(x1, y, unit, 12.5, weight="Medium", color=t.muted, align="right")
        px0, px1 = x0 + 52, x1 - 16
        py0, py1 = y + 32, h - 108
        xs = [px0 + i * (px1 - px0) / (len(ctxs) - 1) for i in range(len(ctxs))]
        for tk in ticks:
            ty = py1 - (tk / ymax) * (py1 - py0)
            c.hline(px0, px1, ty, color=t.rule, width=1.0)
            lbl = f"{tk/1000:.1f}k" if tk >= 1000 else f"{tk}"
            c.text(px0 - 10, ty, lbl, 12, color=t.muted, align="right", valign="middle")
        for lx, cl in zip(xs, ctxs):
            c.text(lx, py1 + 10, cl, 12.5, weight="Medium", color=t.sub, align="center")
        for vals, col, dashed, dys, bold in series:
            pts = [(xs[i], py1 - (vals[i] / ymax) * (py1 - py0)) for i in range(len(vals))]
            c.line(pts, col, width=2.8 if not dashed else 2.0, dashed=dashed)
            for i, (px, py) in enumerate(pts):
                c.dot(px, py, 4.0 if not dashed else 3.0, col, ring=t.bg, ring_w=1.8)
                dy = dys[i]
                if dy is not None:
                    if i == 0:
                        al, dx = "left", 8
                    elif i == len(pts) - 1:
                        al, dx = "right", -6
                    else:
                        al, dx = "center", 0
                    txt = f"{vals[i]:,.0f}"
                    c.text(px + dx, py + dy, txt, 12, weight="Bold" if bold else "Regular", color=col, align=al)

    draw_lc(
        pad,
        mid - 30,
        "PREFILL THROUGHPUT (4K–113K)",
        "tokens / sec",
        6200.0,
        [0, 1500, 3000, 4500, 6000],
        [
            ([3157, 3766, 3813, 5771, 5014], t.accent_2, False, [12, None, 12, -22, -22], True),
            ([4918, 4777, 4646, 4430, 4139], t.accent, False, [-22, -22, -22, -22, 12], True),
            ([4979, 4350, 4231, 3588, 3422], t.comp_1, True, [None, -19, None, 12, 12], False),
            ([1364, 1935, 1985, 1550], t.comp_2, True, [-20, -20, -20, -20], False),
            ([1128, 698], t.alert, True, [10, 10], False),
        ],
    )

    c.vline(mid, y, h - 92, color=t.rule, width=1.0)

    draw_lc(
        mid + 30,
        w - pad,
        "DECODE THROUGHPUT (4K–113K)",
        "tokens / sec",
        280.0,
        [0, 70, 140, 210, 280],
        [
            ([200.6, 185.9, 231.5, 192.8, 212.6], t.accent, False, [None, -22, -22, None, None], True),
            ([215.8, 161.5, 214.7, 175.6, 196.3], t.accent_2, False, [-22, 12, 12, 12, 12], True),
            ([262.0, 178.8, 223.5, 212.3, 237.6], t.comp_1, True, [-20, None, None, -20, -20], False),
            ([56.8, 44.6, 53.9, 20.1], t.comp_2, True, [-20, -20, -20, -20], False),
            ([51.4, 15.0], t.alert, True, [10, 10], False),
        ],
    )

    c.footer([
        "Inferrax INT8 KV ordinary prefill reaches 5,771 tok/s at 61K (10.6s TTFT) and 5,014 tok/s at 113K (22.6s TTFT); FP16 KV + DF2 peaks at 25.7 GiB at 113K.",
        "100% needle recall across 4K-113K; INT8 KV mean KLD = 0.020 (95.3% Top-1, 100% Top-5). mlx-rs spiked to 43.9 GiB (+6.6 GiB swap) at 15K.",
    ])
    c.save(f"bench-qwen4-{t.name}.png")


# ---------------------------------------------------------------------------
# 6. Qwen4 Bounded Expert Caps (4 GB / 8 GB) & 4x16K Concurrent Shared Prefix
# ---------------------------------------------------------------------------
def render_qwen4_caps(t: Theme) -> None:
    w, h = 1520, 560
    c = Canvas(w, h, t)
    pad = 56
    y = c.header(
        "Qwen4-35B-A3B — Tight Memory Caps & 4×16K Concurrent Burst",
        "Bounded SLRU expert slab caps (no draft head) and concurrent shared-prefix coalescing + GPU blit-clones",
    )

    mid = w // 2
    # Left: 4 GB and 8 GB bounded caps
    lx0, lx1 = pad, mid - 36
    c.text(lx0, y, "BOUNDED EXPERT CAPS (ORDINARY GREEDY, 0 B SWAP)", 13.5, weight="Bold", color=t.ink)
    c.text(lx0, y + 22, "2 rounds × 8 short 200-tok prompts + 9.8K prompt · INT8 KV", 13, color=t.sub)

    cy = y + 66
    cap_rows = [
        ("8 GB expert cap", "12.0–13.0 GiB peak", 49.1, "46.8–49.1 tok/s", "9.8K TTFT: 2.47s (3,981 pp)"),
        ("4 GB expert cap", "8.0–8.6 GiB peak", 32.1, "31.0–32.1 tok/s", "9.8K TTFT: 2.50s (3,928 pp)"),
    ]
    bx0, bx1 = lx0 + 180, lx1 - 150
    for lbl, mem, val, vstr, ppstr in cap_rows:
        c.text(lx0, cy, lbl, 16, weight="Bold", color=t.ink)
        c.text(lx0, cy + 22, mem, 13, color=t.sub)
        bw = (val / 56.0) * (bx1 - bx0)
        c.rect(bx0, cy + 4, bx1, cy + 26, fill=t.track)
        c.rect(bx0, cy + 4, bx0 + bw, cy + 26, fill=t.accent)
        c.text(lx1, cy + 4, vstr, 16, weight="Bold", color=t.accent, align="right")
        c.text(bx0, cy + 36, ppstr, 13, weight="Medium", color=t.sub)
        cy += 98

    c.vline(mid, y, h - 94, color=t.rule, width=1.0)

    # Right: 4x16K simultaneous burst
    rx0, rx1 = mid + 36, w - pad
    c.text(rx0, y, "4×16K SIMULTANEOUS SHARED-PREFIX BURST (--cc 4)", 13.5, weight="Bold", color=t.ink)
    c.text(rx0, y + 22, "4 concurrent ~15.2K requests, 64 out each · cold coalescing + GPU blit-clones", 13, color=t.sub)

    ry = y + 66
    burst_rows = [
        ("Warm wave (4/4 hits)", "0.31s mean TTFT · 25.4 GiB", 110.6, t.accent, True),
        ("Cold wave (coalesced)", "7.88s mean TTFT · 23.5 GiB", 22.7, t.accent_2, True),
        ("v0.1.0 baseline", "78.8s mean TTFT · 29.0 GiB", 7.0, t.comp_2, False),
    ]
    rbx0, rbx1 = rx0 + 215, rx1 - 135
    for lbl, sub, val, col, is_new in burst_rows:
        c.text(rx0, ry, lbl, 15, weight="Semibold" if is_new else "Regular", color=t.ink if is_new else t.sub)
        c.text(rx0, ry + 20, sub, 12.5, color=t.muted)
        bw = max(6.0, (val / 120.0) * (rbx1 - rbx0))
        c.rect(rbx0, ry + 4, rbx1, ry + 24, fill=t.track)
        c.rect(rbx0, ry + 4, rbx0 + bw, ry + 24, fill=col)
        c.text(rx1, ry + 4, f"{val:.1f} tok/s", 15.5, weight="Bold" if is_new else "Medium", color=col if col == t.accent else (t.ink if is_new else t.sub), align="right")
        ry += 68

    c.footer([
        "Warm 4×16K wave cuts mean TTFT 256× vs v0.1.0 (78.8s → 0.31s) and raises aggregate throughput 15.8× (7.0 → 110.6 tok/s), with 0 B macOS swap.",
    ])
    c.save(f"bench-qwen4-caps-{t.name}.png")


# ---------------------------------------------------------------------------
# 7. Inkling-2-Mini (Decode, TTFT, Memory)
# ---------------------------------------------------------------------------
def render_inkling2(t: Theme) -> None:
    w, h = 1520, 720
    c = Canvas(w, h, t)
    pad = 56
    y = c.header(
        "Inkling-2-Mini — Decode, Long-Context TTFT & Peak Memory",
        "17.3 GiB looped 48-visit MoE (NVFP4 + MXFP8) · 0.00235 KLD · 100% Top-1 · 30/30 bit-exact spec parity · 0 B swap",
    )

    c.legend(pad, y, [
        ("Inferrax + DFlash2 (FP16)", t.accent, False),
        ("Inferrax + DSpark (0.43s boot)", t.accent_2, False),
        ("Inferrax (ordinary)", t.comp_1, False),
        ("LM Studio", t.comp_2, False),
        ("Apple MLX (mlx_vlm)", t.comp_3, False),
    ])
    y += 42

    mid = w // 2 + 40
    # Left: Grouped Decode Bars (Short 128, 4K, 16K)
    lx0, lx1 = pad, mid - 36
    c.text(lx0, y, "DECODE THROUGHPUT (TOK/S · HIGHER IS BETTER)", 13.5, weight="Bold", color=t.ink)
    px0, px1 = lx0 + 46, lx1 - 10
    py0, py1 = y + 36, h - 122
    ymax = 230.0
    for tk in [0, 50, 100, 150, 200]:
        ty = py1 - (tk / ymax) * (py1 - py0)
        c.hline(px0, px1, ty, color=t.rule, width=1.0)
        c.text(px0 - 10, ty, str(tk), 12, color=t.muted, align="right", valign="middle")

    groups = [
        ("Short (128 tok)", [207.0, 144.7, 75.2, 57.8, 43.5]),
        ("4K Context", [168.4, 124.2, 73.2, 46.2, 40.6]),
        ("16K Context", [150.0, 118.4, 67.8, 52.1, 39.1]),
    ]
    gcols = [t.accent, t.accent_2, t.comp_1, t.comp_2, t.comp_3]
    gw = (px1 - px0) / len(groups)
    bw = 26
    bgap = 7
    for gi, (gname, vals) in enumerate(groups):
        gx_center = px0 + gw * (gi + 0.5)
        total_w = len(vals) * bw + (len(vals) - 1) * bgap
        sx = gx_center - total_w / 2
        for bi, val in enumerate(vals):
            x0 = sx + bi * (bw + bgap)
            bh = (val / ymax) * (py1 - py0)
            c.rect(x0, py1 - bh, x0 + bw, py1, fill=gcols[bi])
            c.text(
                x0 + bw / 2,
                py1 - bh - 18,
                f"{val:.0f}",
                12,
                weight="Bold" if bi == 0 else "Regular",
                color=t.accent if bi == 0 else t.sub,
                align="center",
            )
        c.text(gx_center, py1 + 12, gname, 13.5, weight="Medium", color=t.sub, align="center")

    c.vline(mid, y, h - 104, color=t.rule, width=1.0)

    # Right top: 16K TTFT horizontal bars
    rx0, rx1 = mid + 34, w - pad
    c.text(rx0, y, "16K CONTEXT TTFT (SECONDS · LOWER IS BETTER)", 13.5, weight="Bold", color=t.ink)
    ty = y + 36
    ttft_rows = [
        ("Inferrax (ord / DF2 / DSpark)", 5.27, "5.12–5.55s", t.accent, True),
        ("Apple MLX (mlx_vlm)", 11.51, "11.51s", t.comp_2, False),
        ("LM Studio", 21.16, "21.16s (4.0× slower)", t.comp_3, False),
    ]
    tb0, tb1 = rx0 + 225, rx1 - 140
    for lbl, val, s, col, is_inf in ttft_rows:
        c.text(rx0, ty + 3, lbl, 13.5, weight="Semibold" if is_inf else "Regular", color=t.ink if is_inf else t.sub)
        wbar = (val / 22.5) * (tb1 - tb0)
        c.rect(tb0, ty + 3, tb1, ty + 21, fill=t.track)
        c.rect(tb0, ty + 3, tb0 + wbar, ty + 21, fill=col)
        c.text(rx1, ty + 3, s, 13.5, weight="Bold" if is_inf else "Regular", color=t.accent if is_inf else t.sub, align="right")
        ty += 38

    ty += 22
    c.hline(rx0, rx1, ty, color=t.rule, width=1.0)
    ty += 22

    # Right bottom: Peak Memory at 16K + 8 GB cap
    c.text(rx0, ty, "PEAK MEMORY AT 16K CONTEXT (GiB · LOWER IS BETTER)", 13.5, weight="Bold", color=t.ink)
    ty += 36
    mem_rows = [
        ("Inferrax 8G cap (4K, fits 16G Mac)", 10.0, "10.0 GiB", t.accent_2, True),
        ("Inferrax + DFlash2 (INT8 KV)", 18.0, "18.0 GiB (2.6× less)", t.accent, True),
        ("Inferrax + DFlash2 (FP16 KV)", 19.0, "19.0 GiB", t.accent_2, True),
        ("LM Studio", 19.0, "19.0 GiB", t.comp_2, False),
        ("Apple MLX (mlx_vlm)", 46.0, "46.0 GiB", t.alert, False),
    ]
    for lbl, val, s, col, is_inf in mem_rows:
        c.text(rx0, ty + 3, lbl, 13.5, weight="Semibold" if is_inf else "Regular", color=t.ink if is_inf else t.sub)
        wbar = (val / 48.0) * (tb1 - tb0)
        c.rect(tb0, ty + 3, tb1, ty + 21, fill=t.track)
        c.rect(tb0, ty + 3, tb0 + wbar, ty + 21, fill=col)
        c.text(rx1, ty + 3, s, 13.5, weight="Bold" if is_inf else "Regular", color=col if col in (t.accent, t.alert) else t.sub, align="right")
        ty += 36

    c.footer([
        "Inferrax + DFlash2 reaches 207 tok/s short (4.76× MLX / 3.58× LM Studio) and 150 tok/s at 16K; native DSpark boots in 0.43s and hits 148 tok/s (512 tok).",
        "Cross-engine fidelity vs mlx_vlm (64 full-vocab 200,058-token steps): 0.00235 FP16 / 0.00548 INT8 KLD, 100.0% Top-1 on both.",
    ])
    c.save(f"bench-inkling2-{t.name}.png")


# ---------------------------------------------------------------------------
# 8. Mistral 5 95B-A7B (Bounded Residency + 4K->104K Long Context)
# ---------------------------------------------------------------------------
def render_mistral5(t: Theme) -> None:
    w, h = 1520, 740
    c = Canvas(w, h, t)
    pad = 56
    y = c.header(
        "Mistral 5 95B-A7B — Bounded Residency in 23 GiB & 104K Context",
        "46.55 GiB MoE (512 experts/layer, 10 active) · MXFP4 shared + SLRU GPU slabs + native MTP · 0 B swap",
    )

    mid = w // 2 + 20
    # Left: Memory vs Decode table-bars against 36 GiB Mac GPU ceiling
    lx0, lx1 = pad, mid - 34
    c.text(lx0, y, "PEAK PHYSICAL MEMORY VS 36 GiB MAC CEILING", 13.5, weight="Bold", color=t.ink)
    c.text(lx0, y + 22, "Fits 24–36 GiB Macs cleanly; full load overflows and swaps on 64 GiB", 13, color=t.sub)

    bx0, bx1 = lx0 + 215, lx1 - 155
    by = y + 66
    max_g = 50.0
    # 27 GiB M5 Pro 36G wired GPU ceiling dashed guide
    cap_x = bx0 + (27.0 / max_g) * (bx1 - bx0)
    c.vline(cap_x, by - 14, by + 5 * 62 + 12, color=t.alert, width=1.5, dashed=True)
    c.text(cap_x + 6, by - 16, "36G Mac wired cap (~27 GiB)", 12, weight="Semibold", color=t.alert)

    mem_rows = [
        ("Inferrax 28G warm", "160.1 tok/s · 0 B swap", 24.95, t.accent, True),
        ("Inferrax 19G (32–36G Mac)", "91.1 tok/s · 0 B swap", 23.19, t.accent, True),
        ("Inferrax 16G tight", "52.8 tok/s · 0 B swap", 20.32, t.accent_2, True),
        ("Inferrax 12G ultra", "25.5 tok/s · 0 B swap", 16.08, t.accent_2, True),
        ("Apple MLX (full load)", "58.8 tok/s · +5.2G swap", 42.62, t.comp_2, False),
        ("Checkpoint on disk", "LM Studio refused @ 55%", 46.55, t.comp_3, False),
    ]
    for lbl, sub, gb, col, is_inf in mem_rows:
        c.text(lx0, by + 2, lbl, 14.5, weight="Semibold" if is_inf else "Regular", color=t.ink if is_inf else t.sub)
        c.text(lx0, by + 22, sub, 12, color=t.muted)
        bw = (gb / max_g) * (bx1 - bx0)
        c.rect(bx0, by + 6, bx1, by + 26, fill=t.track)
        c.rect(bx0, by + 6, bx0 + bw, by + 26, fill=col)
        c.text(lx1, by + 7, f"{gb:.1f} GiB", 14.5, weight="Bold" if is_inf else "Medium", color=t.accent if col == t.accent else (t.ink if is_inf else t.sub), align="right")
        by += 62

    c.vline(mid, y, h - 100, color=t.rule, width=1.0)

    # Right: Long-Context 4K -> 104K Prefill (flat DSA sparse attention!)
    rx0, rx1 = mid + 34, w - pad
    c.text(rx0, y, "4K–104K PREFILL THROUGHPUT (19 GiB CAP, 0 B SWAP)", 13.5, weight="Bold", color=t.ink)
    c.text(rx0, y + 22, "DSA sparse indexer keeps prefill flat at 1,437–1,585 tok/s to 104K", 13, color=t.sub)

    px0, px1 = rx0 + 54, rx1 - 16
    py0, py1 = y + 70, y + 325
    ymax = 1800.0
    xs_lbl = ["3.5K", "13.9K", "27.9K", "56.1K", "103.6K"]
    xs = [px0 + i * (px1 - px0) / (len(xs_lbl) - 1) for i in range(len(xs_lbl))]
    for tk in [0, 600, 1200, 1800]:
        ty = py1 - (tk / ymax) * (py1 - py0)
        c.hline(px0, px1, ty, color=t.rule, width=1.0)
        c.text(px0 - 10, ty, f"{tk:,}", 12, color=t.muted, align="right", valign="middle")
    for lx, cl in zip(xs, xs_lbl):
        c.text(lx, py1 + 10, cl, 12.5, weight="Medium", color=t.sub, align="center")

    pp_vals = [1437.2, 1537.1, 1557.3, 1584.7, 1532.4]
    pts = [(xs[i], py1 - (pp_vals[i] / ymax) * (py1 - py0)) for i in range(len(pp_vals))]
    c.line(pts, t.accent, width=3.0)
    for i, (px, py) in enumerate(pts):
        c.dot(px, py, 4.2, t.accent, ring=t.bg, ring_w=2.0)
        al = "left" if i == 0 else ("right" if i == len(pts) - 1 else "center")
        dx = 6 if i == 0 else (-6 if i == len(pts) - 1 else 0)
        c.text(px + dx, py - 24, f"{pp_vals[i]:,.0f}", 12.5, weight="Bold", color=t.accent, align=al)

    # Compact decode & memory summary table below the right plot
    sy = py1 + 48
    c.hline(rx0, rx1, sy - 8, color=t.rule, width=1.0)
    c.text(rx0, sy, "19 GiB CAP LONG-CONTEXT SUMMARY", 12, weight="Semibold", color=t.muted)
    sy += 24
    cols_x = [rx0, rx0 + 135, rx0 + 280, rx0 + 425, rx1]
    headers = ["CONTEXT", "TTFT", "DECODE", "PEAK RAM", "SWAP"]
    for i, hd in enumerate(headers):
        c.text(cols_x[i], sy, hd, 11.5, weight="Semibold", color=t.muted, align="left" if i == 0 else "right")
    sy += 22
    for ctx_s, ttft_s, tg_s, ram_s in [
        ("3.5K", "2.41 s", "40.8 tok/s", "23.7 GiB"),
        ("27.9K", "17.94 s", "58.2 tok/s", "24.9 GiB"),
        ("103.6K", "67.61 s", "59.4 tok/s", "28.1 GiB"),
    ]:
        c.text(cols_x[0], sy, ctx_s, 13, weight="Medium", color=t.ink)
        c.text(cols_x[1], sy, ttft_s, 13, color=t.sub, align="right")
        c.text(cols_x[2], sy, tg_s, 13, weight="Semibold", color=t.accent, align="right")
        c.text(cols_x[3], sy, ram_s, 13, color=t.ink, align="right")
        c.text(cols_x[4], sy, "0 B", 13, color=t.sub, align="right")
        sy += 22

    c.footer([
        "23.19 GiB profile breakdown: 2.27 GiB MXFP4 shared + native MTP/routers, 19.00 GiB SLRU expert slab pool, 1.92 GiB FP16 KV/GDP/arenas.",
        "On the same 64 GiB M5 Max, Apple MLX full load peaked at 42.62 GiB (+5.20 GiB swap) and LM Studio refused to load at 55% (48.9 GB > 37.0 GB ceiling).",
    ])
    c.save(f"bench-mistral5-{t.name}.png")


# ---------------------------------------------------------------------------
# 9. Full-Vocabulary Quantization Fidelity (KLD Pareto + Metrics)
# ---------------------------------------------------------------------------
def render_kld(t: Theme) -> None:
    w, h = 1520, 720
    c = Canvas(w, h, t)
    pad = 56
    y = c.header(
        "Full-Vocabulary Quantization Fidelity (KL Divergence vs True BF16)",
        "261 steps in f64 log_softmax on Qwen3.5-9B-BF16 (Apple MLX BF16 reference, PPL 8.943) + cross-engine fidelity",
    )

    mid = w // 2 - 20
    # Left: Log-scale KLD vs Warm Decode Pareto curve
    lx0, lx1 = pad, mid - 30
    c.text(lx0, y, "SPEED VS MEAN KLD (LEFT & UP IS BETTER)", 13.5, weight="Bold", color=t.ink)
    c.text(lx0, y + 22, "Routers, norms, and 4-bit lm_head remain at native precision", 13, color=t.sub)

    px0, px1 = lx0 + 48, lx1 - 24
    py0, py1 = y + 66, h - 122
    log_min, log_max = math.log10(0.0002), math.log10(0.45)
    ymin, ymax = 20.0, 80.0

    def x_of(kld: float) -> float:
        return px0 + (math.log10(kld) - log_min) / (log_max - log_min) * (px1 - px0)

    def y_of(tps: float) -> float:
        return py1 - (tps - ymin) / (ymax - ymin) * (py1 - py0)

    for tk in [20, 40, 60, 80]:
        ty = y_of(tk)
        c.hline(px0, px1, ty, color=t.rule, width=1.0)
        c.text(px0 - 10, ty, f"{tk}", 12, color=t.muted, align="right", valign="middle")
    for xk, xlbl in [(0.0004, "0.0004"), (0.001, "0.001"), (0.01, "0.01"), (0.05, "0.05"), (0.25, "0.25")]:
        tx = x_of(xk)
        c.vline(tx, py0, py1, color=t.rule, width=1.0)
        c.text(tx, py1 + 10, xlbl, 12, color=t.muted, align="center")

    # Apple MLX BF16 reference horizontal baseline
    ref_y = y_of(26.2)
    c.hline(px0, px1, ref_y, color=t.comp_2, width=1.6, dashed=True)
    c.text(px1, ref_y - 18, "Apple MLX BF16: 26.2 tok/s", 12, weight="Medium", color=t.sub, align="right")

    pareto = [
        ("native", 0.00043, 27.1, 10, -22, "left"),
        ("int8-row", 0.00138, 54.3, 0, -24, "center"),
        ("mxfp8", 0.00415, 56.1, 10, 10, "left"),
        ("nvfp4", 0.04895, 71.1, 0, -24, "center"),
        ("mxfp4", 0.07928, 65.8, 0, 12, "center"),
        ("int4-row", 0.24249, 65.6, 0, -24, "right"),
    ]
    # Connect frontier (native -> int8-row -> mxfp8 -> nvfp4)
    fpts = [(x_of(k), y_of(s)) for _, k, s, _, _, _ in pareto[:4]]
    c.line(fpts, t.accent, width=2.8)
    for idx, (lbl, kld, tps, dx, dy, al) in enumerate(pareto):
        px, py = x_of(kld), y_of(tps)
        col = t.accent if idx < 4 else t.comp_2
        c.dot(px, py, 5.0 if idx < 4 else 4.2, col, ring=t.bg, ring_w=2.0)
        c.text(px + dx, py + dy, f"{lbl} ({tps:.1f})", 12.5, weight="Bold" if idx == 3 else "Medium", color=col if idx == 3 else t.ink, align=al)

    c.vline(mid, y, h - 100, color=t.rule, width=1.0)

    # Right top: Clean hairline table for Qwen3.5-9B BF16
    rx0, rx1 = mid + 32, w - pad
    c.text(rx0, y, "QWEN3.5-9B-BF16 EXACT METRICS VS APPLE MLX BF16", 13.5, weight="Bold", color=t.ink)
    ty = y + 32
    cols = [rx0, rx0 + 185, rx0 + 295, rx0 + 415, rx0 + 555, rx1]
    for i, hd in enumerate(["FORMAT", "PEAK RAM", "DECODE", "MEAN KLD", "TOP-1 / TOP-5", "PPL"]):
        c.text(cols[i], ty, hd, 11.5, weight="Semibold", color=t.muted, align="left" if i == 0 else "right")
    ty += 22
    c.hline(rx0, rx1, ty, color=t.rule, width=1.2)
    ty += 10

    trows = [
        ("Apple MLX BF16 (ref)", "—", "26.2", "0.00000", "100 / 100%", "8.943", False),
        ("native (BF16)", "15.2 GiB", "27.1", "0.00043", "98.5 / 100%", "8.958", False),
        ("int8-row", "8.8 GiB", "54.3", "0.00138", "98.5 / 100%", "8.996", True),
        ("mxfp8", "9.0 GiB", "56.1", "0.00415", "98.1 / 100%", "9.009", False),
        ("nvfp4 (native head)", "5.9 GiB", "71.1", "0.04895", "90.8 / 99.6%", "9.195", True),
        ("mxfp4 (native head)", "5.7 GiB", "65.8", "0.07928", "88.9 / 100%", "10.060", False),
        ("int4-row (native head)", "5.5 GiB", "65.6", "0.24249", "79.7 / 96.9%", "11.890", False),
    ]
    for fmt, ram, tps, kld, acc, ppl, hi in trows:
        if hi:
            c.rect(rx0 - 6, ty - 3, rx1 + 6, ty + 25, fill=t.accent_soft)
        col_main = t.accent if hi else t.ink
        c.text(cols[0], ty + 2, fmt, 13.5, weight="Semibold" if hi else "Regular", color=col_main)
        c.text(cols[1], ty + 2, ram, 13.5, color=t.sub, align="right")
        c.text(cols[2], ty + 2, tps, 13.5, weight="Bold" if hi else "Medium", color=col_main, align="right")
        c.text(cols[3], ty + 2, kld, 13.5, color=col_main if hi else t.sub, align="right", mono=True)
        c.text(cols[4], ty + 2, acc, 13.5, color=t.sub, align="right")
        c.text(cols[5], ty + 2, ppl, 13.5, color=t.sub, align="right")
        ty += 31

    # Right bottom: Cross-Engine Fidelity summary across 4-bit checkpoints
    ty += 22
    c.hline(rx0, rx1, ty, color=t.rule, width=1.2)
    ty += 18
    c.text(rx0, ty, "CROSS-ENGINE FIDELITY ON 4-BIT CHECKPOINTS VS APPLE MLX", 13, weight="Bold", color=t.ink)
    ty += 28
    for m_name, kld_s, top1_s in [
        ("Muse Glimmer 1.5 30B (FP16 / INT8 KV)", "0.00001 / 0.00016", "100.0% / 98.4% Top-1"),
        ("Inkling-2-Mini (FP16 / INT8 KV)", "0.00235 / 0.00548", "100.0% / 100.0% Top-1"),
        ("Qwen4-35B-A3B (FP32 / FP16 KV vs MLX FP32)", "0.01862 / 0.02029", "94.3% / 93.1% Top-1"),
        ("Apple MLX default BF16 on Qwen4-4bit", "0.06750 (3.3× higher)", "90.4% Top-1"),
    ]:
        is_mlx = m_name.startswith("Apple MLX")
        c.text(rx0, ty, m_name, 13, weight="Medium" if not is_mlx else "Regular", color=t.ink if not is_mlx else t.muted)
        c.text(rx0 + 515, ty, kld_s, 13, weight="Semibold" if not is_mlx else "Regular", color=t.accent if not is_mlx else t.muted, align="right", mono=True)
        c.text(rx1, ty, top1_s, 12.5, color=t.sub if not is_mlx else t.muted, align="right")
        ty += 28

    c.footer([
        "Reproduce with: cargo run --release --locked --example quant_kld -- /path/to/checkpoint native,int8-row,mxfp8,nvfp4,mxfp4,int4-row 16384",
        "Full FP32 residual streams, RMSNorm, softmax, and DeltaNet recurrence keep Inferrax 3.3×–3.6× closer to FP32 reference than default BF16 compute.",
    ])
    c.save(f"kld-summary-{t.name}.png")


# ---------------------------------------------------------------------------
# 10. Clean Architectural Pipeline Diagram (Zero Fake Code Boxes!)
# ---------------------------------------------------------------------------
def render_pipeline(t: Theme) -> None:
    w, h = 1520, 440
    c = Canvas(w, h, t)
    pad = 56
    y = c.header(
        "Execution Architecture",
        "Zero-Python Rust + Metal 4.1 NAX pipeline · bounded SLRU GPU slabs · zero-RAM persistent SSD prefix cache",
        right_meta="Apple Silicon · Metal 4.1 / 3.2",
    )

    stages = [
        ("01", "Zero-Eager Storage", [
            "Read-only SafeTensors mmap",
            "Pre-packed .rax & HF Hub pull",
            "On-load MXFP4 / NVFP4 / INT8",
            "Zero eager routed-expert loads",
        ]),
        ("02", "Route-Only & Async I/O", [
            "~0.8 ms Metal top-k router pass",
            "Overlapped NVMe expert prefetch",
            "Single-pass NAX MoE prefill",
            "SSD-streamed Engram tables",
        ]),
        ("03", "Bounded SLRU + SSD KV", [
            "Hard-capped GPU slab pool",
            "Ghost-LFU-SLRU eviction",
            "Zero-RAM lazy SSD KV cache",
            "CRC32C + atomic 0o600 writes",
        ]),
        ("04", "Metal 4.1 NAX + Spec", [
            "MTL4 concurrent OpsTape",
            "Fused NAX & 4-row SIMD decode",
            "DFlash2 tree & native DSpark",
            "100% bit-exact target verify",
        ]),
    ]

    gap = 38
    box_w = (w - 2 * pad - 3 * gap) / 4
    box_y0 = y + 12
    box_y1 = h - 78

    for i, (num, stitle, bullets) in enumerate(stages):
        x0 = pad + i * (box_w + gap)
        x1 = x0 + box_w

        # Minimal top accent stripe + subtle flat surface (no heavy borders, no glow)
        c.rect(x0, box_y0, x1, box_y1, fill=t.band)
        c.rect(x0, box_y0, x1, box_y0 + 3.5, fill=t.accent if i in (2, 3) else t.rule_strong)

        c.text(x0 + 20, box_y0 + 20, num, 13, weight="Bold", color=t.accent, mono=True)
        c.text(x0 + 50, box_y0 + 18, stitle, 17, weight="Bold", color=t.ink)
        c.hline(x0 + 20, x1 - 20, box_y0 + 50, color=t.rule, width=1.0)

        by = box_y0 + 66
        for b in bullets:
            c.rect(x0 + 20, by + 7, x0 + 25, by + 12, fill=t.accent)
            c.text(x0 + 34, by, b, 14, weight="Regular", color=t.sub)
            by += 32

        # Clean geometric arrow to next stage
        if i < len(stages) - 1:
            ay = (box_y0 + box_y1) / 2
            ax0, ax1 = x1 + 6, x1 + gap - 8
            c.hline(ax0, ax1, ay, color=t.muted, width=2.0)
            c.line([(ax1 - 7, ay - 6), (ax1, ay), (ax1 - 7, ay + 6)], color=t.muted, width=2.0)

    c.footer([
        "Supports DeepSeek-V4.1/V3, Muse Glimmer 1.0/1.5, Inkling-2/Mini, Mistral 5 95B-A7B, Qwen4 MoE, and Qwen3.5 with Metal 3.2 fallback.",
    ])
    c.save(f"pipeline-{t.name}.png")


def main() -> None:
    generators = [
        render_overview,
        render_ssd_cache,
        render_deepseek,
        render_muse,
        render_qwen4,
        render_qwen4_caps,
        render_inkling2,
        render_mistral5,
        render_kld,
        render_pipeline,
    ]
    for theme in (LIGHT, DARK):
        for fn in generators:
            fn(theme)
    print(f"Rendered {len(generators) * 2} editorial PNG charts into {OUT}")


if __name__ == "__main__":
    main()
