use super::BRAILLE_DOTS;
use std::fmt::Write as FmtWrite;

fn axis_fraction(value: f64, lo: f64, hi: f64) -> f64 {
    if value <= lo || hi <= lo {
        return 0.;
    }
    if value >= hi {
        return 1.;
    }
    let scale = if (hi - lo).is_finite() { 1. } else { 0.5 };
    (value * scale - lo * scale) / (hi * scale - lo * scale)
}

/// A 2x4 sub-pixel canvas represented by Unicode Braille cells.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct BrailleCanvas {
    pub cols: usize,
    pub rows: usize,
    pub width: usize,
    pub height: usize,
    pixels: Vec<Option<[u8; 3]>>,
}
impl BrailleCanvas {
    /// An unrepresentable canvas renders as an empty frame.
    pub fn new(cols: usize, rows: usize) -> Self {
        let (Some(width), Some(height)) = (cols.checked_mul(2), rows.checked_mul(4)) else {
            return Self::default();
        };
        let Some(count) = width.checked_mul(height) else {
            return Self::default();
        };
        let mut pixels = Vec::new();
        if pixels.try_reserve_exact(count).is_err() {
            return Self::default();
        }
        pixels.resize(count, None);
        Self {
            cols,
            rows,
            width,
            height,
            pixels,
        }
    }
    pub fn clear(&mut self) {
        self.pixels.fill(None);
    }
    pub fn set_pixel(&mut self, x: usize, y: usize, color: [u8; 3]) {
        if x < self.width
            && y < self.height
            && let Some(i) = y.checked_mul(self.width).and_then(|n| n.checked_add(x))
            && let Some(pixel) = self.pixels.get_mut(i)
        {
            *pixel = Some(color);
        }
    }

    pub fn draw_line(&mut self, x0: isize, y0: isize, x1: isize, y1: isize, color: [u8; 3]) {
        if self.width == 0 || self.height == 0 {
            return;
        }
        // Rasterize only visible columns (or rows for steep lines). The
        // distance from the original start preserves Bresenham's tie rule.
        let steep = y0.abs_diff(y1) > x0.abs_diff(x1);
        let (a, b, end, other, limit) = if steep {
            (y0, x0, y1, x1, self.height)
        } else {
            (x0, y0, x1, y1, self.width)
        };
        let major = a.abs_diff(end).max(1) as u128;
        let minor = b.abs_diff(other) as u128;
        let direction = if b <= other { 1 } else { -1 };
        let last = (limit - 1).min(isize::MAX as usize) as isize;
        for i in a.min(end).max(0)..=a.max(end).min(last) {
            let offset = (i.abs_diff(a) as u128 * minor + major / 2) / major;
            let j = b as i128 + direction * offset as i128;
            if j >= 0 {
                let (x, y) = if steep {
                    (j as usize, i as usize)
                } else {
                    (i as usize, j as usize)
                };
                self.set_pixel(x, y, color);
            }
        }
    }
    pub fn plot_series(&mut self, xs: &[f64], ys: &[f64], y_min: f64, y_max: f64, color: [u8; 3]) {
        if xs.is_empty()
            || ys.is_empty()
            || xs.len() != ys.len()
            || self.width == 0
            || self.height == 0
            || y_min > y_max
            || !y_min.is_finite()
            || !y_max.is_finite()
            || xs.iter().any(|x| !x.is_finite())
            || ys.iter().any(|y| !y.is_finite())
        {
            return;
        }
        let (x_min, x_max) = xs
            .iter()
            .copied()
            .fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), x| {
                (lo.min(x), hi.max(x))
            });
        let max_x = (self.width - 1) as f64;
        let max_y = (self.height - 1) as f64;
        let point = |i: usize| {
            let x = (axis_fraction(xs[i], x_min, x_max) * max_x).round() as isize;
            let y_norm = axis_fraction(ys[i], y_min, y_max);
            let y = ((1.0 - y_norm) * max_y).round() as isize;
            (x, y)
        };
        let mut last = point(0);
        self.set_pixel(last.0.max(0) as usize, last.1.max(0) as usize, color);
        for i in 1..xs.len() {
            let next = point(i);
            self.draw_line(last.0, last.1, next.0, next.1, color);
            last = next;
        }
    }
    pub fn render_lines(&self, ansi_color: bool) -> Vec<String> {
        if self.pixels.is_empty()
            || self.cols.checked_mul(2) != Some(self.width)
            || self.rows.checked_mul(4) != Some(self.height)
            || self.width.checked_mul(self.height) != Some(self.pixels.len())
        {
            return Vec::new();
        }
        let mut lines = Vec::with_capacity(self.rows);
        for row in 0..self.rows {
            let mut line = String::with_capacity(if ansi_color {
                self.cols * 24
            } else {
                self.cols * 3
            });
            for col in 0..self.cols {
                let mut mask = 0u32;
                let mut color = None;
                for (py, dots) in BRAILLE_DOTS.iter().enumerate() {
                    for (px, dot) in dots.iter().enumerate() {
                        let x = col * 2 + px;
                        let y = row * 4 + py;
                        let idx = y * self.width + x;
                        if let Some(rgb) = self.pixels[idx] {
                            mask |= *dot;
                            color = Some(rgb);
                        }
                    }
                }
                let ch = char::from_u32(0x2800 | mask).unwrap_or('\u{2800}');
                if ansi_color && let Some(color) = color {
                    let _ = write!(
                        line,
                        "\x1b[38;2;{};{};{}m{}\x1b[0m",
                        color[0], color[1], color[2], ch
                    );
                } else {
                    line.push(ch);
                }
            }
            lines.push(line);
        }
        lines
    }
}

pub fn render_sparkline(values: &[f64], width: usize) -> String {
    if values.is_empty() || width == 0 {
        return String::new();
    }
    const LEVELS: [char; 8] = ['▁', '▂', '▃', '▄', '▅', '▆', '▇', '█'];
    let (lo, hi) = values
        .iter()
        .copied()
        .filter(|v| v.is_finite())
        .fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), v| {
            (lo.min(v), hi.max(v))
        });
    if lo >= hi {
        return std::iter::repeat_n(LEVELS[0], width).collect();
    }
    let last = values.len() - 1;
    let intervals = (width - 1) as u128;
    (0..width)
        .map(|i| {
            // Sample both endpoints. A one-cell chart shows the latest observation.
            let j = (i as u128 * last as u128 + intervals / 2)
                .checked_div(intervals)
                .map_or(last, |index| index as usize);
            let v = values[j];
            let v = if v.is_finite() { v } else { lo };
            let level = (axis_fraction(v, lo, hi) * 7.0).round() as usize;
            LEVELS[level]
        })
        .collect()
}

pub fn render_diverging_bar(
    value: f64,
    max_abs: f64,
    half_width: usize,
    ansi_color: bool,
) -> String {
    let n = if value.is_finite() && max_abs.is_finite() && max_abs > 0.0 {
        ((value.abs() / max_abs) * half_width as f64).round() as usize
    } else {
        0
    };
    let n = n.min(half_width);
    let mut out = String::with_capacity(half_width * 6 + 32);
    let color = if value < 0.0 {
        [255, 90, 90]
    } else {
        [0, 230, 140]
    };
    if ansi_color {
        let _ = write!(out, "\x1b[38;2;{};{};{}m", color[0], color[1], color[2]);
    }
    if value < 0.0 {
        out.extend(std::iter::repeat_n(' ', half_width - n));
        out.extend(std::iter::repeat_n('━', n));
    } else {
        out.extend(std::iter::repeat_n(' ', half_width));
    }
    out.push('│');
    if value >= 0.0 {
        out.extend(std::iter::repeat_n('━', n));
        out.extend(std::iter::repeat_n(' ', half_width - n));
    } else {
        out.extend(std::iter::repeat_n(' ', half_width));
    }
    if ansi_color {
        out.push_str("\x1b[0m");
    }
    out
}

pub(super) fn visible_width(s: &str) -> usize {
    let mut count = 0;
    let mut escape = false;
    for ch in s.chars() {
        if escape {
            if ch == 'm' {
                escape = false;
            }
        } else if ch == '\x1b' {
            escape = true;
        } else {
            count += 1;
        }
    }
    count
}

/// Pad a dashboard cell by terminal-visible characters, ignoring ANSI color
/// sequences.  This keeps the 2x2 layout aligned in both plain and color mode.
pub(super) fn pad_visible(s: &str, width: usize) -> String {
    let visible = visible_width(s);
    if visible >= width {
        return s.to_string();
    }
    let pad = width - visible;
    let mut out = String::with_capacity(s.len() + pad);
    out.push_str(s);
    out.extend(std::iter::repeat_n(' ', pad));
    out
}
