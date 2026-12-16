//! Pictures: PNG reading (own zlib/deflate decoder) and writing, Lanczos resizing and centre cropping.
//! Files are treated as untrusted: sizes are checked before anything is allocated.

pub struct Rgb {
    pub w: usize,
    pub h: usize,
    pub px: Vec<u8>, // [h][w][3]
}

// ------------------------------------------------------------------ checksums
fn crc_table() -> [u32; 256] {
    let mut t = [0u32; 256];
    for (n, e) in t.iter_mut().enumerate() {
        let mut c = n as u32;
        for _ in 0..8 {
            c = if c & 1 != 0 { 0xEDB8_8320 ^ (c >> 1) } else { c >> 1 };
        }
        *e = c;
    }
    t
}

fn crc32(t: &[u32; 256], parts: &[&[u8]]) -> u32 {
    let mut c = 0xFFFF_FFFFu32;
    for p in parts {
        for &b in *p {
            c = t[((c ^ b as u32) & 0xFF) as usize] ^ (c >> 8);
        }
    }
    c ^ 0xFFFF_FFFF
}

fn adler32(data: &[u8]) -> u32 {
    let (mut a, mut b) = (1u32, 0u32);
    for chunk in data.chunks(5552) {
        for &x in chunk {
            a += x as u32;
            b += a;
        }
        a %= 65521;
        b %= 65521;
    }
    (b << 16) | a
}

// ------------------------------------------------------------------ inflate (RFC 1951), in the style of zlib's puff
struct Bits<'a> {
    d: &'a [u8],
    pos: usize,
    buf: u64,
    cnt: u32,
}

impl<'a> Bits<'a> {
    fn need(&mut self, n: u32) -> Result<u32, String> {
        while self.cnt < n {
            let b = *self.d.get(self.pos).ok_or("compressed data ends early")?;
            self.buf |= (b as u64) << self.cnt;
            self.pos += 1;
            self.cnt += 8;
        }
        let v = (self.buf & ((1u64 << n) - 1)) as u32;
        self.buf >>= n;
        self.cnt -= n;
        Ok(v)
    }
}

struct Huff {
    count: [u16; 16],
    sym: Vec<u16>,
}

impl Huff {
    fn new(lens: &[u8]) -> Result<Huff, String> {
        let mut count = [0u16; 16];
        for &l in lens {
            count[l as usize] += 1;
        }
        let mut left = 1i32;
        for c in count.iter().skip(1) {
            left = left * 2 - *c as i32;
            if left < 0 {
                return Err("bad Huffman code (oversubscribed)".into());
            }
        }
        let mut offs = [0u16; 16];
        for l in 1..15 {
            offs[l + 1] = offs[l] + count[l];
        }
        let mut sym = vec![0u16; lens.len()];
        for (s, &l) in lens.iter().enumerate() {
            if l != 0 {
                sym[offs[l as usize] as usize] = s as u16;
                offs[l as usize] += 1;
            }
        }
        count[0] = 0;
        Ok(Huff { count, sym })
    }

    fn decode(&self, b: &mut Bits) -> Result<u16, String> {
        let (mut code, mut first, mut index) = (0i32, 0i32, 0i32);
        for len in 1..16 {
            code |= b.need(1)? as i32;
            let c = self.count[len] as i32;
            if code - c < first {
                return Ok(self.sym[(index + (code - first)) as usize]);
            }
            index += c;
            first = (first + c) << 1;
            code <<= 1;
        }
        Err("bad Huffman code".into())
    }
}

const LBASE: [u16; 29] = [3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99, 115, 131, 163, 195, 227, 258];
const LEXT: [u8; 29] = [0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0];
const DBASE: [u16; 30] = [1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257, 385, 513, 769, 1025, 1537, 2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577];
const DEXT: [u8; 30] = [0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13, 13];

fn inflate(d: &[u8], limit: usize) -> Result<Vec<u8>, String> {
    let mut out: Vec<u8> = Vec::new();
    let mut b = Bits { d, pos: 0, buf: 0, cnt: 0 };
    loop {
        let last = b.need(1)?;
        let kind = b.need(2)?;
        match kind {
            0 => {
                b.buf = 0;
                b.cnt = 0;
                let p = b.pos;
                if p + 4 > d.len() {
                    return Err("compressed data ends early".into());
                }
                let len = u16::from_le_bytes([d[p], d[p + 1]]) as usize;
                let nlen = u16::from_le_bytes([d[p + 2], d[p + 3]]) as usize;
                if len != !nlen & 0xFFFF || p + 4 + len > d.len() {
                    return Err("bad stored block".into());
                }
                out.extend_from_slice(&d[p + 4..p + 4 + len]);
                b.pos = p + 4 + len;
            }
            1 | 2 => {
                let (lit, dist) = if kind == 1 {
                    let mut l = [0u8; 288];
                    for (i, x) in l.iter_mut().enumerate() {
                        *x = if i < 144 { 8 } else if i < 256 { 9 } else if i < 280 { 7 } else { 8 };
                    }
                    (Huff::new(&l)?, Huff::new(&[5u8; 30])?)
                } else {
                    let nlen = b.need(5)? as usize + 257;
                    let ndist = b.need(5)? as usize + 1;
                    let ncode = b.need(4)? as usize + 4;
                    if nlen > 286 || ndist > 30 {
                        return Err("bad dynamic block".into());
                    }
                    const ORDER: [usize; 19] = [16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15];
                    let mut cl = [0u8; 19];
                    for &o in ORDER.iter().take(ncode) {
                        cl[o] = b.need(3)? as u8;
                    }
                    let ch = Huff::new(&cl)?;
                    let mut lens = vec![0u8; nlen + ndist];
                    let mut i = 0;
                    while i < nlen + ndist {
                        let s = ch.decode(&mut b)?;
                        let (val, rep) = match s {
                            0..=15 => (s as u8, 1),
                            16 => {
                                if i == 0 {
                                    return Err("bad code lengths".into());
                                }
                                (lens[i - 1], 3 + b.need(2)? as usize)
                            }
                            17 => (0, 3 + b.need(3)? as usize),
                            _ => (0, 11 + b.need(7)? as usize),
                        };
                        if i + rep > nlen + ndist {
                            return Err("bad code lengths".into());
                        }
                        for _ in 0..rep {
                            lens[i] = val;
                            i += 1;
                        }
                    }
                    (Huff::new(&lens[..nlen])?, Huff::new(&lens[nlen..])?)
                };
                loop {
                    let s = lit.decode(&mut b)? as usize;
                    if s < 256 {
                        out.push(s as u8);
                    } else if s == 256 {
                        break;
                    } else {
                        let s = s - 257;
                        if s >= 29 {
                            return Err("bad length code".into());
                        }
                        let len = LBASE[s] as usize + b.need(LEXT[s] as u32)? as usize;
                        let ds = dist.decode(&mut b)? as usize;
                        if ds >= 30 {
                            return Err("bad distance code".into());
                        }
                        let dd = DBASE[ds] as usize + b.need(DEXT[ds] as u32)? as usize;
                        if dd > out.len() {
                            return Err("distance too far back".into());
                        }
                        let start = out.len() - dd;
                        for k in 0..len {
                            let v = out[start + k];
                            out.push(v);
                        }
                    }
                    if out.len() > limit {
                        return Err("picture data larger than its header says".into());
                    }
                }
            }
            _ => return Err("bad block type".into()),
        }
        if out.len() > limit {
            return Err("picture data larger than its header says".into());
        }
        if last == 1 {
            break;
        }
    }
    Ok(out)
}

// ------------------------------------------------------------------ PNG
const SIG: [u8; 8] = [137, 80, 78, 71, 13, 10, 26, 10];

pub fn read_png(path: &str) -> Result<Rgb, String> {
    let data = std::fs::read(path).map_err(|e| format!("cannot read {}: {}", path, e))?;
    decode_png(&data).map_err(|e| format!("{}: {}", path, e))
}

pub fn decode_png(data: &[u8]) -> Result<Rgb, String> {
    if data.len() < 8 || data[..8] != SIG {
        return Err("not a PNG file".into());
    }
    let mut pos = 8;
    let (mut w, mut h, mut depth, mut ctype) = (0usize, 0usize, 0u8, 0u8);
    let mut idat = Vec::new();
    let mut pal: Vec<[u8; 3]> = Vec::new();
    loop {
        if pos + 8 > data.len() {
            return Err("file ends early".into());
        }
        let len = u32::from_be_bytes([data[pos], data[pos + 1], data[pos + 2], data[pos + 3]]) as usize;
        let kind = &data[pos + 4..pos + 8];
        if pos + 12 + len > data.len() {
            return Err("file ends early".into());
        }
        let body = &data[pos + 8..pos + 8 + len];
        match kind {
            b"IHDR" => {
                if len != 13 {
                    return Err("bad header".into());
                }
                w = u32::from_be_bytes([body[0], body[1], body[2], body[3]]) as usize;
                h = u32::from_be_bytes([body[4], body[5], body[6], body[7]]) as usize;
                depth = body[8];
                ctype = body[9];
                if body[12] != 0 {
                    return Err("interlaced PNGs are not supported".into());
                }
                if w == 0 || h == 0 || w > 16384 || h > 16384 {
                    return Err(format!("unsupported size {}x{}", w, h));
                }
            }
            b"PLTE" => pal = body.chunks_exact(3).map(|c| [c[0], c[1], c[2]]).collect(),
            b"IDAT" => idat.extend_from_slice(body),
            b"IEND" => break,
            _ => {}
        }
        pos += 12 + len;
    }
    let ch = match ctype {
        0 => 1,
        2 => 3,
        3 => 1,
        4 => 2,
        6 => 4,
        _ => return Err("unsupported colour type".into()),
    };
    if !(depth == 8 || (depth == 16 && ctype != 3)) {
        return Err(format!("unsupported bit depth {}", depth));
    }
    let bpp = ch * depth as usize / 8;
    let stride = w * bpp;
    if idat.len() < 6 || (idat[0] & 0x0F) != 8 || ((idat[0] as u16) << 8 | idat[1] as u16) % 31 != 0 || idat[1] & 0x20 != 0 {
        return Err("bad compressed data header".into());
    }
    let raw = inflate(&idat[2..], h * (stride + 1))?;
    if raw.len() != h * (stride + 1) {
        return Err("picture data has the wrong size".into());
    }
    let mut img = vec![0u8; h * stride];
    for y in 0..h {
        let f = raw[y * (stride + 1)];
        let src = &raw[y * (stride + 1) + 1..(y + 1) * (stride + 1)];
        let (prev, cur) = img.split_at_mut(y * stride);
        let up: &[u8] = if y > 0 { &prev[(y - 1) * stride..] } else { &[] };
        let cur = &mut cur[..stride];
        for x in 0..stride {
            let a = if x >= bpp { cur[x - bpp] as i32 } else { 0 };
            let b = if y > 0 { up[x] as i32 } else { 0 };
            let c = if x >= bpp && y > 0 { up[x - bpp] as i32 } else { 0 };
            let pred = match f {
                0 => 0,
                1 => a,
                2 => b,
                3 => (a + b) / 2,
                4 => {
                    let p = a + b - c;
                    let (pa, pb, pc) = ((p - a).abs(), (p - b).abs(), (p - c).abs());
                    if pa <= pb && pa <= pc {
                        a
                    } else if pb <= pc {
                        b
                    } else {
                        c
                    }
                }
                _ => return Err("bad row filter".into()),
            };
            cur[x] = (src[x] as i32 + pred) as u8;
        }
    }
    let step = depth as usize / 8; // 16-bit samples: keep the high byte
    let mut px = vec![0u8; w * h * 3];
    for i in 0..w * h {
        let s = &img[i * bpp..(i + 1) * bpp];
        let at = |k: usize| s[k * step];
        let rgb = match ctype {
            0 | 4 => [at(0); 3],
            2 | 6 => [at(0), at(1), at(2)],
            _ => *pal.get(s[0] as usize).ok_or("colour index outside the palette")?,
        };
        px[i * 3..i * 3 + 3].copy_from_slice(&rgb);
    }
    Ok(Rgb { w, h, px })
}

/// Writes an RGB PNG (stored deflate blocks: lossless, simple, about the raw size).
pub fn write_png(path: &str, img: &Rgb) -> Result<(), String> {
    let stride = img.w * 3;
    let mut raw = Vec::with_capacity(img.h * (stride + 1));
    for y in 0..img.h {
        raw.push(0);
        raw.extend_from_slice(&img.px[y * stride..(y + 1) * stride]);
    }
    let mut z = vec![0x78, 0x01];
    let blocks: Vec<&[u8]> = raw.chunks(65535).collect();
    for (i, b) in blocks.iter().enumerate() {
        z.push((i + 1 == blocks.len()) as u8);
        z.extend_from_slice(&(b.len() as u16).to_le_bytes());
        z.extend_from_slice(&(!(b.len() as u16)).to_le_bytes());
        z.extend_from_slice(b);
    }
    z.extend_from_slice(&adler32(&raw).to_be_bytes());
    let t = crc_table();
    let mut out = SIG.to_vec();
    let mut chunk = |kind: &[u8], body: &[u8]| {
        out.extend_from_slice(&(body.len() as u32).to_be_bytes());
        out.extend_from_slice(kind);
        out.extend_from_slice(body);
        out.extend_from_slice(&crc32(&t, &[kind, body]).to_be_bytes());
    };
    let mut ihdr = Vec::new();
    ihdr.extend_from_slice(&(img.w as u32).to_be_bytes());
    ihdr.extend_from_slice(&(img.h as u32).to_be_bytes());
    ihdr.extend_from_slice(&[8, 2, 0, 0, 0]);
    chunk(b"IHDR", &ihdr);
    chunk(b"IDAT", &z);
    chunk(b"IEND", &[]);
    let tmp = format!("{}.part", path);
    std::fs::write(&tmp, &out).map_err(|e| format!("cannot write {}: {}", tmp, e))?;
    std::fs::rename(&tmp, path).map_err(|e| format!("cannot write {}: {}", path, e))
}

// ------------------------------------------------------------------ resizing
fn lanczos(x: f64) -> f64 {
    fn sinc(x: f64) -> f64 {
        if x == 0.0 {
            1.0
        } else {
            let p = std::f64::consts::PI * x;
            p.sin() / p
        }
    }
    if (-3.0..3.0).contains(&x) {
        sinc(x) * sinc(x / 3.0)
    } else {
        0.0
    }
}

/// Pillow's fixed-point precision for 8-bit images (Resample.c: PRECISION_BITS = 32 - 8 - 2).
const PRECISION_BITS: u32 = 22;

/// Lanczos-3 coefficients exactly as Pillow computes them (precompute_coeffs, then normalize_coeffs_8bpc):
/// (first input index, fixed-point weights) for each output index.
fn coeffs(n_in: usize, n_out: usize) -> Vec<(usize, Vec<i32>)> {
    let scale = n_in as f64 / n_out as f64;
    let fs = if scale < 1.0 { 1.0 } else { scale };
    let support = 3.0 * fs;
    let ss = 1.0 / fs;
    let one = (1u32 << PRECISION_BITS) as f64;
    (0..n_out)
        .map(|o| {
            let center = (o as f64 + 0.5) * scale;
            // C's (int) cast truncates toward zero, like Rust's `as`
            let xmin = ((center - support + 0.5) as i64).max(0) as usize;
            let xmax = ((center + support + 0.5) as i64).min(n_in as i64).max(xmin as i64) as usize;
            let mut k: Vec<f64> = (0..xmax - xmin).map(|x| lanczos(((x + xmin) as f64 - center + 0.5) * ss)).collect();
            let mut ww = 0.0f64;
            for &v in &k {
                ww += v;
            }
            if ww != 0.0 {
                for v in k.iter_mut() {
                    *v /= ww;
                }
            }
            let ki = k.iter().map(|&v| if v < 0.0 { (-0.5 + v * one) as i32 } else { (0.5 + v * one) as i32 }).collect();
            (xmin, ki)
        })
        .collect()
}

fn clip8(v: i32) -> u8 {
    if v >= (1i32 << PRECISION_BITS << 8) {
        255
    } else if v <= 0 {
        0
    } else {
        (v >> PRECISION_BITS) as u8
    }
}

fn pass_h(img: &Rgb, w: usize) -> Rgb {
    let cs = coeffs(img.w, w);
    let mut px = vec![0u8; w * img.h * 3];
    for y in 0..img.h {
        let row = &img.px[y * img.w * 3..(y + 1) * img.w * 3];
        for (x, (lo, k)) in cs.iter().enumerate() {
            for c in 0..3 {
                let mut acc: i32 = 1 << (PRECISION_BITS - 1);
                for (i, &kv) in k.iter().enumerate() {
                    acc = acc.wrapping_add((row[(lo + i) * 3 + c] as i32).wrapping_mul(kv));
                }
                px[(y * w + x) * 3 + c] = clip8(acc);
            }
        }
    }
    Rgb { w, h: img.h, px }
}

fn pass_v(img: &Rgb, h: usize) -> Rgb {
    let cs = coeffs(img.h, h);
    let mut px = vec![0u8; img.w * h * 3];
    for (y, (lo, k)) in cs.iter().enumerate() {
        for x in 0..img.w {
            for c in 0..3 {
                let mut acc: i32 = 1 << (PRECISION_BITS - 1);
                for (i, &kv) in k.iter().enumerate() {
                    acc = acc.wrapping_add((img.px[((lo + i) * img.w + x) * 3 + c] as i32).wrapping_mul(kv));
                }
                px[(y * img.w + x) * 3 + c] = clip8(acc);
            }
        }
    }
    Rgb { w: img.w, h, px }
}

/// Lanczos resize with Pillow's exact integer arithmetic (Pillow 13 Image.resize(size, LANCZOS) on an RGB image):
/// one pass per side that changes, with 8-bit rounding in between. Like Pillow's ImagingResampleInner, the vertical
/// pass goes first only when the height loses more than twice as many pixels as the width (a growing width counts
/// as a negative loss); otherwise the horizontal pass goes first.
pub fn resize(img: &Rgb, w: usize, h: usize) -> Rgb {
    let cur = Rgb { w: img.w, h: img.h, px: img.px.clone() };
    let (dy, dx) = (img.h as i64 - h as i64, img.w as i64 - w as i64);
    let horizontal_first = !(dy > 0 && dy > dx * 2);
    let (need_h, need_v) = (w != img.w, h != img.h);
    if horizontal_first {
        let a = if need_h { pass_h(&cur, w) } else { cur };
        if need_v {
            pass_v(&a, h)
        } else {
            a
        }
    } else {
        let a = if need_v { pass_v(&cur, h) } else { cur };
        if need_h {
            pass_h(&a, w)
        } else {
            a
        }
    }
}

/// Cuts the middle w x h out of `img` (PIL's image.crop((left, top, left + w, top + h)) with
/// left = (img.w - w) // 2, top = (img.h - h) // 2).
pub fn crop_center(img: &Rgb, w: usize, h: usize) -> Rgb {
    let (l, t) = ((img.w - w) / 2, (img.h - h) / 2);
    let mut px = Vec::with_capacity(w * h * 3);
    for y in t..t + h {
        px.extend_from_slice(&img.px[(y * img.w + l) * 3..(y * img.w + l + w) * 3]);
    }
    Rgb { w, h, px }
}

/// The klein pipeline's preparation of a reference picture (diffusers 0.42 Flux2KleinPipeline.__call__ with
/// Flux2ImageProcessor): above 1024*1024 pixels it is scaled (Pillow Lanczos) to about that area keeping its shape
/// (_resize_to_target_area); then the size is floored to multiples of `multiple` (16) and the middle is cut out
/// (Flux2ImageProcessor._resize_and_crop is a plain centre crop: left = (w - width) // 2, top = (h - height) // 2).
pub fn prepare_reference(img: &Rgb, multiple: usize) -> Rgb {
    prepare_reference_area(img, multiple, 1024 * 1024)
}

/// Like prepare_reference_area, but the size is made a multiple of `multiple` by repeating the edge rows and
/// columns (centred) instead of cutting them: 1920x1080 becomes 1920x1088 with every pixel kept in place, so a
/// picture made at that size lines up with it exactly.
pub fn prepare_reference_pad(img: &Rgb, multiple: usize, max_area: usize) -> Rgb {
    let mut cur = Rgb { w: img.w, h: img.h, px: img.px.clone() };
    let area = (img.w * img.h) as f64;
    if area > max_area as f64 {
        let s = (max_area as f64 / area).sqrt();
        cur = resize(&cur, (cur.w as f64 * s) as usize, (cur.h as f64 * s) as usize);
    }
    pad_edges(&cur, cur.w.div_ceil(multiple) * multiple, cur.h.div_ceil(multiple) * multiple)
}

/// Grows `img` to w x h (centred, as crop_center cuts) by repeating its edge pixels.
pub fn pad_edges(img: &Rgb, w: usize, h: usize) -> Rgb {
    let (ox, oy) = ((w - img.w) / 2, (h - img.h) / 2);
    let mut px = Vec::with_capacity(w * h * 3);
    for y in 0..h {
        let sy = y.saturating_sub(oy).min(img.h - 1);
        for x in 0..w {
            let i = (sy * img.w + x.saturating_sub(ox).min(img.w - 1)) * 3;
            px.extend_from_slice(&img.px[i..i + 3]);
        }
    }
    Rgb { w, h, px }
}

/// Scales `img` to cover w x h keeping its shape (Lanczos) and cuts out the middle: exactly w x h.
pub fn fit_cover(img: &Rgb, w: usize, h: usize) -> Rgb {
    let s = (w as f64 / img.w as f64).max(h as f64 / img.h as f64);
    let (sw, sh) = (((img.w as f64 * s).round() as usize).max(w), ((img.h as f64 * s).round() as usize).max(h));
    if (sw, sh) == (img.w, img.h) {
        crop_center(img, w, h)
    } else {
        crop_center(&resize(img, sw, sh), w, h)
    }
}

/// prepare_reference with another area limit (the pipeline's is 1024 * 1024 pixels).
pub fn prepare_reference_area(img: &Rgb, multiple: usize, max_area: usize) -> Rgb {
    let mut cur = Rgb { w: img.w, h: img.h, px: img.px.clone() };
    let area = (img.w * img.h) as f64;
    if area > max_area as f64 {
        let s = (max_area as f64 / area).sqrt();
        cur = resize(&cur, (cur.w as f64 * s) as usize, (cur.h as f64 * s) as usize);
    }
    let (w, h) = ((cur.w / multiple) * multiple, (cur.h / multiple) * multiple);
    crop_center(&cur, w, h)
}

// ------------------------------------------------------------------ the render's light on a repainted picture

/// Mean over the (2r+1)^2 window round each pixel, the window cut at the picture's edges (integral image).
fn box_mean(x: &[f64], w: usize, h: usize, r: usize) -> Vec<f64> {
    let sw = w + 1;
    let mut s = vec![0f64; sw * (h + 1)];
    for y in 0..h {
        let mut row = 0f64;
        for xx in 0..w {
            row += x[y * w + xx];
            s[(y + 1) * sw + xx + 1] = s[y * sw + xx + 1] + row;
        }
    }
    let mut out = vec![0f64; w * h];
    for y in 0..h {
        let (y0, y1) = (y.saturating_sub(r), (y + r + 1).min(h));
        for xx in 0..w {
            let (x0, x1) = (xx.saturating_sub(r), (xx + r + 1).min(w));
            let sum = s[y1 * sw + x1] - s[y0 * sw + x1] - s[y1 * sw + x0] + s[y0 * sw + x0];
            out[y * w + xx] = sum / ((y1 - y0) * (x1 - x0)) as f64;
        }
    }
    out
}

fn srgb_to_linear_table() -> Vec<f64> {
    (0..256)
        .map(|v| {
            let c = v as f64 / 255.0;
            if c <= 0.04045 { c / 12.92 } else { ((c + 0.055) / 1.055).powf(2.4) }
        })
        .collect()
}

fn linear_to_srgb8(v: f64) -> u8 {
    let c = v.clamp(0.0, 1.0);
    let s = if c <= 0.0031308 { c * 12.92 } else { 1.055 * c.powf(1.0 / 2.4) - 0.055 };
    (s * 255.0).round().clamp(0.0, 255.0) as u8
}

/// Photo-like stills: gives a repainted picture the render's light (its colour and brightness, which follow the
/// real sun and the live weather) while it keeps its own fine detail, without halos. Per channel the light ratio
/// log(render) - log(still), in linear light, is smoothed by a guided filter (He, Sun and Tang 2010) whose guide is
/// the still's own log brightness: averaged over (2r+1)^2 pixels inside areas, but not across the still's strong
/// edges, so no light bleeds over a skyline. The smoothed ratio is then split into its brightness part (Rec.709
/// weights) and its colour part (what is left, the same for all three channels at zero). The brightness part is
/// applied only beyond +-dead: where the still's shading is close to the render's it keeps its own (more natural)
/// one, and it is pulled in where it strays further (a night repainted as a bright long exposure). The colour part
/// is applied beyond a radius of cdead (as one vector over the three channels; 0 = in full): the colours follow the
/// render's light, so a brown city-glow night sky stays brown and a pink dusk stays pink. (13-12: one dead zone per
/// channel let the channels drift apart up to 35% each, and a rainy 4 am sky went from brown haze to grey-teal.)
/// Same sizes required.
pub fn match_light(still: &Rgb, render: &Rgb, r: usize, eps: f64, dead: f64, cdead: f64) -> Result<Rgb, String> {
    let (w, h) = (still.w, still.h);
    if render.w != w || render.h != h {
        return Err(format!("match_light: {}x{} picture, {}x{} render", w, h, render.w, render.h));
    }
    const E: f64 = 0.002; // (keeps the logarithm of black finite)
    const WY: [f64; 3] = [0.2126, 0.7152, 0.0722]; // (Rec.709 brightness weights)
    let lim = 8f64.ln(); // (at most 8 times brighter or darker)
    let n = w * h;
    let lut = srgb_to_linear_table();
    let g: Vec<f64> = (0..n)
        .map(|i| {
            let p = &still.px[i * 3..i * 3 + 3];
            (WY[0] * lut[p[0] as usize] + WY[1] * lut[p[1] as usize] + WY[2] * lut[p[2] as usize] + E).ln()
        })
        .collect();
    let mg = box_mean(&g, w, h, r);
    let gg: Vec<f64> = g.iter().map(|v| v * v).collect();
    let vg: Vec<f64> = box_mean(&gg, w, h, r).iter().zip(&mg).map(|(m2, m)| m2 - m * m).collect();
    drop(gg);
    // the smoothed light ratio, per channel
    let mut q = vec![0f64; n * 3];
    for c in 0..3 {
        let l: Vec<f64> = (0..n)
            .map(|i| ((lut[render.px[i * 3 + c] as usize] + E).ln() - (lut[still.px[i * 3 + c] as usize] + E).ln()).clamp(-lim, lim))
            .collect();
        let ml = box_mean(&l, w, h, r);
        let gl: Vec<f64> = g.iter().zip(&l).map(|(a, b)| a * b).collect();
        let mgl = box_mean(&gl, w, h, r);
        let a: Vec<f64> = (0..n).map(|i| (mgl[i] - mg[i] * ml[i]) / (vg[i] + eps)).collect();
        let b: Vec<f64> = (0..n).map(|i| ml[i] - a[i] * mg[i]).collect();
        let (ma, mb) = (box_mean(&a, w, h, r), box_mean(&b, w, h, r));
        for i in 0..n {
            q[i * 3 + c] = ma[i] * g[i] + mb[i];
        }
    }
    // brightness beyond the dead zone, colour beyond cdead
    let mut out = vec![0u8; n * 3];
    for i in 0..n {
        let qi = &q[i * 3..i * 3 + 3];
        let qy = WY[0] * qi[0] + WY[1] * qi[1] + WY[2] * qi[2];
        let qyd = if qy > dead { qy - dead } else if qy < -dead { qy + dead } else { 0.0 };
        let mut col = [qi[0] - qy, qi[1] - qy, qi[2] - qy];
        if cdead > 0.0 {
            let m = (col[0] * col[0] + col[1] * col[1] + col[2] * col[2]).sqrt();
            let k = if m > cdead { (m - cdead) / m } else { 0.0 };
            for v in col.iter_mut() {
                *v *= k;
            }
        }
        for c in 0..3 {
            out[i * 3 + c] = linear_to_srgb8(lut[still.px[i * 3 + c] as usize] * (col[c] + qyd).exp());
        }
    }
    Ok(Rgb { w, h, px: out })
}

/// match_light with the settings tuned on the wallpaper's frames: a window of about 1/40 of the width, eps 0.1,
/// brightness within about 35% of the render's kept as the AI made it (dead zone 0.3), colour following the render
/// in full (cdead 0; 13-12, tested on day, close-up, rain, dusk, night and rainy-night frames).
pub fn match_light_default(still: &Rgb, render: &Rgb) -> Result<Rgb, String> {
    let r = ((still.w as f64 / 80.0).round() as usize).max(4);
    match_light(still, render, r, 0.1, 0.3, 0.0)
}
