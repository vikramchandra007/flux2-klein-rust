//! Reader for .safetensors weight files: an 8-byte header length, a JSON header naming each tensor's type, shape and
//! byte range, then the raw data. The files are treated as untrusted: every size and offset is checked first.

use crate::json::Json;
use crate::num::{bf2f, f16_to_f32, f2bf};
use std::collections::HashMap;
use std::fs::File;
use std::os::windows::fs::FileExt;

#[derive(Clone, Copy, PartialEq, Debug)]
pub enum DType {
    BF16,
    F16,
    F32,
    I64,
    Other,
}

impl DType {
    pub fn size(self) -> usize {
        match self {
            DType::BF16 | DType::F16 => 2,
            DType::F32 => 4,
            DType::I64 => 8,
            DType::Other => 0,
        }
    }
}

#[derive(Clone, Debug)]
pub struct TensorInfo {
    pub dtype: DType,
    pub shape: Vec<usize>,
    pub file: usize,
    pub offset: u64,
    pub bytes: usize,
}

impl TensorInfo {
    pub fn numel(&self) -> usize {
        self.shape.iter().product()
    }
}

pub struct SafeTensors {
    files: Vec<File>,
    paths: Vec<String>,
    map: HashMap<String, TensorInfo>,
    /// stand-in weights for speed tests: every read returns deterministic pseudo-random values
    random: Option<u64>,
}

fn read_at(f: &File, mut off: u64, mut buf: &mut [u8]) -> Result<(), String> {
    while !buf.is_empty() {
        let n = f.seek_read(buf, off).map_err(|e| format!("read failed: {}", e))?;
        if n == 0 {
            return Err("unexpected end of file".into());
        }
        off += n as u64;
        buf = &mut buf[n..];
    }
    Ok(())
}

impl SafeTensors {
    /// Opens one or more files (a model split into shards) as one set of named tensors.
    pub fn open(paths: &[String]) -> Result<SafeTensors, String> {
        let mut st = SafeTensors { files: Vec::new(), paths: Vec::new(), map: HashMap::new(), random: None };
        for p in paths {
            let f = File::open(p).map_err(|e| format!("cannot open {}: {}", p, e))?;
            let len = f.metadata().map_err(|e| format!("{}: {}", p, e))?.len();
            let mut hb = [0u8; 8];
            read_at(&f, 0, &mut hb).map_err(|e| format!("{}: {}", p, e))?;
            let hn = u64::from_le_bytes(hb);
            if hn > 100_000_000 || 8 + hn > len {
                return Err(format!("{}: not a safetensors file (header size {})", p, hn));
            }
            let mut hdr = vec![0u8; hn as usize];
            read_at(&f, 8, &mut hdr).map_err(|e| format!("{}: {}", p, e))?;
            let text = String::from_utf8(hdr).map_err(|_| format!("{}: header is not UTF-8", p))?;
            let j = Json::parse(text.trim_end()).map_err(|e| format!("{}: {}", p, e))?;
            let obj = j.as_obj().ok_or_else(|| format!("{}: header is not an object", p))?;
            let fi = st.files.len();
            let data0 = 8 + hn;
            for (name, v) in obj {
                if name == "__metadata__" {
                    continue;
                }
                let bad = |what: &str| format!("{}: tensor {}: {}", p, name, what);
                let dtype = match v.get("dtype").and_then(|d| d.as_str()) {
                    Some("BF16") => DType::BF16,
                    Some("F16") => DType::F16,
                    Some("F32") => DType::F32,
                    Some("I64") => DType::I64,
                    Some(_) => DType::Other,
                    None => return Err(bad("no dtype")),
                };
                let shape: Vec<usize> = v
                    .get("shape")
                    .and_then(|s| s.as_arr())
                    .ok_or_else(|| bad("no shape"))?
                    .iter()
                    .map(|d| d.as_usize().ok_or_else(|| bad("bad shape")))
                    .collect::<Result<_, _>>()?;
                let offs = v.get("data_offsets").and_then(|o| o.as_arr()).ok_or_else(|| bad("no data_offsets"))?;
                if offs.len() != 2 {
                    return Err(bad("bad data_offsets"));
                }
                let b = offs[0].as_usize().ok_or_else(|| bad("bad offset"))? as u64;
                let e = offs[1].as_usize().ok_or_else(|| bad("bad offset"))? as u64;
                if e < b || data0 + e > len {
                    return Err(bad("data outside the file"));
                }
                let numel = shape.iter().try_fold(1usize, |a, &d| a.checked_mul(d)).ok_or_else(|| bad("shape too big"))?;
                if dtype != DType::Other && (numel as u64).checked_mul(dtype.size() as u64) != Some(e - b) {
                    return Err(bad("size does not match the shape"));
                }
                st.map.insert(name.clone(), TensorInfo { dtype, shape, file: fi, offset: data0 + b, bytes: (e - b) as usize });
            }
            st.files.push(f);
            st.paths.push(p.clone());
        }
        Ok(st)
    }

    /// Opens every .safetensors file in a folder (sorted by name).
    pub fn open_dir(dir: &str) -> Result<SafeTensors, String> {
        let mut v: Vec<String> = std::fs::read_dir(dir)
            .map_err(|e| format!("cannot read folder {}: {}", dir, e))?
            .flatten()
            .map(|e| e.path())
            .filter(|p| p.extension().map(|x| x == "safetensors").unwrap_or(false))
            .map(|p| p.to_string_lossy().into_owned())
            .collect();
        v.sort();
        if v.is_empty() {
            return Err(format!("no .safetensors files in {}", dir));
        }
        SafeTensors::open(&v)
    }

    /// Stand-in weights with the given names and shapes, filled with pseudo-random bf16 values on reading
    /// (matrices: uniform with variance 1/fan_in; vectors: about 1). Measures speed and memory without model files.
    pub fn random(entries: &[(String, Vec<usize>)], seed: u64) -> SafeTensors {
        let mut map = HashMap::new();
        for (i, (name, shape)) in entries.iter().enumerate() {
            let numel: usize = shape.iter().product();
            map.insert(name.clone(), TensorInfo { dtype: DType::BF16, shape: shape.clone(), file: 0, offset: (i as u64 + 1) * 0x9E37_79B9_7F4A_7C15, bytes: numel * 2 });
        }
        SafeTensors { files: Vec::new(), paths: Vec::new(), map, random: Some(seed) }
    }

    fn fill_random(seed: u64, t: &TensorInfo, byte_off: usize, dst: &mut [u8]) {
        fn mix(mut z: u64) -> u64 {
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^ (z >> 31)
        }
        let (amp, base) = if t.shape.len() >= 2 { ((3.0 / t.shape[1..].iter().product::<usize>() as f32).sqrt(), 0.0) } else { (0.1, 1.0) };
        let first = byte_off / 2;
        let key = seed ^ t.offset;
        let n = dst.len() / 2;
        let threads = if n > (1 << 20) { 8 } else { 1 };
        let chunk = n.div_ceil(threads).max(1);
        std::thread::scope(|sc| {
            for (ci, part) in dst.chunks_mut(chunk * 2).enumerate() {
                sc.spawn(move || {
                    for (j, pair) in part.chunks_exact_mut(2).enumerate() {
                        let idx = (first + ci * chunk + j) as u64;
                        let u = (mix(key ^ idx.wrapping_mul(0xD6E8_FEB8_6659_FD93)) >> 40) as f32 / (1u64 << 24) as f32;
                        let v = f2bf(base + amp * (2.0 * u - 1.0));
                        pair.copy_from_slice(&v.to_le_bytes());
                    }
                });
            }
        });
    }

    pub fn has(&self, name: &str) -> bool {
        self.map.contains_key(name)
    }

    pub fn get(&self, name: &str) -> Result<&TensorInfo, String> {
        self.map.get(name).ok_or_else(|| format!("weight '{}' not found", name))
    }

    pub fn names(&self) -> Vec<&String> {
        let mut v: Vec<&String> = self.map.keys().collect();
        v.sort();
        v
    }

    /// Reads part of a tensor's raw bytes.
    pub fn read_bytes(&self, t: &TensorInfo, byte_off: usize, dst: &mut [u8]) -> Result<(), String> {
        if byte_off + dst.len() > t.bytes {
            return Err("read past the end of a tensor".into());
        }
        if let Some(seed) = self.random {
            Self::fill_random(seed, t, byte_off, dst);
            return Ok(());
        }
        read_at(&self.files[t.file], t.offset + byte_off as u64, dst).map_err(|e| format!("{}: {}", self.paths[t.file], e))
    }

    /// Whole tensor as bf16 values (converted from f32/f16 when stored that way).
    pub fn bf16(&self, name: &str) -> Result<Vec<u16>, String> {
        let t = self.get(name)?.clone();
        let n = t.numel();
        match t.dtype {
            DType::BF16 => {
                let mut v = vec![0u16; n];
                let bytes = unsafe { std::slice::from_raw_parts_mut(v.as_mut_ptr() as *mut u8, n * 2) };
                self.read_bytes(&t, 0, bytes)?;
                Ok(v)
            }
            _ => Ok(self.f32(name)?.iter().map(|&x| f2bf(x)).collect()),
        }
    }

    /// Whole tensor as f32 values.
    pub fn f32(&self, name: &str) -> Result<Vec<f32>, String> {
        let t = self.get(name)?.clone();
        let n = t.numel();
        let mut raw = vec![0u8; t.bytes];
        self.read_bytes(&t, 0, &mut raw)?;
        Ok(match t.dtype {
            DType::F32 => raw.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect(),
            DType::BF16 => raw.chunks_exact(2).map(|c| bf2f(u16::from_le_bytes([c[0], c[1]]))).collect(),
            DType::F16 => raw.chunks_exact(2).map(|c| f16_to_f32(u16::from_le_bytes([c[0], c[1]]))).collect(),
            DType::I64 => raw.chunks_exact(8).map(|c| i64::from_le_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]) as f32).collect(),
            DType::Other => return Err(format!("weight '{}' has an unsupported type", name)),
        })
        .map(|v: Vec<f32>| {
            debug_assert_eq!(v.len(), n);
            v
        })
    }

    /// Selected rows of a 2-D bf16 tensor (e.g. the embeddings of a prompt's tokens), without reading the rest.
    pub fn bf16_rows(&self, name: &str, rows: &[usize]) -> Result<Vec<u16>, String> {
        let t = self.get(name)?.clone();
        if t.shape.len() != 2 || t.dtype != DType::BF16 {
            return Err(format!("weight '{}' is not a 2-D bf16 table", name));
        }
        let w = t.shape[1];
        let mut v = vec![0u16; rows.len() * w];
        for (i, &r) in rows.iter().enumerate() {
            if r >= t.shape[0] {
                return Err(format!("row {} outside '{}' ({} rows)", r, name, t.shape[0]));
            }
            let dst = unsafe { std::slice::from_raw_parts_mut(v.as_mut_ptr().add(i * w) as *mut u8, w * 2) };
            self.read_bytes(&t, r * w * 2, dst)?;
        }
        Ok(v)
    }
}
