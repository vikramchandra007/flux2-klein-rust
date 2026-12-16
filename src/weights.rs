//! Model weights on the graphics card. Matrices are kept as bf16, or as 8-bit numbers in blocks of 32 sharing one
//! scale (half the memory) that are expanded to bf16 just before each matrix multiply.

use crate::cuda::{Buf, DevPtr, Gpu};
use crate::safetensors::SafeTensors;
use std::cell::Cell;

pub enum Store {
    Bf16(Buf),
    Q8 { q: Buf, s: Buf },
}

/// A linear layer y = x W^T (+ b); W is [n][k] (PyTorch's [out][in]).
pub struct Lin {
    pub n: usize,
    pub k: usize,
    store: Store,
    pub bias: Option<Buf>,
}

impl Lin {
    pub fn bytes(&self) -> usize {
        let w = match &self.store {
            Store::Bf16(b) => b.bytes,
            Store::Q8 { q, s } => q.bytes + s.bytes,
        };
        w + self.bias.as_ref().map_or(0, |b| b.bytes)
    }

    /// bf16 pointer to W; 8-bit weights are expanded into `scratch` first.
    pub fn wptr(&self, g: &Gpu, scratch: &Buf) -> DevPtr {
        match &self.store {
            Store::Bf16(b) => b.ptr,
            Store::Q8 { q, s } => {
                assert!(scratch.bytes >= self.n * self.k * 2, "weight scratch too small");
                g.q8_dequant(q.ptr, s.ptr, scratch.ptr, self.n * self.k);
                scratch.ptr
            }
        }
    }

    /// out = x W^T + b with the given epilogue (see ops.rs). x: bf16 rows [rows][>= k] with row stride ldx.
    #[allow(clippy::too_many_arguments)]
    pub fn run(&self, g: &Gpu, scratch: &Buf, x: DevPtr, ldx: usize, rows: usize, out: DevPtr, ldo: usize, mode: i32, gate: DevPtr, resid: DevPtr) {
        if rows == 0 {
            return;
        }
        let w = self.wptr(g, scratch);
        g.gemm(x, ldx, w, self.k, out, ldo, rows, self.n, self.k, mode, self.bias.as_ref().map_or(0, |b| b.ptr), gate, resid);
    }
}

pub struct Loader<'a> {
    pub st: &'a SafeTensors,
    pub g: &'a Gpu,
    pub q8: bool,
    /// largest matrix (elements), to size the scratch for 8-bit weights
    pub max_elems: Cell<usize>,
    pub total_bytes: Cell<usize>,
}

impl<'a> Loader<'a> {
    pub fn new(st: &'a SafeTensors, g: &'a Gpu, q8: bool) -> Loader<'a> {
        Loader { st, g, q8, max_elems: Cell::new(0), total_bytes: Cell::new(0) }
    }

    /// A linear layer. Several weights are stacked row-wise into one matrix, so one multiply does the work of
    /// several (e.g. q, k and v). Shapes [n, k] or [n, k, 1, 1] (1x1 convolutions). Biases are optional.
    pub fn lin(&self, names: &[String], bias: bool) -> Result<Lin, String> {
        let mut data: Vec<u16> = Vec::new();
        let mut bdata: Vec<f32> = Vec::new();
        let (mut n, mut k) = (0usize, 0usize);
        for nm in names {
            let t = self.st.get(nm)?;
            let (ni, ki) = match t.shape.as_slice() {
                [a, b] => (*a, *b),
                [a, b, 1, 1] => (*a, *b),
                s => return Err(format!("weight '{}' has shape {:?}, expected a matrix", nm, s)),
            };
            if k != 0 && ki != k {
                return Err(format!("weight '{}' has {} inputs, expected {}", nm, ki, k));
            }
            k = ki;
            n += ni;
            data.extend(self.st.bf16(nm)?);
            if bias {
                let bn = nm.strip_suffix(".weight").ok_or_else(|| format!("'{}' does not end in .weight", nm))?.to_string() + ".bias";
                let b = self.st.f32(&bn)?;
                if b.len() != ni {
                    return Err(format!("bias '{}' has {} values, expected {}", bn, b.len(), ni));
                }
                bdata.extend(b);
            }
        }
        let g = self.g;
        let raw = Buf::upload(&data)?;
        let store = if self.q8 && k % 32 == 0 {
            let q = Buf::new(n * k)?;
            let s = Buf::new(n * k / 32 * 4)?;
            g.q8_quant(raw.ptr, q.ptr, s.ptr, n * k);
            g.sync();
            Store::Q8 { q, s }
        } else {
            Store::Bf16(raw)
        };
        let bias = if bias { Some(Buf::upload(&bdata)?) } else { None };
        let l = Lin { n, k, store, bias };
        self.max_elems.set(self.max_elems.get().max(n * k));
        self.total_bytes.set(self.total_bytes.get() + l.bytes());
        Ok(l)
    }

    pub fn lin1(&self, name: &str, bias: bool) -> Result<Lin, String> {
        self.lin(&[name.to_string()], bias)
    }

    /// A vector as f32 (biases, group-norm scales).
    pub fn f32v(&self, name: &str, expect: usize) -> Result<Buf, String> {
        let v = self.st.f32(name)?;
        if v.len() != expect {
            return Err(format!("'{}' has {} values, expected {}", name, v.len(), expect));
        }
        self.total_bytes.set(self.total_bytes.get() + v.len() * 4);
        Buf::upload(&v)
    }

    /// A vector as bf16 (RMSNorm weights).
    pub fn bf16v(&self, name: &str, expect: usize) -> Result<Buf, String> {
        let v = self.st.bf16(name)?;
        if v.len() != expect {
            return Err(format!("'{}' has {} values, expected {}", name, v.len(), expect));
        }
        self.total_bytes.set(self.total_bytes.get() + v.len() * 2);
        Buf::upload(&v)
    }

    /// Scratch buffer big enough to expand the largest 8-bit matrix (tiny when everything is bf16).
    pub fn scratch(&self) -> Result<Buf, String> {
        Buf::new(if self.q8 { self.max_elems.get() * 2 } else { 256 })
    }
}
