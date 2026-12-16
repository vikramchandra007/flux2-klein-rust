//! Qwen2/Qwen3 tokenizer (byte-level BPE, as Hugging Face `tokenizers` runs it from tokenizer.json): added tokens
//! are matched first, the rest is split by Qwen's pre-tokenizer pattern, each piece is mapped to byte-level
//! symbols and merged by rank. Prompts are limited to ASCII text so the pattern's Unicode classes reduce to exact
//! ASCII rules (no Unicode tables needed, and no normalisation: NFC leaves ASCII unchanged).

use crate::json::Json;
use std::collections::HashMap;

pub struct Tokenizer {
    vocab: HashMap<String, u32>,
    ranks: HashMap<(String, String), usize>,
    added: Vec<(String, u32)>,
    byte_sym: [char; 256],
    pub pad_id: u32,
}

/// GPT-2's byte -> printable character table used by byte-level BPE.
fn bytes_to_unicode() -> [char; 256] {
    let mut bs: Vec<u32> = (b'!' as u32..=b'~' as u32).chain(0xA1..=0xAC).chain(0xAE..=0xFF).collect();
    let mut cs = bs.clone();
    let mut n = 0;
    for b in 0..256u32 {
        if !bs.contains(&b) {
            bs.push(b);
            cs.push(256 + n);
            n += 1;
        }
    }
    let mut t = ['\0'; 256];
    for (b, c) in bs.iter().zip(cs.iter()) {
        t[*b as usize] = char::from_u32(*c).unwrap();
    }
    t
}

fn is_l(c: u8) -> bool {
    c.is_ascii_alphabetic()
}
fn is_n(c: u8) -> bool {
    c.is_ascii_digit()
}
/// \s as Oniguruma sees ASCII: space, \t, \n, \v, \f, \r.
fn is_s(c: u8) -> bool {
    matches!(c, b' ' | b'\t' | b'\n' | 0x0B | 0x0C | b'\r')
}
fn is_nl(c: u8) -> bool {
    c == b'\r' || c == b'\n'
}
fn is_other(c: u8) -> bool {
    !is_s(c) && !is_l(c) && !is_n(c)
}

/// End of the piece starting at i, for the pattern
/// (?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+
/// with leftmost-first alternation and backtracking, as Oniguruma matches it.
fn piece_end(s: &[u8], i: usize) -> usize {
    let n = s.len();
    let c = s[i];
    // 1. contractions
    if c == b'\'' {
        for suf in ["s", "t", "re", "ve", "m", "ll", "d"] {
            let e = i + 1 + suf.len();
            if e <= n && s[i + 1..e].eq_ignore_ascii_case(suf.as_bytes()) {
                return e;
            }
        }
    }
    // 2. one optional non-letter/digit/newline character, then letters
    let mut j = i;
    if !is_l(c) && !is_n(c) && !is_nl(c) && i + 1 < n && is_l(s[i + 1]) {
        j = i + 1;
    }
    if is_l(s[j]) {
        let mut k = j;
        while k < n && is_l(s[k]) {
            k += 1;
        }
        return k;
    }
    // 3. one digit
    if is_n(c) {
        return i + 1;
    }
    // 4. optional space, then symbols, then newlines
    let mut j = i;
    if c == b' ' && i + 1 < n && is_other(s[i + 1]) {
        j = i + 1;
    }
    if is_other(s[j]) {
        let mut k = j;
        while k < n && is_other(s[k]) {
            k += 1;
        }
        while k < n && is_nl(s[k]) {
            k += 1;
        }
        return k;
    }
    // whitespace run [i, k)
    let mut k = i;
    while k < n && is_s(s[k]) {
        k += 1;
    }
    if k > i {
        // 5. whitespace ending in newlines: up to and including the last newline of the run
        if let Some(p) = (i..k).rev().find(|&p| is_nl(s[p])) {
            return p + 1;
        }
        // 6. whitespace not followed by a non-space: all of it at the end, else all but the last
        if k == n {
            return k;
        }
        if k - i >= 2 {
            return k - 1;
        }
        // 7. any whitespace
        return k;
    }
    i + 1
}

/// Splits text (ASCII) into pre-tokenizer pieces.
pub fn pieces(s: &[u8]) -> Vec<&[u8]> {
    let mut v = Vec::new();
    let mut i = 0;
    while i < s.len() {
        let e = piece_end(s, i);
        v.push(&s[i..e]);
        i = e;
    }
    v
}

impl Tokenizer {
    /// Loads tokenizer.json (and the pad token name from tokenizer_config.json when given).
    pub fn load(tokenizer_json: &str, tokenizer_config: Option<&str>) -> Result<Tokenizer, String> {
        let j = Json::parse_file(tokenizer_json)?;
        let model = j.get("model").ok_or("tokenizer.json: no model")?;
        if model.get("type").and_then(|t| t.as_str()) != Some("BPE") {
            return Err("tokenizer.json: not a BPE model".into());
        }
        let mut vocab = HashMap::new();
        for (k, v) in model.get("vocab").and_then(|v| v.as_obj()).ok_or("tokenizer.json: no vocab")? {
            vocab.insert(k.clone(), v.as_usize().ok_or("tokenizer.json: bad vocab id")? as u32);
        }
        let mut ranks = HashMap::new();
        for (r, m) in model.get("merges").and_then(|v| v.as_arr()).ok_or("tokenizer.json: no merges")?.iter().enumerate() {
            let pair = match m {
                Json::Str(s) => {
                    let (a, b) = s.split_once(' ').ok_or("tokenizer.json: bad merge")?;
                    (a.to_string(), b.to_string())
                }
                Json::Arr(a) if a.len() == 2 => (a[0].as_str().ok_or("bad merge")?.to_string(), a[1].as_str().ok_or("bad merge")?.to_string()),
                _ => return Err("tokenizer.json: bad merge".into()),
            };
            ranks.entry(pair).or_insert(r);
        }
        let mut added = Vec::new();
        if let Some(a) = j.get("added_tokens").and_then(|v| v.as_arr()) {
            for t in a {
                let content = t.get("content").and_then(|c| c.as_str()).ok_or("tokenizer.json: bad added token")?;
                let id = t.get("id").and_then(|c| c.as_usize()).ok_or("tokenizer.json: bad added token")? as u32;
                added.push((content.to_string(), id));
            }
        }
        added.sort_by(|a, b| b.0.len().cmp(&a.0.len())); // longest first
        let pad_name = match tokenizer_config {
            Some(p) if std::path::Path::new(p).exists() => {
                let c = Json::parse_file(p)?;
                match c.get("pad_token") {
                    Some(Json::Str(s)) => s.clone(),
                    Some(o) => o.get("content").and_then(|x| x.as_str()).unwrap_or("<|endoftext|>").to_string(),
                    None => "<|endoftext|>".into(),
                }
            }
            _ => "<|endoftext|>".into(),
        };
        let pad_id = added.iter().find(|a| a.0 == pad_name).map(|a| a.1).or_else(|| vocab.get(&pad_name).cloned()).ok_or(format!("pad token {} not found", pad_name))?;
        Ok(Tokenizer { vocab, ranks, added, byte_sym: bytes_to_unicode(), pad_id })
    }

    fn bpe(&self, piece: &[u8], out: &mut Vec<u32>) -> Result<(), String> {
        let mut syms: Vec<String> = piece.iter().map(|&b| self.byte_sym[b as usize].to_string()).collect();
        loop {
            let mut best: Option<(usize, usize)> = None; // (rank, position)
            for i in 0..syms.len().saturating_sub(1) {
                if let Some(&r) = self.ranks.get(&(syms[i].clone(), syms[i + 1].clone())) {
                    if best.map_or(true, |(br, _)| r < br) {
                        best = Some((r, i));
                    }
                }
            }
            let Some((_, i)) = best else { break };
            let merged = format!("{}{}", syms[i], syms[i + 1]);
            // merge every non-overlapping occurrence of this pair, left to right
            let (a, b) = (syms[i].clone(), syms[i + 1].clone());
            let mut next = Vec::with_capacity(syms.len());
            let mut k = 0;
            while k < syms.len() {
                if k + 1 < syms.len() && syms[k] == a && syms[k + 1] == b {
                    next.push(merged.clone());
                    k += 2;
                } else {
                    next.push(syms[k].clone());
                    k += 1;
                }
            }
            syms = next;
        }
        for s in syms {
            out.push(*self.vocab.get(&s).ok_or(format!("symbol {:?} not in the vocabulary", s))?);
        }
        Ok(())
    }

    /// Token ids for a text: added tokens (e.g. <|im_start|>) first, BPE for the rest.
    pub fn encode(&self, text: &str) -> Result<Vec<u32>, String> {
        if !text.is_ascii() {
            return Err("prompts must be plain ASCII text".into());
        }
        let s = text.as_bytes();
        let mut ids = Vec::new();
        let mut seg_start = 0;
        let mut i = 0;
        let flush = |a: usize, b: usize, ids: &mut Vec<u32>| -> Result<(), String> {
            for p in pieces(&s[a..b]) {
                self.bpe(p, ids)?;
            }
            Ok(())
        };
        while i < s.len() {
            if let Some((content, id)) = self.added.iter().find(|(c, _)| s[i..].starts_with(c.as_bytes())) {
                flush(seg_start, i, &mut ids)?;
                ids.push(*id);
                i += content.len();
                seg_start = i;
            } else {
                i += 1;
            }
        }
        flush(seg_start, s.len(), &mut ids)?;
        Ok(ids)
    }

    /// FLUX.2 [klein]'s prompt format (Qwen3 chat template, one user message, thinking disabled), padded on the
    /// right to `len` with the pad token. Returns (ids, number of real tokens).
    pub fn klein_prompt(&self, prompt: &str, len: usize) -> Result<(Vec<u32>, usize), String> {
        let text = format!("<|im_start|>user\n{}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n", prompt);
        let mut ids = self.encode(&text)?;
        ids.truncate(len);
        let n = ids.len();
        ids.resize(len, self.pad_id);
        Ok((ids, n))
    }
}
