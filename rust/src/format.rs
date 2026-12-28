//! `.jepa` v2 container: 128-byte header, tensor directory, payload. Little-endian.

use crate::sha256::sha256_parts;
use std::collections::HashMap;

pub const MAGIC: &[u8; 4] = b"JEPA";
pub const VERSION: u16 = 2;
pub const HEADER_BYTES: usize = 128;
pub const ENTRY_BYTES: usize = 64;
const NAME_BYTES: usize = 24;
const DIGEST: std::ops::Range<usize> = 16..48;

pub const FLAG_PROPOSAL: u16 = 2;
pub const FLAG_SMOKE: u16 = 4;

#[derive(Clone, Debug)]
pub struct Header {
    pub flags: u16,
    pub img_size: usize,
    pub latent_dim: usize,
    pub action_dim: usize,
    pub action_block: usize,
    pub horizon: usize,
    pub cem: CemConfig,
    pub cem_seed: u64,
    /// Environment action = mean + std * q / 8192, with mean and std in Q16.
    pub action_mean_q16: [i32; 2],
    pub action_std_q16: [i32; 2],
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CemConfig {
    pub samples: usize,
    pub elites: usize,
    pub iters: usize,
    pub init_std: u16,
    pub min_std: u16,
}

impl CemConfig {
    pub fn validate(&self) -> Result<(), String> {
        if self.elites < 2 || self.elites > self.samples {
            return Err("CEM needs 2 <= elites <= samples".into());
        }
        Ok(())
    }
}

impl Header {
    pub fn has_proposal(&self) -> bool {
        self.flags & FLAG_PROPOSAL != 0
    }
    pub fn is_smoke(&self) -> bool {
        self.flags & FLAG_SMOKE != 0
    }
    pub fn action_span(&self) -> usize {
        self.action_dim * self.action_block
    }
    pub fn plan_len(&self) -> usize {
        self.horizon * self.action_span()
    }
}

/// Integer tensor widened to i32; the on-disk dtype only matters for packing.
#[derive(Clone, Debug)]
pub struct Tensor {
    pub shape: Vec<usize>,
    pub data: Vec<i32>,
}

pub struct Container {
    pub header: Header,
    pub tensors: HashMap<String, Tensor>,
}

fn u16_at(raw: &[u8], at: usize) -> u16 {
    u16::from_le_bytes([raw[at], raw[at + 1]])
}
fn u32_at(raw: &[u8], at: usize) -> u32 {
    u32::from_le_bytes([raw[at], raw[at + 1], raw[at + 2], raw[at + 3]])
}

fn decode(dtype: u8, blob: &[u8], count: usize) -> Result<Vec<i32>, String> {
    let expected = match dtype {
        0 => Some(count),
        1 => Some(count.div_ceil(2)),
        2 => count.checked_mul(4),
        _ => return Err(format!("unsupported dtype {dtype}")),
    };
    if expected != Some(blob.len()) {
        return Err("tensor byte count does not match its shape".into());
    }
    Ok(match dtype {
        0 => blob.iter().map(|b| i32::from(*b as i8)).collect(),
        1 => (0..count)
            .map(|i| {
                let nibble = (blob[i / 2] >> (4 * (i % 2))) & 0xF;
                i32::from((nibble << 4) as i8 >> 4)
            })
            .collect(),
        _ => blob
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect(),
    })
}

pub fn parse(raw: &[u8]) -> Result<Container, String> {
    if raw.len() < HEADER_BYTES || &raw[..4] != MAGIC {
        return Err("not a .jepa file".into());
    }
    let version = u16_at(raw, 4);
    if version != VERSION {
        return Err(format!("unsupported .jepa version {version}"));
    }
    if u32_at(raw, 8) as usize != HEADER_BYTES {
        return Err("unexpected header size".into());
    }
    let count = u16_at(raw, 72) as usize;
    let payload_at = HEADER_BYTES + count * ENTRY_BYTES;
    if payload_at.checked_add(u32_at(raw, 12) as usize) != Some(raw.len()) {
        return Err("declared size does not match file length".into());
    }
    if sha256_parts(&[&raw[..DIGEST.start], &raw[DIGEST.end..]]) != raw[DIGEST] {
        return Err("SHA-256 mismatch".into());
    }

    let i32_at = |at| u32_at(raw, at) as i32;
    let header = Header {
        flags: u16_at(raw, 6),
        img_size: u16_at(raw, 48) as usize,
        latent_dim: u16_at(raw, 50) as usize,
        action_dim: u16_at(raw, 52) as usize,
        action_block: u16_at(raw, 54) as usize,
        horizon: u16_at(raw, 56) as usize,
        cem: CemConfig {
            samples: u16_at(raw, 58) as usize,
            elites: u16_at(raw, 60) as usize,
            iters: u16_at(raw, 62) as usize,
            init_std: u16_at(raw, 74),
            min_std: u16_at(raw, 76),
        },
        cem_seed: u64::from(u32_at(raw, 64)) | u64::from(u32_at(raw, 68)) << 32,
        action_mean_q16: [i32_at(80), i32_at(84)],
        action_std_q16: [i32_at(88), i32_at(92)],
    };
    header.cem.validate()?;
    if header.action_dim != 2 {
        return Err("action_dim must be 2".into());
    }

    let payload = &raw[payload_at..];
    let mut tensors = HashMap::with_capacity(count);
    for entry in raw[HEADER_BYTES..payload_at].as_chunks::<ENTRY_BYTES>().0 {
        let end = entry[..NAME_BYTES]
            .iter()
            .position(|b| *b == 0)
            .unwrap_or(NAME_BYTES);
        let name = std::str::from_utf8(&entry[..end]).map_err(|_| "tensor name is not UTF-8")?;
        let ndim = entry[24] as usize;
        if ndim == 0 || ndim > 4 {
            return Err(format!("{name}: invalid ndim"));
        }
        let shape: Vec<usize> = (0..ndim)
            .map(|i| u16_at(entry, 26 + 2 * i) as usize)
            .collect();
        let numel = shape
            .iter()
            .try_fold(1usize, |acc, d| acc.checked_mul(*d))
            .ok_or_else(|| format!("{name}: shape overflow"))?;
        let start = u32_at(entry, 34) as usize;
        let blob = start
            .checked_add(u32_at(entry, 38) as usize)
            .and_then(|stop| payload.get(start..stop))
            .ok_or_else(|| format!("{name}: outside payload"))?;
        let data = decode(entry[25], blob, numel).map_err(|e| format!("{name}: {e}"))?;
        if tensors
            .insert(name.to_string(), Tensor { shape, data })
            .is_some()
        {
            return Err(format!("{name}: duplicate tensor"));
        }
    }
    Ok(Container { header, tensors })
}
