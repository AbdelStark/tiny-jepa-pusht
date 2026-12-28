//! `.jepa` v2 container: 128-byte header, tensor directory, payload. Little-endian.

use crate::fixedpoint::{round_div, MAX_SHIFT, MULT_BITS};
use crate::sha256::sha256_parts;
pub const MAX_FILE: usize = 2 << 20;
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
        if self.elites < 2
            || self.elites > self.samples
            || self.samples > 1024
            || self.iters > 64
            || self.samples * self.iters > 16384
            || self.min_std == 0
            || self.init_std < self.min_std
        {
            return Err("E_INPUT invalid CEM budget".into());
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
pub(crate) struct Tensor {
    pub shape: Vec<usize>,
    pub data: Vec<i32>,
}

pub(crate) struct Container {
    pub header: Header,
    pub tensors: HashMap<String, Tensor>,
}

fn u16_at(raw: &[u8], at: usize) -> u16 {
    u16::from_le_bytes([raw[at], raw[at + 1]])
}
fn u32_at(raw: &[u8], at: usize) -> u32 {
    u32::from_le_bytes([raw[at], raw[at + 1], raw[at + 2], raw[at + 3]])
}

struct Entry<'a> {
    shape: Vec<usize>,
    dtype: u8,
    blob: &'a [u8],
    count: usize,
}

type Directory<'a> = HashMap<&'a str, Entry<'a>>;

fn directory<'a>(slots: &'a [u8], payload: &'a [u8]) -> Result<Directory<'a>, String> {
    let mut entries = Directory::new();
    let mut spans = Vec::new();
    for slot in slots.as_chunks::<ENTRY_BYTES>().0 {
        let end = slot[..NAME_BYTES]
            .iter()
            .position(|&b| b == 0)
            .ok_or("E_FORMAT name")?;
        let rank = usize::from(slot[24]);
        if end == 0
            || !slot[..end].is_ascii()
            || slot[end..NAME_BYTES]
                .iter()
                .chain(&slot[42..])
                .any(|&v| v != 0)
            || !(1..=4).contains(&rank)
        {
            return Err("E_FORMAT directory entry".into());
        }
        let name = std::str::from_utf8(&slot[..end]).map_err(|_| "E_FORMAT name")?;
        let dims: [u16; 4] = std::array::from_fn(|i| u16_at(slot, 26 + i * 2));
        if dims[..rank].contains(&0) || dims[rank..].iter().any(|&v| v != 1) {
            return Err("E_FORMAT dimensions".into());
        }
        let count = dims[..rank]
            .iter()
            .try_fold(1u32, |a, &n| a.checked_mul(u32::from(n)))
            .ok_or("E_FORMAT product")?;
        let dtype = slot[25];
        let size = match dtype {
            0 => count,
            1 => count.div_ceil(2),
            2 => count.checked_mul(4).ok_or("E_FORMAT size")?,
            _ => return Err("E_FORMAT dtype".into()),
        };
        let start = u32_at(slot, 34);
        let stop = start.checked_add(size).ok_or("E_FORMAT extent")?;
        if size != u32_at(slot, 38) || stop as usize > payload.len() {
            return Err("E_FORMAT extent".into());
        }
        let shape = dims[..rank].iter().map(|&v| v as usize).collect();
        let blob = &payload[start as usize..stop as usize];
        if entries
            .insert(
                name,
                Entry {
                    shape,
                    dtype,
                    blob,
                    count: count as usize,
                },
            )
            .is_some()
        {
            return Err("E_FORMAT duplicate".into());
        }
        spans.push((start, stop));
    }
    spans.sort_unstable();
    let mut cursor = 0;
    for (start, stop) in spans {
        if start != cursor {
            return Err("E_FORMAT partition".into());
        }
        cursor = stop;
    }
    if cursor as usize != payload.len() {
        return Err("E_FORMAT partition".into());
    }
    Ok(entries)
}

fn inventory(entries: &Directory<'_>, header: &Header) -> Result<(), String> {
    let width = |name: &str, max: usize| {
        entries
            .get(name)
            .and_then(|v| v.shape.first().copied())
            .filter(|v| (1..=max).contains(v))
            .ok_or("E_FORMAT width")
    };
    let check = |key: &str, dtype: u8, shape: &[usize]| -> Result<(), String> {
        if !entries
            .get(key)
            .is_some_and(|e| e.dtype == dtype && e.shape == shape)
        {
            return Err("E_FORMAT inventory".into());
        }
        Ok(())
    };
    let layer = |name: &str, shape: &[usize]| -> Result<(), String> {
        check(&format!("{name}.w"), (header.flags & 1) as u8, shape)?;
        check(&format!("{name}.b"), 2, &shape[..1])?;
        check(&format!("{name}.mult"), 2, &shape[..1])?;
        check(&format!("{name}.shift"), 2, &[1])
    };
    let mut c = 3;
    for i in 0..4 {
        let out = width(&format!("enc.conv{i}.w"), 128)?;
        layer(&format!("enc.conv{i}"), &[out, c, 3, 3])?;
        c = out;
    }
    let d = header.latent_dim;
    let h = width("pred.fc0.w", 512)?;
    layer("enc.fc", &[d, 16 * c])?;
    layer("pred.fc0", &[h, d + 10])?;
    layer("pred.fc1", &[h, h])?;
    layer("pred.fc2", &[d, h])?;
    if header.has_proposal() {
        let p = width("prop.fc0.w", 256)?;
        layer("prop.fc0", &[p, 2 * d])?;
        layer("prop.fc1", &[50, p])?;
    }
    check("pred.act.mult", 2, &[1])?;
    check("pred.act.shift", 2, &[1])
}

fn decode(name: &str, e: Entry<'_>) -> Result<Tensor, String> {
    let data: Vec<i32> = match e.dtype {
        0 => e.blob.iter().map(|&v| i32::from(v as i8)).collect(),
        1 => {
            if e.count % 2 == 1 && e.blob[e.count / 2] & 0xf0 != 0 {
                return Err("E_FORMAT int4 tail".into());
            }
            (0..e.count)
                .map(|i| {
                    let v = (e.blob[i / 2] >> (4 * (i % 2))) & 15;
                    i32::from((v << 4) as i8 >> 4)
                })
                .collect()
        }
        _ => e
            .blob
            .as_chunks::<4>()
            .0
            .iter()
            .copied()
            .map(i32::from_le_bytes)
            .collect(),
    };
    if (e.dtype == 0 && data.contains(&-128))
        || (e.dtype == 1 && data.contains(&-8))
        || (name.ends_with(".mult") && data.iter().any(|&v| v <= 0 || v >= 1 << MULT_BITS))
        || (name.ends_with(".shift") && !(0..=MAX_SHIFT).contains(&data[0]))
    {
        return Err("E_FORMAT tensor range".into());
    }
    Ok(Tensor {
        shape: e.shape,
        data,
    })
}

pub(crate) fn parse(raw: &[u8]) -> Result<Container, String> {
    if raw.len() > MAX_FILE {
        return Err("E_LIMIT model".into());
    }
    if raw.len() < HEADER_BYTES || &raw[..4] != MAGIC || u16_at(raw, 4) != VERSION {
        return Err("E_FORMAT envelope".into());
    }
    let flags = u16_at(raw, 6);
    let count = usize::from(u16_at(raw, 72));
    let payload_at = HEADER_BYTES + count * ENTRY_BYTES;
    if flags & !7 != 0
        || count != if flags & FLAG_PROPOSAL != 0 { 42 } else { 34 }
        || u32_at(raw, 8) as usize != HEADER_BYTES
        || payload_at.checked_add(u32_at(raw, 12) as usize) != Some(raw.len())
    {
        return Err("E_FORMAT envelope".into());
    }
    if sha256_parts(&[&raw[..DIGEST.start], &raw[DIGEST.end..]]) != raw[DIGEST] {
        return Err("E_INTEGRITY model".into());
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
    if header.cem.validate().is_err()
        || raw[78..80].iter().chain(&raw[96..128]).any(|&v| v != 0)
        || !(1..=192).contains(&header.latent_dim)
        || (
            header.img_size,
            header.action_dim,
            header.action_block,
            header.horizon,
        ) != (64, 2, 5, 5)
    {
        return Err("E_FORMAT header".into());
    }
    for (mean, std) in header
        .action_mean_q16
        .into_iter()
        .zip(header.action_std_q16)
    {
        let bound = round_div(32767 * i64::from(std), 8192);
        if std <= 0
            || i32::try_from(i64::from(mean) + bound).is_err()
            || i32::try_from(i64::from(mean) - bound).is_err()
        {
            return Err("E_FORMAT scaler".into());
        }
    }
    let entries = directory(&raw[HEADER_BYTES..payload_at], &raw[payload_at..])?;
    inventory(&entries, &header)?;
    let mut tensors = HashMap::with_capacity(count);
    for (name, entry) in entries {
        tensors.insert(name.to_owned(), decode(name, entry)?);
    }
    Ok(Container { header, tensors })
}

#[cfg(test)]
mod tests {
    use super::*;
    const RAW: &[u8] = include_bytes!("../../fixtures/random.jepa");

    fn resign(bytes: &mut [u8]) {
        let hash = sha256_parts(&[&bytes[..16], &bytes[48..]]);
        bytes[DIGEST].copy_from_slice(&hash);
    }

    #[test]
    fn bounded_container() {
        assert_eq!(parse(RAW).unwrap().tensors.len(), 42);
        for at in [0, 4, 126, 127, 128, 191, 192, RAW.len() - 1] {
            assert!(parse(&RAW[..at]).is_err());
        }
        let mut bytes = RAW.to_vec();
        bytes[114] = 3;
        assert!(parse(&bytes).err().unwrap().starts_with("E_INTEGRITY "));
        for at in [
            6, 48, 50, 52, 54, 56, 60, 78, 96, 128, 152, 153, 154, 158, 162, 166, 170, 192, 220,
            224,
        ] {
            let mut bad = RAW.to_vec();
            bad[at] ^= 0xff;
            resign(&mut bad);
            assert!(
                parse(&bad)
                    .err()
                    .is_some_and(|e| e.starts_with("E_FORMAT ")),
                "byte {at}"
            );
        }
        let mut bad = RAW.to_vec();
        bad[154..162].fill(0xff);
        resign(&mut bad);
        assert!(parse(&bad).is_err());
        assert!(parse(&vec![0; MAX_FILE + 1])
            .err()
            .unwrap()
            .starts_with("E_LIMIT "));
    }
}
