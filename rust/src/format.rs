use crate::pack::unpack_i4;
use crate::sha256::sha256;
use std::collections::HashMap;

pub const MAGIC: &[u8; 4] = b"JEPA";
pub const VERSION: u16 = 1;
pub const HEADER_BYTES: usize = 128;
pub const TENSOR_ENTRY_BYTES: usize = 64;
pub const NAME_BYTES: usize = 24;
pub const FLAG_INT4: u16 = 1;
pub const FLAG_PROPOSAL: u16 = 2;
pub const FLAG_SMOKE: u16 = 4;
pub const DTYPE_I8: u8 = 0;
pub const DTYPE_I4: u8 = 1;
pub const DTYPE_I32: u8 = 2;

#[derive(Clone, Debug)]
pub struct Header {
    pub flags: u16,
    pub img_size: u16,
    pub latent_dim: u16,
    pub action_dim: u16,
    pub action_block: u16,
    pub horizon: u16,
    pub cem_samples: u16,
    pub cem_elites: u16,
    pub cem_iters: u16,
    pub cem_seed: u64,
    pub pred_hidden: u16,
    pub prop_hidden: u16,
    pub channels: [u16; 4],
    pub payload_sha256: [u8; 32],
}

impl Header {
    pub fn has_proposal(&self) -> bool {
        self.flags & FLAG_PROPOSAL != 0
    }

    pub fn is_smoke(&self) -> bool {
        self.flags & FLAG_SMOKE != 0
    }

    pub fn action_span(&self) -> usize {
        self.action_dim as usize * self.action_block as usize
    }
}

#[derive(Clone, Debug)]
pub enum TensorData {
    I8 { shape: Vec<usize>, data: Vec<i8> },
    I32 { shape: Vec<usize>, data: Vec<i32> },
}

#[derive(Clone, Debug)]
pub struct Model {
    pub header: Header,
    pub tensors: HashMap<String, TensorData>,
    pub raw_len: usize,
}

impl Model {
    pub fn i8(&self, name: &str) -> Result<&[i8], String> {
        match self.tensors.get(name) {
            Some(TensorData::I8 { data, .. }) => Ok(data),
            Some(_) => Err(format!("{name} is not int8/int4")),
            None => Err(format!("missing tensor {name}")),
        }
    }

    pub fn i8_shape(&self, name: &str) -> Result<&[usize], String> {
        match self.tensors.get(name) {
            Some(TensorData::I8 { shape, .. }) => Ok(shape),
            Some(_) => Err(format!("{name} is not int8/int4")),
            None => Err(format!("missing tensor {name}")),
        }
    }

    pub fn i32(&self, name: &str) -> Result<&[i32], String> {
        match self.tensors.get(name) {
            Some(TensorData::I32 { data, .. }) => Ok(data),
            Some(_) => Err(format!("{name} is not int32")),
            None => Err(format!("missing tensor {name}")),
        }
    }

    pub fn scalar_i32(&self, name: &str) -> Result<i32, String> {
        let data = self.i32(name)?;
        data.first()
            .copied()
            .ok_or_else(|| format!("{name} is empty"))
    }
}

fn read_u16(raw: &[u8], offset: usize) -> u16 {
    u16::from_le_bytes([raw[offset], raw[offset + 1]])
}

fn read_u32(raw: &[u8], offset: usize) -> u32 {
    u32::from_le_bytes([
        raw[offset],
        raw[offset + 1],
        raw[offset + 2],
        raw[offset + 3],
    ])
}

fn read_u64(raw: &[u8], offset: usize) -> u64 {
    let mut bytes = [0u8; 8];
    bytes.copy_from_slice(&raw[offset..offset + 8]);
    u64::from_le_bytes(bytes)
}

fn read_i32(raw: &[u8], offset: usize) -> i32 {
    i32::from_le_bytes([
        raw[offset],
        raw[offset + 1],
        raw[offset + 2],
        raw[offset + 3],
    ])
}

fn numel(shape: &[usize]) -> usize {
    shape.iter().product()
}

pub fn parse_jepa(raw: &[u8]) -> Result<Model, String> {
    if raw.len() < HEADER_BYTES {
        return Err("truncated .jepa header".into());
    }
    if &raw[0..4] != MAGIC {
        return Err("not a .jepa file".into());
    }
    let version = read_u16(raw, 4);
    if version != VERSION {
        return Err(format!("unsupported .jepa version {version}"));
    }
    let flags = read_u16(raw, 6);
    let header_bytes = read_u32(raw, 8) as usize;
    let payload_bytes = read_u32(raw, 12) as usize;
    if header_bytes != HEADER_BYTES {
        return Err("unexpected header size".into());
    }
    let mut digest = [0u8; 32];
    digest.copy_from_slice(&raw[16..48]);
    let header = Header {
        flags,
        img_size: read_u16(raw, 48),
        latent_dim: read_u16(raw, 50),
        action_dim: read_u16(raw, 52),
        action_block: read_u16(raw, 54),
        horizon: read_u16(raw, 56),
        cem_samples: read_u16(raw, 58),
        cem_elites: read_u16(raw, 60),
        cem_iters: read_u16(raw, 62),
        cem_seed: read_u64(raw, 64),
        pred_hidden: read_u16(raw, 74),
        prop_hidden: read_u16(raw, 76),
        channels: [
            read_u16(raw, 78),
            read_u16(raw, 80),
            read_u16(raw, 82),
            read_u16(raw, 84),
        ],
        payload_sha256: digest,
    };
    let n_tensors = read_u16(raw, 72) as usize;
    let directory_bytes = n_tensors * TENSOR_ENTRY_BYTES;
    let payload_offset = HEADER_BYTES + directory_bytes;
    if raw.len() != payload_offset + payload_bytes {
        return Err("declared .jepa size does not match file length".into());
    }
    let payload = &raw[payload_offset..];
    if sha256(payload) != digest {
        return Err("payload SHA-256 mismatch".into());
    }

    let mut tensors = HashMap::new();
    for index in 0..n_tensors {
        let start = HEADER_BYTES + index * TENSOR_ENTRY_BYTES;
        let entry = &raw[start..start + TENSOR_ENTRY_BYTES];
        let name_end = entry[0..NAME_BYTES]
            .iter()
            .position(|b| *b == 0)
            .unwrap_or(NAME_BYTES);
        let name = String::from_utf8(entry[0..name_end].to_vec())
            .map_err(|_| "tensor name is not utf-8".to_string())?;
        let ndim = entry[NAME_BYTES] as usize;
        let dtype = entry[NAME_BYTES + 1];
        let shape4 = [
            read_u16(entry, NAME_BYTES + 2) as usize,
            read_u16(entry, NAME_BYTES + 4) as usize,
            read_u16(entry, NAME_BYTES + 6) as usize,
            read_u16(entry, NAME_BYTES + 8) as usize,
        ];
        if ndim == 0 || ndim > 4 {
            return Err(format!("tensor {name} has invalid ndim"));
        }
        let shape = shape4[..ndim].to_vec();
        let offset = read_u32(entry, NAME_BYTES + 10) as usize;
        let nbytes = read_u32(entry, NAME_BYTES + 14) as usize;
        if offset + nbytes > payload.len() {
            return Err(format!("tensor {name} exceeds payload"));
        }
        let blob = &payload[offset..offset + nbytes];
        let count = numel(&shape);
        let tensor = match dtype {
            DTYPE_I8 => {
                if nbytes != count {
                    return Err(format!("tensor {name} nbytes mismatch"));
                }
                TensorData::I8 {
                    shape,
                    data: blob.iter().map(|b| *b as i8).collect(),
                }
            }
            DTYPE_I4 => {
                let data = unpack_i4(blob, count)?;
                TensorData::I8 { shape, data }
            }
            DTYPE_I32 => {
                if nbytes != count * 4 {
                    return Err(format!("tensor {name} nbytes mismatch"));
                }
                let mut data = Vec::with_capacity(count);
                for i in 0..count {
                    data.push(read_i32(blob, i * 4));
                }
                TensorData::I32 { shape, data }
            }
            _ => return Err(format!("unsupported dtype {dtype}")),
        };
        tensors.insert(name, tensor);
    }

    Ok(Model {
        header,
        tensors,
        raw_len: raw.len(),
    })
}

pub fn load_jepa(path: &str) -> Result<Model, String> {
    let raw = std::fs::read(path).map_err(|e| e.to_string())?;
    parse_jepa(&raw)
}
