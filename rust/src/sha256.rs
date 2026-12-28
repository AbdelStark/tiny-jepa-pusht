use sha2::{Digest, Sha256};

pub fn sha256_parts(parts: &[&[u8]]) -> [u8; 32] {
    let mut hasher = Sha256::new();
    for part in parts {
        hasher.update(part);
    }
    hasher.finalize().into()
}

/// SHA-256 over the little-endian i16 plan, as lowercase hex.
pub fn plan_hash(actions: &[i16]) -> String {
    let bytes: Vec<u8> = actions.iter().flat_map(|a| a.to_le_bytes()).collect();
    sha256_parts(&[&bytes])
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect()
}
