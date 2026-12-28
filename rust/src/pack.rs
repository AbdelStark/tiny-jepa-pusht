pub fn unpack_i4(data: &[u8], count: usize) -> Result<Vec<i8>, String> {
    let mut out = Vec::with_capacity(data.len() * 2);
    for byte in data {
        out.push(sign_extend_nibble(byte & 0x0F));
        out.push(sign_extend_nibble((byte >> 4) & 0x0F));
    }
    if count > out.len() {
        return Err("int4 payload shorter than declared tensor".into());
    }
    out.truncate(count);
    Ok(out)
}

fn sign_extend_nibble(nibble: u8) -> i8 {
    if nibble >= 8 {
        (nibble as i8).wrapping_sub(16)
    } else {
        nibble as i8
    }
}
