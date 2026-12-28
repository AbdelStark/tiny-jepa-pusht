use crate::fixedpoint::{pixel_to_act, relu, requantize, round_div, sat_action, sat_i16};
use crate::format::Model;

pub fn image_to_chw(image: &[u8], img_size: usize) -> Result<Vec<i32>, String> {
    let expected = img_size * img_size * 3;
    if image.len() != expected {
        return Err(format!("expected {expected} RGB bytes, got {}", image.len()));
    }
    let mut out = vec![0i32; expected];
    for y in 0..img_size {
        for x in 0..img_size {
            for c in 0..3 {
                let hwc = (y * img_size + x) * 3 + c;
                let chw = c * img_size * img_size + y * img_size + x;
                out[chw] = pixel_to_act(image[hwc]);
            }
        }
    }
    Ok(out)
}

pub fn conv2d(
    inp: &[i32],
    in_c: usize,
    in_h: usize,
    in_w: usize,
    weight: &[i8],
    weight_shape: &[usize],
    bias: &[i32],
    multiplier: i32,
    shift: u32,
    stride: usize,
    pad: usize,
    apply_relu: bool,
) -> Result<(Vec<i32>, usize, usize, usize), String> {
    if weight_shape.len() != 4 {
        return Err("conv weight must be 4D".into());
    }
    let out_c = weight_shape[0];
    let w_in = weight_shape[1];
    let kh = weight_shape[2];
    let kw = weight_shape[3];
    if w_in != in_c {
        return Err("conv channel mismatch".into());
    }
    let out_h = (in_h + 2 * pad - kh) / stride + 1;
    let out_w = (in_w + 2 * pad - kw) / stride + 1;
    let mut out = vec![0i32; out_c * out_h * out_w];
    for oc in 0..out_c {
        for oh in 0..out_h {
            for ow in 0..out_w {
                let mut acc = i64::from(bias[oc]);
                for ic in 0..in_c {
                    for ky in 0..kh {
                        let ih = oh as isize * stride as isize + ky as isize - pad as isize;
                        if ih < 0 || ih >= in_h as isize {
                            continue;
                        }
                        for kx in 0..kw {
                            let iw = ow as isize * stride as isize + kx as isize - pad as isize;
                            if iw < 0 || iw >= in_w as isize {
                                continue;
                            }
                            let w_index = ((oc * in_c + ic) * kh + ky) * kw + kx;
                            let i_index = (ic * in_h + ih as usize) * in_w + iw as usize;
                            acc += i64::from(weight[w_index]) * i64::from(inp[i_index]);
                        }
                    }
                }
                let mut value = requantize(acc, multiplier, shift);
                if apply_relu {
                    value = relu(value);
                }
                out[(oc * out_h + oh) * out_w + ow] = value;
            }
        }
    }
    Ok((out, out_c, out_h, out_w))
}

pub fn linear(
    inp: &[i32],
    weight: &[i8],
    weight_shape: &[usize],
    bias: &[i32],
    multiplier: i32,
    shift: u32,
    apply_relu: bool,
) -> Result<Vec<i32>, String> {
    if weight_shape.len() != 2 {
        return Err("linear weight must be 2D".into());
    }
    let out_f = weight_shape[0];
    let in_f = weight_shape[1];
    if inp.len() != in_f {
        return Err("linear shape mismatch".into());
    }
    let mut out = vec![0i32; out_f];
    for o in 0..out_f {
        let mut acc = i64::from(bias[o]);
        for i in 0..in_f {
            acc += i64::from(weight[o * in_f + i]) * i64::from(inp[i]);
        }
        let mut value = requantize(acc, multiplier, shift);
        if apply_relu {
            value = relu(value);
        }
        out[o] = value;
    }
    Ok(out)
}

pub fn global_avg_pool(feat: &[i32], channels: usize, height: usize, width: usize) -> Vec<i32> {
    let denom = (height * width) as i64;
    let mut out = vec![0i32; channels];
    for c in 0..channels {
        let mut total = 0i64;
        for i in 0..(height * width) {
            total += i64::from(feat[c * height * width + i]);
        }
        out[c] = crate::fixedpoint::sat_i16_i64(round_div(total, denom));
    }
    out
}

fn layer_shift(model: &Model, prefix: &str) -> Result<u32, String> {
    let shift = model.scalar_i32(&format!("{prefix}.shift"))?;
    if shift < 0 {
        return Err(format!("{prefix}.shift is negative"));
    }
    Ok(shift as u32)
}

pub fn encode(model: &Model, image: &[u8]) -> Result<Vec<i32>, String> {
    let img_size = model.header.img_size as usize;
    let mut feat = image_to_chw(image, img_size)?;
    let mut channels = 3usize;
    let mut height = img_size;
    let mut width = img_size;
    for index in 0..4 {
        let prefix = format!("enc.conv{index}");
        let weight = model.i8(&format!("{prefix}.w"))?;
        let shape = model.i8_shape(&format!("{prefix}.w"))?;
        let bias = model.i32(&format!("{prefix}.b"))?;
        let multiplier = model.scalar_i32(&format!("{prefix}.mult"))?;
        let shift = layer_shift(model, &prefix)?;
        let (next, out_c, out_h, out_w) = conv2d(
            &feat, channels, height, width, weight, shape, bias, multiplier, shift, 2, 1, true,
        )?;
        feat = next;
        channels = out_c;
        height = out_h;
        width = out_w;
    }
    let pooled = global_avg_pool(&feat, channels, height, width);
    linear(
        &pooled,
        model.i8("enc.fc.w")?,
        model.i8_shape("enc.fc.w")?,
        model.i32("enc.fc.b")?,
        model.scalar_i32("enc.fc.mult")?,
        layer_shift(model, "enc.fc")?,
        false,
    )
}

pub fn predict(model: &Model, latent: &[i32], action_block: &[i32]) -> Result<Vec<i32>, String> {
    let span = model.header.action_span();
    if action_block.len() != span {
        return Err("action block has wrong length".into());
    }
    if latent.len() != model.header.latent_dim as usize {
        return Err("latent has wrong length".into());
    }
    let mut hidden = Vec::with_capacity(latent.len() + span);
    hidden.extend_from_slice(latent);
    for value in action_block {
        hidden.push(sat_i16(*value));
    }
    hidden = linear(
        &hidden,
        model.i8("pred.fc0.w")?,
        model.i8_shape("pred.fc0.w")?,
        model.i32("pred.fc0.b")?,
        model.scalar_i32("pred.fc0.mult")?,
        layer_shift(model, "pred.fc0")?,
        true,
    )?;
    hidden = linear(
        &hidden,
        model.i8("pred.fc1.w")?,
        model.i8_shape("pred.fc1.w")?,
        model.i32("pred.fc1.b")?,
        model.scalar_i32("pred.fc1.mult")?,
        layer_shift(model, "pred.fc1")?,
        true,
    )?;
    let delta = linear(
        &hidden,
        model.i8("pred.fc2.w")?,
        model.i8_shape("pred.fc2.w")?,
        model.i32("pred.fc2.b")?,
        model.scalar_i32("pred.fc2.mult")?,
        layer_shift(model, "pred.fc2")?,
        false,
    )?;
    let mut out = vec![0i32; latent.len()];
    for i in 0..latent.len() {
        out[i] = sat_i16(latent[i] + delta[i]);
    }
    Ok(out)
}

pub fn propose(model: &Model, latent: &[i32], goal: &[i32]) -> Result<Option<Vec<i32>>, String> {
    if !model.header.has_proposal() {
        return Ok(None);
    }
    let mut hidden = Vec::with_capacity(latent.len() + goal.len());
    hidden.extend_from_slice(latent);
    hidden.extend_from_slice(goal);
    hidden = linear(
        &hidden,
        model.i8("prop.fc0.w")?,
        model.i8_shape("prop.fc0.w")?,
        model.i32("prop.fc0.b")?,
        model.scalar_i32("prop.fc0.mult")?,
        layer_shift(model, "prop.fc0")?,
        true,
    )?;
    let raw = linear(
        &hidden,
        model.i8("prop.fc1.w")?,
        model.i8_shape("prop.fc1.w")?,
        model.i32("prop.fc1.b")?,
        model.scalar_i32("prop.fc1.mult")?,
        layer_shift(model, "prop.fc1")?,
        false,
    )?;
    Ok(Some(raw.into_iter().map(sat_action).collect()))
}

pub fn rollout(model: &Model, latent: &[i32], actions: &[i32]) -> Result<Vec<Vec<i32>>, String> {
    let horizon = model.header.horizon as usize;
    let span = model.header.action_span();
    if actions.len() != horizon * span {
        return Err("plan has wrong length".into());
    }
    let mut states = Vec::with_capacity(horizon + 1);
    states.push(latent.to_vec());
    for t in 0..horizon {
        let block = &actions[t * span..(t + 1) * span];
        let next = predict(model, states.last().unwrap(), block)?;
        states.push(next);
    }
    Ok(states)
}

pub fn cost(latent: &[i32], goal: &[i32]) -> i64 {
    let mut total = 0i64;
    for i in 0..latent.len() {
        let diff = i64::from(latent[i]) - i64::from(goal[i]);
        total += diff * diff;
    }
    total
}
