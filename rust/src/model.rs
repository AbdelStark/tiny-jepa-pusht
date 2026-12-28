//! Integer encoder, latent dynamics and proposal network.

use crate::fixedpoint::{requantize, sat_action, sat_i16, MAX_FAN_IN, MAX_SHIFT, MULT_BITS};
use crate::format::{parse, Container, Header};

/// Weighted sum with per-output requantization. Weights are stored widened to i16.
struct Layer {
    outputs: usize,
    fan_in: usize,
    weight: Vec<i16>,
    bias: Vec<i64>,
    mult: Vec<i32>,
    shift: u32,
}

/// 256 products of |i16| * 127 stay below 2^31, so each chunk can use i32 lanes.
#[inline(always)]
fn dot_impl(a: &[i16], b: &[i16]) -> i64 {
    let mut total = 0i64;
    for (ca, cb) in a.chunks(256).zip(b.chunks(256)) {
        let mut acc = 0i32;
        for (x, w) in ca.iter().zip(cb) {
            acc += i32::from(*x) * i32::from(*w);
        }
        total += i64::from(acc);
    }
    total
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn dot_avx2(a: &[i16], b: &[i16]) -> i64 {
    dot_impl(a, b)
}

#[inline]
fn dot(a: &[i16], b: &[i16]) -> i64 {
    #[cfg(target_arch = "x86_64")]
    if std::is_x86_feature_detected!("avx2") {
        // SAFETY: AVX2 support was checked on this line's condition.
        return unsafe { dot_avx2(a, b) };
    }
    dot_impl(a, b)
}

impl Layer {
    fn load(c: &Container, name: &str, outputs: usize, fan_in: usize) -> Result<Self, String> {
        let get = |suffix: &str, len: usize| {
            let key = format!("{name}.{suffix}");
            let t = c
                .tensors
                .get(&key)
                .ok_or_else(|| format!("E_FORMAT missing tensor {key}"))?;
            if t.data.len() != len {
                return Err(format!(
                    "E_FORMAT {key}: expected {len} values, found {}",
                    t.data.len()
                ));
            }
            Ok(&t.data)
        };
        if fan_in > MAX_FAN_IN {
            return Err(format!("E_FORMAT {name}: fan-in {fan_in} is too large"));
        }
        let weight = get("w", outputs * fan_in)?;
        if weight.iter().any(|w| !(-127..=127).contains(w)) {
            return Err(format!("E_FORMAT {name}: weight outside [-127, 127]"));
        }
        let mult = get("mult", outputs)?;
        let shift = get("shift", 1)?[0];
        if mult.iter().any(|m| *m <= 0 || *m >= 1 << MULT_BITS) || !(0..=MAX_SHIFT).contains(&shift)
        {
            return Err(format!(
                "E_FORMAT {name}: requantization parameters out of range"
            ));
        }
        Ok(Self {
            outputs,
            fan_in,
            weight: weight.iter().map(|w| *w as i16).collect(),
            bias: get("b", outputs)?.iter().map(|b| i64::from(*b)).collect(),
            mult: mult.clone(),
            shift: shift as u32,
        })
    }

    #[inline]
    fn unit(&self, x: &[i16], o: usize) -> i16 {
        let row = &self.weight[o * self.fan_in..(o + 1) * self.fan_in];
        requantize(self.bias[o] + dot(x, row), self.mult[o], self.shift)
    }

    fn forward(&self, x: &[i16], out: &mut [i16], relu: bool) {
        for (o, y) in out.iter_mut().enumerate() {
            let v = self.unit(x, o);
            *y = if relu { v.max(0) } else { v };
        }
    }

    /// 3x3 convolution, stride 2, zero padding 1, ReLU. Square CHW input.
    fn conv(&self, x: &[i16], size: usize) -> Vec<i16> {
        let in_c = self.fan_in / 9;
        let out_size = size.div_ceil(2);
        let mut out = vec![0i16; self.outputs * out_size * out_size];
        let mut patch = vec![0i16; self.fan_in];
        for oy in 0..out_size {
            for ox in 0..out_size {
                patch.fill(0);
                for (c, dst) in patch
                    .as_chunks_mut::<9>()
                    .0
                    .iter_mut()
                    .enumerate()
                    .take(in_c)
                {
                    for ky in 0..3 {
                        for kx in 0..3 {
                            let (y, x_) = (oy * 2 + ky, ox * 2 + kx);
                            if (1..=size).contains(&y) && (1..=size).contains(&x_) {
                                dst[ky * 3 + kx] = x[(c * size + y - 1) * size + x_ - 1];
                            }
                        }
                    }
                }
                for o in 0..self.outputs {
                    out[(o * out_size + oy) * out_size + ox] = self.unit(&patch, o).max(0);
                }
            }
        }
        out
    }
}

pub struct Model {
    pub(crate) header: Header,
    pub file_bytes: usize,
    convs: Vec<Layer>,
    fc: Layer,
    action_mult: i32,
    action_shift: u32,
    pred: [Layer; 3],
    prop: Option<[Layer; 2]>,
}

/// Reusable buffers for predictor rollouts.
pub(crate) struct Scratch {
    input: Vec<i16>,
    h0: Vec<i16>,
    h1: Vec<i16>,
    delta: Vec<i16>,
}

impl Model {
    pub fn header(&self) -> &Header {
        &self.header
    }
    pub fn from_bytes(raw: &[u8]) -> Result<Self, String> {
        let c = parse(raw)?;
        let h = c.header.clone();
        let (d, span) = (h.latent_dim, h.action_span());
        let outputs = |name: &str| {
            c.tensors
                .get(&format!("{name}.w"))
                .map(|t| t.shape[0])
                .ok_or_else(|| format!("E_FORMAT missing tensor {name}.w"))
        };
        let mut convs = Vec::new();
        let (mut channels, mut size) = (3, h.img_size);
        for i in 0..4 {
            let name = format!("enc.conv{i}");
            let out = outputs(&name)?;
            convs.push(Layer::load(&c, &name, out, channels * 9)?);
            (channels, size) = (out, size.div_ceil(2));
        }
        let fc = Layer::load(&c, "enc.fc", d, channels * size * size)?;
        let (p0, p1) = (outputs("pred.fc0")?, outputs("pred.fc1")?);
        let pred = [
            Layer::load(&c, "pred.fc0", p0, d + span)?,
            Layer::load(&c, "pred.fc1", p1, p0)?,
            Layer::load(&c, "pred.fc2", d, p1)?,
        ];
        let prop = if h.has_proposal() {
            let hidden = outputs("prop.fc0")?;
            Some([
                Layer::load(&c, "prop.fc0", hidden, 2 * d)?,
                Layer::load(&c, "prop.fc1", h.plan_len(), hidden)?,
            ])
        } else {
            None
        };
        let scalar = |name: &str, max: i32| {
            c.tensors
                .get(name)
                .and_then(|t| t.data.first().copied())
                .filter(|v| (0..=max).contains(v))
                .ok_or_else(|| format!("E_FORMAT missing or invalid {name}"))
        };
        Ok(Self {
            action_mult: scalar("pred.act.mult", (1 << MULT_BITS) - 1)?,
            action_shift: scalar("pred.act.shift", MAX_SHIFT)? as u32,
            file_bytes: raw.len(),
            header: h,
            convs,
            fc,
            pred,
            prop,
        })
    }

    /// Latent of an RGB uint8 HWC image.
    pub fn encode(&self, image: &[u8]) -> Result<Vec<i16>, String> {
        let size = self.header.img_size;
        if image.len() != size * size * 3 {
            return Err(format!(
                "E_INPUT expected {} RGB bytes, got {}",
                size * size * 3,
                image.len()
            ));
        }
        let mut feat = vec![0i16; image.len()];
        for (i, rgb) in image.as_chunks::<3>().0.iter().enumerate() {
            for (c, p) in rgb.iter().enumerate() {
                feat[c * size * size + i] = 2 * i16::from(*p) - 255;
            }
        }
        let mut side = size;
        for conv in &self.convs {
            feat = conv.conv(&feat, side);
            side = side.div_ceil(2);
        }
        let mut z = vec![0i16; self.header.latent_dim];
        self.fc.forward(&feat, &mut z, false);
        Ok(z)
    }

    pub(crate) fn scratch(&self) -> Scratch {
        Scratch {
            input: vec![0; self.pred[0].fan_in],
            h0: vec![0; self.pred[0].outputs],
            h1: vec![0; self.pred[1].outputs],
            delta: vec![0; self.header.latent_dim],
        }
    }

    /// z <- sat(z + f(z, action block))
    #[inline]
    pub(crate) fn step(&self, z: &mut [i16], block: &[i16], s: &mut Scratch) {
        let d = z.len();
        s.input[..d].copy_from_slice(z);
        for (x, a) in s.input[d..].iter_mut().zip(block) {
            *x = requantize(i64::from(*a), self.action_mult, self.action_shift);
        }
        self.pred[0].forward(&s.input, &mut s.h0, true);
        self.pred[1].forward(&s.h0, &mut s.h1, true);
        self.pred[2].forward(&s.h1, &mut s.delta, false);
        for (x, dx) in z.iter_mut().zip(&s.delta) {
            *x = sat_i16(i64::from(*x) + i64::from(*dx));
        }
    }

    /// Latents after 0..=horizon action blocks, concatenated.
    pub(crate) fn rollout(&self, start: &[i16], plan: &[i16]) -> Vec<i16> {
        let (mut z, mut s) = (start.to_vec(), self.scratch());
        let mut out = z.clone();
        for block in plan.chunks_exact(self.header.action_span()) {
            self.step(&mut z, block, &mut s);
            out.extend_from_slice(&z);
        }
        out
    }

    pub(crate) fn propose(&self, z: &[i16], goal: &[i16]) -> Option<Vec<i16>> {
        let [fc0, fc1] = self.prop.as_ref()?;
        let mut hidden = vec![0i16; fc0.outputs];
        fc0.forward(&[z, goal].concat(), &mut hidden, true);
        let mut out = vec![0i16; fc1.outputs];
        fc1.forward(&hidden, &mut out, false);
        out.iter_mut().for_each(|a| *a = sat_action(i64::from(*a)));
        Some(out)
    }
}

pub(crate) fn cost(z: &[i16], goal: &[i16]) -> i64 {
    z.iter()
        .zip(goal)
        .map(|(a, b)| {
            let d = i64::from(*a) - i64::from(*b);
            d * d
        })
        .sum()
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn widen_each_partial_dot() {
        for n in [255, 256, 257, 65536] {
            let x = vec![i16::MIN; n];
            for w in [-127i16, 127] {
                assert_eq!(dot(&x, &vec![w; n]), -32768 * i64::from(w) * n as i64);
            }
        }
        assert_eq!(
            cost(&[i16::MIN; 192], &[i16::MAX; 192]),
            192 * 65535i64.pow(2)
        );
    }
}
