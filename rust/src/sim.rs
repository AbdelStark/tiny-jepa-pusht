//! Push-T simulator: a port of the parts of Chipmunk2D and of the pygame renderer that
//! `stable_worldmodel`'s `swm/PushT-v1` exercises. A kinematic disc pushes a frictionless
//! T with zero damping retention, so block velocity comes only from contacts.
//!
//! This is floating point and outside the planner's bit-exactness guarantee. Its agreement
//! with pymunk is measured by `python/tests/test_native.py`.
//!
//! Chipmunk2D is MIT licensed, Copyright (c) 2007-2015 Scott Lembcke and Howling Moon Software.

const DT: f64 = 0.01;
const SUBSTEPS: usize = 10;
const ACTION_SCALE: f64 = 100.0;
const KP: f64 = 100.0;
const KV: f64 = 20.0;
const AGENT_RADIUS: f64 = 15.0;
const COG: V = V(0.0, 45.0);
const INV_MASS: f64 = 1.0;
const INV_MOMENT: f64 = 1.0 / 3000.0;
const SLOP: f64 = 0.1;
const COLLISION_BIAS: f64 = 0.001_797_007_443_645_714_3;
const PERSISTENCE: u64 = 3;
const SOLVER_ITERS: usize = 10;
/// Inner faces of the 2 px thick walls at 5 and 506.
const WALL: (f64, f64) = (7.0, 504.0);
const SHAPES: [[V; 4]; 2] = [
    [V(-60.0, 0.0), V(60.0, 0.0), V(60.0, 30.0), V(-60.0, 30.0)],
    [
        V(-15.0, 30.0),
        V(15.0, 30.0),
        V(15.0, 120.0),
        V(-15.0, 120.0),
    ],
];

#[derive(Clone, Copy, Debug, Default, PartialEq)]
struct V(f64, f64);

impl std::ops::Add for V {
    type Output = V;
    fn add(self, o: V) -> V {
        V(self.0 + o.0, self.1 + o.1)
    }
}
impl std::ops::Sub for V {
    type Output = V;
    fn sub(self, o: V) -> V {
        V(self.0 - o.0, self.1 - o.1)
    }
}
impl std::ops::Mul<f64> for V {
    type Output = V;
    fn mul(self, s: f64) -> V {
        V(self.0 * s, self.1 * s)
    }
}
impl V {
    fn dot(self, o: V) -> f64 {
        self.0 * o.0 + self.1 * o.1
    }
    fn cross(self, o: V) -> f64 {
        self.0 * o.1 - self.1 * o.0
    }
    fn perp(self) -> V {
        V(-self.1, self.0)
    }
    fn len(self) -> f64 {
        self.dot(self).sqrt()
    }
    fn rotate(self, a: f64) -> V {
        let (s, c) = a.sin_cos();
        V(self.0 * c - self.1 * s, self.0 * s + self.1 * c)
    }
}

/// One contact against the block. `n` points into the block.
struct Contact {
    key: usize,
    n: V,
    r: V,
    /// Contact-point velocity of the other body.
    v_other: V,
    n_mass: f64,
    bias: f64,
    j_bias: f64,
    jn: f64,
}

#[derive(Clone, Copy, Default)]
struct Cached {
    jn: f64,
    stamp: u64,
}

/// Slots: 2 disc contacts, then 4 walls x 2 shapes x 4 vertices.
const SLOTS: usize = 2 + 32;

#[derive(Clone)]
pub struct Sim {
    agent: V,
    agent_v: V,
    /// Centre of gravity.
    block: V,
    angle: f64,
    v: V,
    w: f64,
    v_bias: V,
    w_bias: f64,
    stamp: u64,
    cache: [Cached; SLOTS],
}

impl Default for Sim {
    fn default() -> Self {
        Self::new()
    }
}

fn closest_on_segment(p: V, a: V, b: V) -> V {
    let d = b - a;
    a + d * ((p - a).dot(d) / d.dot(d)).clamp(0.0, 1.0)
}

fn world_shape(shape: usize, origin: V, angle: f64) -> [V; 4] {
    SHAPES[shape].map(|v| origin + v.rotate(angle))
}

impl Sim {
    pub fn new() -> Self {
        let mut sim = Self {
            agent: V(256.0, 400.0),
            agent_v: V::default(),
            block: V::default(),
            angle: 0.0,
            v: V::default(),
            w: 0.0,
            v_bias: V::default(),
            w_bias: 0.0,
            stamp: PERSISTENCE,
            cache: [Cached::default(); SLOTS],
        };
        sim.block = V(400.0, 100.0) + COG;
        sim
    }

    fn origin(&self) -> V {
        self.block - COG.rotate(self.angle)
    }

    /// `[agent x, agent y, block x, block y, angle, agent vx, agent vy]`, as in the dataset.
    pub fn state(&self) -> [f64; 7] {
        let o = self.origin();
        let angle = self.angle.rem_euclid(std::f64::consts::TAU);
        [
            self.agent.0,
            self.agent.1,
            o.0,
            o.1,
            angle,
            self.agent_v.0,
            self.agent_v.1,
        ]
    }

    /// Mirrors `PushT._set_state`, including its single settling physics step.
    pub fn set_state(&mut self, s: &[f64; 7]) {
        *self = Self::new();
        self.agent = V(s[0], s[1]);
        self.angle = s[4];
        self.block = V(s[2], s[3]) + COG.rotate(s[4]);
        self.agent_v = V(s[5], s[6]);
        self.physics_step();
    }

    /// One 0.1 s environment step with a relative action.
    pub fn step(&mut self, action: [f64; 2]) {
        let target = self.agent + V(action[0], action[1]) * ACTION_SCALE;
        for _ in 0..SUBSTEPS {
            let acc = (target - self.agent) * KP - self.agent_v * KV;
            self.agent_v = self.agent_v + acc * DT;
            self.physics_step();
        }
    }

    fn contact(&self, key: usize, n: V, point: V, dist: f64, v_other: V) -> Contact {
        let r = point - self.block;
        let rcn = r.cross(n);
        let coef = 1.0 - COLLISION_BIAS.powf(DT);
        let cached = self.cache[key];
        Contact {
            key,
            n,
            r,
            v_other,
            n_mass: 1.0 / (INV_MASS + INV_MOMENT * rcn * rcn),
            bias: -coef * (dist + SLOP).min(0.0) / DT,
            j_bias: 0.0,
            jn: if self.stamp - cached.stamp < PERSISTENCE {
                cached.jn
            } else {
                0.0
            },
        }
    }

    fn collide(&self) -> Vec<Contact> {
        let mut contacts = Vec::new();
        let origin = self.origin();
        for shape in 0..2 {
            let verts = world_shape(shape, origin, self.angle);
            let edges = [0, 1, 2, 3].map(|i| (verts[i], verts[(i + 1) % 4]));
            let outward = edges.map(|(a, b)| {
                let d = b - a;
                V(d.1, -d.0) * (1.0 / d.len())
            });

            // Disc against convex polygon.
            let depth = [0, 1, 2, 3].map(|i| (self.agent - edges[i].0).dot(outward[i]));
            let deepest = (0..4)
                .max_by(|a, b| depth[*a].total_cmp(&depth[*b]))
                .unwrap();
            let (n, d, point) = if depth[deepest] < 0.0 {
                let n = outward[deepest] * -1.0;
                (n, depth[deepest], self.agent + n * depth[deepest])
            } else {
                let point = edges
                    .map(|(a, b)| closest_on_segment(self.agent, a, b))
                    .into_iter()
                    .min_by(|a, b| (*a - self.agent).len().total_cmp(&(*b - self.agent).len()))
                    .unwrap();
                let d = (point - self.agent).len();
                ((point - self.agent) * (1.0 / d.max(1e-12)), d, point)
            };
            if d - AGENT_RADIUS <= 0.0 {
                contacts.push(self.contact(shape, n, point, d - AGENT_RADIUS, self.agent_v));
            }

            // Walls: the polygon edge facing the wall contributes its penetrating vertices.
            for (wall, n) in [V(1.0, 0.0), V(0.0, 1.0), V(-1.0, 0.0), V(0.0, -1.0)]
                .into_iter()
                .enumerate()
            {
                let offset = if wall < 2 { WALL.0 } else { -WALL.1 };
                let edge = (0..4)
                    .min_by(|a, b| outward[*a].dot(n).total_cmp(&outward[*b].dot(n)))
                    .unwrap();
                for i in [edge, (edge + 1) % 4] {
                    let dist = verts[i].dot(n) - offset;
                    if dist <= 0.0 {
                        let key = 2 + wall * 8 + shape * 4 + i;
                        contacts.push(self.contact(key, n, verts[i], dist, V::default()));
                    }
                }
            }
        }
        contacts
    }

    fn physics_step(&mut self) {
        self.agent = self.agent + self.agent_v * DT;
        self.block = self.block + (self.v + self.v_bias) * DT;
        self.angle += (self.w + self.w_bias) * DT;
        self.v_bias = V::default();
        self.w_bias = 0.0;

        let mut contacts = self.collide();
        // Zero damping retention discards block velocity every step.
        self.v = V::default();
        self.w = 0.0;
        for c in &contacts {
            if self.cache[c.key].stamp + 1 == self.stamp {
                self.v = self.v + c.n * (c.jn * INV_MASS);
                self.w += INV_MOMENT * c.r.cross(c.n * c.jn);
            }
        }
        for _ in 0..SOLVER_ITERS {
            for c in &mut contacts {
                let vb = (self.v_bias + c.r.perp() * self.w_bias).dot(c.n);
                let vn = (self.v + c.r.perp() * self.w - c.v_other).dot(c.n);
                let j_bias = (c.j_bias + (c.bias - vb) * c.n_mass).max(0.0);
                let jn = (c.jn - vn * c.n_mass).max(0.0);
                let (db, dn) = (j_bias - c.j_bias, jn - c.jn);
                c.j_bias = j_bias;
                c.jn = jn;
                self.v_bias = self.v_bias + c.n * (db * INV_MASS);
                self.w_bias += INV_MOMENT * c.r.cross(c.n * db);
                self.v = self.v + c.n * (dn * INV_MASS);
                self.w += INV_MOMENT * c.r.cross(c.n * dn);
            }
        }
        for c in &contacts {
            self.cache[c.key] = Cached {
                jn: c.jn,
                stamp: self.stamp,
            };
        }
        self.stamp += 1;
    }
}

/// LeWM's success rule: joint agent+block position error < 20 px and angle error < 20 degrees.
pub fn success(state: &[f64; 7], goal: &[f64; 7]) -> bool {
    let pos: f64 = (0..4)
        .map(|i| (state[i] - goal[i]).powi(2))
        .sum::<f64>()
        .sqrt();
    let turn = (state[4] - goal[4]).abs().rem_euclid(std::f64::consts::TAU);
    pos < 20.0 && turn.min(std::f64::consts::TAU - turn) < std::f64::consts::PI / 9.0
}

// ---------------------------------------------------------------------------------------
// Renderer

const CANVAS: usize = 512;
const FRAME: usize = 224;
type Rgb = [u8; 3];
const WALL_RGB: Rgb = [211, 211, 211];
const GOAL_RGB: Rgb = [144, 238, 144];
const BLOCK_RGB: Rgb = [119, 136, 153];
const BLOCK_FILL: Rgb = [143, 163, 184];
const AGENT_RGB: Rgb = [65, 105, 225];
const AGENT_FILL: Rgb = [78, 126, 255];

struct Canvas(Vec<Rgb>);

impl Canvas {
    /// Fills pixels in the bounding box for which `inside(pixel centre)` holds.
    fn fill(&mut self, lo: V, hi: V, color: Rgb, inside: impl Fn(V) -> bool) {
        let clamp = |v: f64| v.clamp(0.0, CANVAS as f64 - 1.0) as usize;
        for y in clamp(lo.1.floor())..=clamp(hi.1.ceil()) {
            for x in clamp(lo.0.floor())..=clamp(hi.0.ceil()) {
                if inside(V(x as f64, y as f64)) {
                    self.0[y * CANVAS + x] = color;
                }
            }
        }
    }

    fn polygon(&mut self, verts: &[V; 4], color: Rgb) {
        let (lo, hi) = bounds(verts, 1.0);
        self.fill(lo, hi, color, |p| {
            (0..4).all(|i| {
                let d = verts[(i + 1) % 4] - verts[i];
                (p - verts[i]).dot(V(d.1, -d.0)) <= 0.5 * d.len()
            })
        });
    }

    fn outline(&mut self, verts: &[V; 4], radius: f64, color: Rgb) {
        for i in 0..4 {
            let (a, b) = (verts[i], verts[(i + 1) % 4]);
            let (lo, hi) = bounds(&[a, b], radius + 1.0);
            self.fill(lo, hi, color, |p| {
                (p - closest_on_segment(p, a, b)).len() <= radius
            });
        }
    }

    fn disc(&mut self, c: V, radius: f64, color: Rgb) {
        // pygame discs span [c - r, c + r - 1] and are slightly smaller than the ideal disc.
        let c = c - V(0.5, 0.5);
        let r = V(radius + 1.0, radius + 1.0);
        self.fill(c - r, c + r, color, |p| (p - c).len() <= radius - 0.25);
    }
}

fn bounds(verts: &[V], pad: f64) -> (V, V) {
    let fold = |f: fn(f64, f64) -> f64, init: f64| {
        verts
            .iter()
            .fold(V(init, init), |m, v| V(f(m.0, v.0), f(m.1, v.1)))
    };
    (
        fold(f64::min, 1e9) - V(pad, pad),
        fold(f64::max, -1e9) + V(pad, pad),
    )
}

/// Round half to even, like Python's `round` on pygame coordinates.
fn to_pixel(v: V) -> V {
    V(v.0.round_ties_even(), v.1.round_ties_even())
}

/// RGB frame at `size` x `size`: 512 px canvas, bilinear to 224, then area-averaged,
/// matching the simulator's renderer followed by the student's preprocessing.
pub fn render(state: &[f64; 7], size: usize) -> Vec<u8> {
    let mut c = Canvas(vec![[255; 3]; CANVAS * CANVAS]);
    let goal =
        |shape| world_shape(shape, V(256.0, 256.0), std::f64::consts::FRAC_PI_4).map(to_pixel);
    c.polygon(&goal(0), GOAL_RGB);
    c.polygon(&goal(1), GOAL_RGB);
    let (a, b) = (5.0, 506.0);
    c.outline(&[V(a, a), V(b, a), V(b, b), V(a, b)], 2.0, WALL_RGB);
    let agent = to_pixel(V(state[0], state[1]));
    c.disc(agent, AGENT_RADIUS, AGENT_RGB);
    c.disc(agent, AGENT_RADIUS - 4.0, AGENT_FILL);
    for shape in 0..2 {
        let verts = world_shape(shape, V(state[2], state[3]), state[4]).map(to_pixel);
        c.polygon(&verts, BLOCK_FILL);
        c.outline(&verts, 2.4, BLOCK_RGB);
    }
    downsample(&c.0, size)
}

fn downsample(canvas: &[Rgb], size: usize) -> Vec<u8> {
    let scale = CANVAS as f32 / FRAME as f32;
    let taps: Vec<(usize, f32)> = (0..FRAME)
        .map(|i| {
            let s = (i as f32 + 0.5) * scale - 0.5;
            (s.floor() as usize, s - s.floor())
        })
        .collect();
    let mut frame = vec![[0f32; 3]; FRAME * FRAME];
    for (y, (y0, fy)) in taps.iter().enumerate() {
        for (x, (x0, fx)) in taps.iter().enumerate() {
            let at =
                |dx: usize, dy: usize, k: usize| f32::from(canvas[(y0 + dy) * CANVAS + x0 + dx][k]);
            frame[y * FRAME + x] = [0, 1, 2].map(|k| {
                let top = at(0, 0, k) * (1.0 - fx) + at(1, 0, k) * fx;
                let bottom = at(0, 1, k) * (1.0 - fx) + at(1, 1, k) * fx;
                (top * (1.0 - fy) + bottom * fy).round()
            });
        }
    }
    let ratio = FRAME as f32 / size as f32;
    let cover = |i: usize, o: usize| {
        let (lo, hi) = (o as f32 * ratio, (o + 1) as f32 * ratio);
        ((i + 1) as f32).min(hi) - (i as f32).max(lo)
    };
    let range = |o: usize| {
        let hi = ((o + 1) as f32 * ratio).ceil() as usize;
        ((o as f32 * ratio) as usize, hi.min(FRAME))
    };
    let mut out = Vec::with_capacity(size * size * 3);
    for oy in 0..size {
        for ox in 0..size {
            let mut acc = [0f32; 3];
            for y in range(oy).0..range(oy).1 {
                for x in range(ox).0..range(ox).1 {
                    let w = cover(x, ox) * cover(y, oy);
                    (0..3).for_each(|k| acc[k] += w * frame[y * FRAME + x][k]);
                }
            }
            out.extend(acc.map(|v| (v / (ratio * ratio)).round() as u8));
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    const START: [f64; 7] = [200.0, 200.0, 256.0, 256.0, 0.7, 0.0, 0.0];

    #[test]
    fn untouched_block_stays_put() {
        let mut sim = Sim::new();
        sim.set_state(&[50.0, 50.0, 256.0, 256.0, 0.7, 0.0, 0.0]);
        (0..20).for_each(|_| sim.step([0.0, 0.0]));
        let s = sim.state();
        assert!((s[2] - 256.0).abs() < 1e-9 && (s[4] - 0.7).abs() < 1e-9);
    }

    #[test]
    fn block_stays_inside_walls_when_pushed() {
        let mut sim = Sim::new();
        sim.set_state(&START);
        for t in 0..200 {
            sim.step([0.4, if t % 2 == 0 { 0.3 } else { -0.1 }]);
            let s = sim.state();
            assert!(s.iter().all(|v| v.is_finite()));
            for shape in 0..2 {
                for v in world_shape(shape, V(s[2], s[3]), s[4]) {
                    assert!(
                        v.0 > 0.0 && v.0 < 512.0 && v.1 > 0.0 && v.1 < 512.0,
                        "{v:?}"
                    );
                }
            }
            if s[0] > 480.0 {
                break;
            }
        }
    }

    #[test]
    fn reset_replaces_contacts_and_preserves_rotated_origin() {
        let mut sim = Sim::new();
        sim.set_state(&START);
        for _ in 0..15 {
            sim.step([0.25, 0.4]);
        }
        let pose = [
            100.0,
            100.0,
            250.0,
            260.0,
            std::f64::consts::FRAC_PI_2,
            10.0,
            5.0,
        ];
        let mut fresh = Sim::new();
        fresh.set_state(&pose);
        sim.set_state(&pose);
        assert_eq!(sim.state(), fresh.state());
        assert_eq!(sim.state()[2..5], pose[2..5]);
        assert!((sim.block.0 - 205.0).abs() < 1e-10);
        assert!((sim.state()[0] - 100.1).abs() < 1e-10);
        for _ in 0..20 {
            sim.step([0.3, 0.3]);
            fresh.step([0.3, 0.3]);
            assert_eq!(sim.state(), fresh.state());
        }
    }

    #[test]
    fn exact_tolerances_are_excluded() {
        let state = [0.0; 7];
        let mut goal = [12.0, 16.0, 0.0, 0.0, 0.0, 1.0, -10.0];
        assert!(!success(&state, &goal));
        goal[0] = 11.99;
        assert!(success(&state, &goal));
        goal[4] = std::f64::consts::PI / 9.0;
        assert!(!success(&state, &goal));
        goal[4] = 3.0 * std::f64::consts::TAU + 0.5;
        assert!(!success(&state, &goal));
    }

    #[test]
    fn success_wraps_angles() {
        let mut goal = START;
        goal[4] = START[4] + std::f64::consts::TAU - 0.1;
        assert!(success(&START, &goal));
        goal[0] += 25.0;
        assert!(!success(&START, &goal));
    }
}
