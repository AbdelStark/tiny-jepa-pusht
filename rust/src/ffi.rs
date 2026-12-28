//! C ABI shared by the browser (WASM) and the Python evaluator (cdylib + ctypes), so the
//! code that is benchmarked is the code that ships.
//!
//! Handles are read-only after creation; `jepa_plan` may be called from several threads.

use crate::format::CemConfig;
use crate::model::Model;
use crate::planner::{env_action_q16, plan};
use crate::sim::{render, success, Sim};
use std::alloc::{alloc_zeroed, dealloc, Layout};
use std::cell::RefCell;
use std::slice::{from_raw_parts, from_raw_parts_mut};

thread_local!(static LAST_ERROR: RefCell<String> = const { RefCell::new(String::new()) });

fn fail(message: String) -> i32 {
    LAST_ERROR.with(|e| *e.borrow_mut() = message);
    -1
}

fn layout(len: usize) -> Layout {
    Layout::from_size_align(len.max(1), 8).expect("allocation size")
}

#[no_mangle]
pub extern "C" fn jepa_alloc(len: usize) -> *mut u8 {
    // SAFETY: the layout has non-zero size.
    unsafe { alloc_zeroed(layout(len)) }
}

/// # Safety
/// `ptr` must come from `jepa_alloc(len)` with the same `len`.
#[no_mangle]
pub unsafe extern "C" fn jepa_dealloc(ptr: *mut u8, len: usize) {
    if !ptr.is_null() {
        dealloc(ptr, layout(len));
    }
}

/// Copies the last error of this thread into `out` and returns its full length.
///
/// # Safety
/// `out` must be valid for `cap` bytes.
#[no_mangle]
pub unsafe extern "C" fn jepa_last_error(out: *mut u8, cap: usize) -> usize {
    LAST_ERROR.with(|e| {
        let e = e.borrow();
        let n = e.len().min(cap);
        from_raw_parts_mut(out, n).copy_from_slice(&e.as_bytes()[..n]);
        e.len()
    })
}

/// Parses a `.jepa` file. Returns null on error.
///
/// # Safety
/// `ptr` must be valid for `len` bytes.
#[no_mangle]
pub unsafe extern "C" fn jepa_open(ptr: *const u8, len: usize) -> *mut Model {
    match Model::from_bytes(from_raw_parts(ptr, len)) {
        Ok(model) => Box::into_raw(Box::new(model)),
        Err(e) => {
            fail(e);
            std::ptr::null_mut()
        }
    }
}

/// # Safety
/// `model` must come from `jepa_open` and not be used afterwards.
#[no_mangle]
pub unsafe extern "C" fn jepa_close(model: *mut Model) {
    if !model.is_null() {
        drop(Box::from_raw(model));
    }
}

/// Fields: 0 image size, 1 latent, 2 action span, 3 horizon, 4 samples, 5 elites, 6 iters,
/// 7 init std, 8 min std, 9 smoke, 10 proposal, 11 file bytes.
///
/// # Safety
/// `model` must be a live handle.
#[no_mangle]
pub unsafe extern "C" fn jepa_info(model: *const Model, field: u32) -> u32 {
    let m = &*model;
    let h = &m.header;
    let value = match field {
        0 => h.img_size,
        1 => h.latent_dim,
        2 => h.action_span(),
        3 => h.horizon,
        4 => h.cem.samples,
        5 => h.cem.elites,
        6 => h.cem.iters,
        7 => h.cem.init_std as usize,
        8 => h.cem.min_std as usize,
        9 => h.is_smoke() as usize,
        10 => h.has_proposal() as usize,
        11 => m.file_bytes,
        _ => usize::MAX,
    };
    value as u32
}

/// Encodes one RGB image into `latent` (latent_dim values).
///
/// # Safety
/// `image` and `latent` must be valid for the sizes given by `jepa_info`.
#[no_mangle]
pub unsafe extern "C" fn jepa_encode(
    model: *const Model,
    image: *const u8,
    latent: *mut i16,
) -> i32 {
    let m = &*model;
    match m.encode(from_raw_parts(image, m.header.img_size.pow(2) * 3)) {
        Ok(z) => {
            from_raw_parts_mut(latent, z.len()).copy_from_slice(&z);
            0
        }
        Err(e) => fail(e),
    }
}

/// Rolls `blocks` action blocks from `start`; writes (blocks + 1) * latent_dim values.
///
/// # Safety
/// All pointers must be valid for the documented sizes.
#[no_mangle]
pub unsafe extern "C" fn jepa_rollout(
    model: *const Model,
    start: *const i16,
    actions: *const i16,
    blocks: usize,
    out: *mut i16,
) {
    let m = &*model;
    let d = m.header.latent_dim;
    let states = m.rollout(
        from_raw_parts(start, d),
        from_raw_parts(actions, blocks * m.header.action_span()),
    );
    from_raw_parts_mut(out, states.len()).copy_from_slice(&states);
}

/// Plans from `obs` to `goal`. `warm` holds `warm_len` i16 (see `planner::plan`); with
/// `warm_len == 0` the full horizon is planned. Outputs: `actions` (horizon * span i16, normalized),
/// `env_q16` (same length, i32), `imagined` ((horizon + 1) * latent i16), `goal_z`
/// (latent i16), `hash` (64 hex bytes), `cost` (one i64). `samples == 0` uses the
/// budget stored in the file. A shorter horizon fills only the start of each output.
///
/// # Safety
/// All pointers must be valid for the documented sizes.
#[no_mangle]
pub unsafe extern "C" fn jepa_plan(
    model: *const Model,
    obs: *const u8,
    goal: *const u8,
    seed: u64,
    samples: u32,
    elites: u32,
    iters: u32,
    init_std: u32,
    warm: *const i16,
    warm_len: usize,
    actions: *mut i16,
    env_q16: *mut i32,
    imagined: *mut i16,
    goal_z: *mut i16,
    hash: *mut u8,
    cost: *mut i64,
) -> i32 {
    let m = &*model;
    let mut cem = m.header.cem;
    if samples > 0 {
        cem = CemConfig {
            samples: samples as usize,
            elites: elites as usize,
            iters: iters as usize,
            init_std: init_std.min(65535) as u16,
            min_std: cem.min_std,
        };
    }
    let bytes = m.header.img_size.pow(2) * 3;
    let warm = if warm_len == 0 {
        &[]
    } else {
        from_raw_parts(warm, warm_len)
    };
    let (obs, goal) = (from_raw_parts(obs, bytes), from_raw_parts(goal, bytes));
    match plan(m, obs, goal, seed, cem, warm) {
        Ok(p) => {
            from_raw_parts_mut(actions, p.actions.len()).copy_from_slice(&p.actions);
            for (i, a) in p.actions.iter().enumerate() {
                *env_q16.add(i) = env_action_q16(m, i % 2, *a);
            }
            from_raw_parts_mut(imagined, p.imagined.len()).copy_from_slice(&p.imagined);
            from_raw_parts_mut(goal_z, p.goal.len()).copy_from_slice(&p.goal);
            from_raw_parts_mut(hash, 64).copy_from_slice(p.hash.as_bytes());
            *cost = p.cost;
            0
        }
        Err(e) => fail(e),
    }
}

#[no_mangle]
pub extern "C" fn sim_new() -> *mut Sim {
    Box::into_raw(Box::new(Sim::new()))
}

/// # Safety
/// `sim` must come from `sim_new` and not be used afterwards.
#[no_mangle]
pub unsafe extern "C" fn sim_free(sim: *mut Sim) {
    if !sim.is_null() {
        drop(Box::from_raw(sim));
    }
}

/// # Safety
/// `sim` must be live and `state` valid for 7 f64.
#[no_mangle]
pub unsafe extern "C" fn sim_set_state(sim: *mut Sim, state: *const f64) {
    (*sim).set_state(&*state.cast());
}

/// # Safety
/// `sim` must be live and `state` valid for 7 f64.
#[no_mangle]
pub unsafe extern "C" fn sim_get_state(sim: *const Sim, state: *mut f64) {
    *state.cast() = (*sim).state();
}

/// # Safety
/// `sim` must be live.
#[no_mangle]
pub unsafe extern "C" fn sim_step(sim: *mut Sim, ax: f64, ay: f64) {
    (*sim).step([ax, ay]);
}

/// Renders `state` into `rgb` (size * size * 3 bytes).
///
/// # Safety
/// `state` must be valid for 7 f64 and `rgb` for the image.
#[no_mangle]
pub unsafe extern "C" fn sim_render(state: *const f64, size: usize, rgb: *mut u8) {
    let image = render(&*state.cast(), size);
    from_raw_parts_mut(rgb, image.len()).copy_from_slice(&image);
}

/// # Safety
/// Both pointers must be valid for 7 f64.
#[no_mangle]
pub unsafe extern "C" fn sim_success(state: *const f64, goal: *const f64) -> i32 {
    i32::from(success(&*state.cast(), &*goal.cast()))
}
