//! C ABI shared by the browser (WASM) and the Python evaluator (cdylib + ctypes), so the
//! code that is benchmarked is the code that ships.
//!
//! Handles are read-only after creation; `jepa_plan` may be called from several threads.

use crate::format::{CemConfig, MAX_FILE};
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

fn layout(len: usize) -> Option<Layout> {
    Layout::from_size_align(len.max(1), 8).ok()
}

#[no_mangle]
pub extern "C" fn jepa_alloc(len: usize) -> *mut u8 {
    // SAFETY: the layout has non-zero size.
    let p = layout(len).map_or(std::ptr::null_mut(), |l| unsafe { alloc_zeroed(l) });
    if p.is_null() {
        fail("E_LIMIT allocation".into());
    }
    p
}

/// # Safety
/// `ptr` must come from `jepa_alloc(len)` with the same `len`.
#[no_mangle]
pub unsafe extern "C" fn jepa_dealloc(ptr: *mut u8, len: usize) {
    if !ptr.is_null() {
        if let Some(l) = layout(len) {
            dealloc(ptr, l);
        }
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
        if n > 0 && !out.is_null() {
            from_raw_parts_mut(out, n).copy_from_slice(&e.as_bytes()[..n]);
        }
        e.len()
    })
}

/// Parses a `.jepa` file. Returns null on error.
///
/// # Safety
/// `ptr` must be valid for `len` bytes.
#[no_mangle]
pub unsafe extern "C" fn jepa_open(ptr: *const u8, len: usize) -> *mut Model {
    if len > MAX_FILE || ptr.is_null() || len == 0 {
        fail(
            if len > MAX_FILE {
                "E_LIMIT model"
            } else if len == 0 {
                "E_FORMAT envelope"
            } else {
                "E_INPUT model pointer"
            }
            .into(),
        );
        return std::ptr::null_mut();
    }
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
    if model.is_null() {
        return u32::MAX;
    }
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
    if model.is_null() || image.is_null() || latent.is_null() {
        return fail("E_INPUT encode pointer".into());
    }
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
    if model.is_null()
        || start.is_null()
        || actions.is_null()
        || out.is_null()
        || !(1..=5).contains(&blocks)
    {
        return;
    }
    let m = &*model;
    let d = m.header.latent_dim;
    let states = m.rollout(
        from_raw_parts(start, d),
        from_raw_parts(actions, blocks * m.header.action_span()),
    );
    from_raw_parts_mut(out, states.len()).copy_from_slice(&states);
}

/// Plans from `obs` to `goal`. Outputs: `actions` (horizon * span i16, normalized),
/// `env_q16` (same length, i32), `imagined` ((horizon + 1) * latent i16), `goal_z`
/// (latent i16), `hash` (64 hex bytes), `cost` (one i64). An all-zero tuple uses the
/// budget stored in the file.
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
    actions: *mut i16,
    env_q16: *mut i32,
    imagined: *mut i16,
    goal_z: *mut i16,
    hash: *mut u8,
    cost: *mut i64,
) -> i32 {
    if model.is_null()
        || obs.is_null()
        || goal.is_null()
        || actions.is_null()
        || env_q16.is_null()
        || imagined.is_null()
        || goal_z.is_null()
        || hash.is_null()
        || cost.is_null()
    {
        return fail("E_INPUT plan pointer".into());
    }
    let m = &*model;
    let mut cem = m.header.cem;
    if [samples, elites, iters, init_std] != [0; 4] {
        if samples == 0 || init_std > u32::from(u16::MAX) {
            return fail("E_INPUT CEM override".into());
        }
        cem = CemConfig {
            samples: samples as usize,
            elites: elites as usize,
            iters: iters as usize,
            init_std: init_std as u16,
            min_std: cem.min_std,
        };
    }
    let bytes = m.header.img_size.pow(2) * 3;
    match plan(
        m,
        from_raw_parts(obs, bytes),
        from_raw_parts(goal, bytes),
        seed,
        cem,
    ) {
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
    if !sim.is_null() && !state.is_null() {
        (*sim).set_state(&*state.cast());
    }
}

/// # Safety
/// `sim` must be live and `state` valid for 7 f64.
#[no_mangle]
pub unsafe extern "C" fn sim_get_state(sim: *const Sim, state: *mut f64) {
    if !sim.is_null() && !state.is_null() {
        *state.cast() = (*sim).state();
    }
}

/// # Safety
/// `sim` must be live.
#[no_mangle]
pub unsafe extern "C" fn sim_step(sim: *mut Sim, ax: f64, ay: f64) {
    if !sim.is_null() && ax.is_finite() && ay.is_finite() {
        (*sim).step([ax, ay]);
    }
}

/// Renders `state` into `rgb` (size * size * 3 bytes).
///
/// # Safety
/// `state` must be valid for 7 f64 and `rgb` for the image.
#[no_mangle]
pub unsafe extern "C" fn sim_render(state: *const f64, size: usize, rgb: *mut u8) {
    if state.is_null() || rgb.is_null() || !matches!(size, 64 | 224) {
        return;
    }
    let image = render(&*state.cast(), size);
    from_raw_parts_mut(rgb, image.len()).copy_from_slice(&image);
}

/// # Safety
/// Both pointers must be valid for 7 f64.
#[no_mangle]
pub unsafe extern "C" fn sim_success(state: *const f64, goal: *const f64) -> i32 {
    if state.is_null() || goal.is_null() {
        return 0;
    }
    i32::from(success(&*state.cast(), &*goal.cast()))
}
#[cfg(test)]
mod tests {
    use super::*;
    use std::ptr::{null, null_mut};

    #[test]
    fn allocation_and_thread_errors() {
        // SAFETY: all non-null buffers have the stated capacity and lifetime.
        unsafe {
            let empty = jepa_alloc(0);
            assert!(!empty.is_null() && (empty as usize).is_multiple_of(8));
            jepa_dealloc(empty, 0);
            jepa_close(null_mut());
            sim_free(null_mut());
            assert!(jepa_alloc(usize::MAX).is_null());
            assert!(jepa_open(null(), 1).is_null());
            let text = "E_INPUT café";
            fail(text.into());
            std::thread::spawn(|| {
                assert_eq!(jepa_last_error(null_mut(), 0), 0);
                assert!(jepa_open(null(), 0).is_null());
                assert_eq!(jepa_last_error(null_mut(), 0), "E_FORMAT envelope".len());
            })
            .join()
            .unwrap();
            let mut out = [0u8; 512];
            for n in [0, 1, text.len() - 1, 512] {
                assert_eq!(jepa_last_error(out.as_mut_ptr(), n), text.len());
                assert_eq!(
                    &out[..n.min(text.len())],
                    &text.as_bytes()[..n.min(text.len())]
                );
            }
        }
    }

    #[test]
    fn budget_defaults_and_no_output_on_failure() {
        let raw = include_bytes!("../../fixtures/random.jepa");
        let obs = [0u8; 12288];
        let goal = [255u8; 12288];
        // SAFETY: the fixture has 32 latent coordinates. All outputs have independent storage.
        unsafe {
            let m = jepa_open(raw.as_ptr(), raw.len());
            assert!(!m.is_null());
            assert_eq!(
                std::array::from_fn(|i| jepa_info(m, i as u32)),
                [64, 32, 10, 5, 64, 8, 4, 8192, 1, 1, 1, 24248, u32::MAX]
            );
            for (s, k, i, std, ok) in [
                (0, 2, 1, 0, false),
                (9, 2, 1, 65536, false),
                (50, 1, 2, 4, false),
                (4, 4, 0, 1, true),
                (0, 0, 0, 0, true),
            ] {
                let mut actions = [9i16; 50];
                let mut env = [11i32; 50];
                let mut imagined = [7i16; 192];
                let mut goal_z = [5i16; 32];
                let mut hash = [3u8; 64];
                let mut cost = -1i64;
                let status = jepa_plan(
                    m,
                    obs.as_ptr(),
                    goal.as_ptr(),
                    0,
                    s,
                    k,
                    i,
                    std,
                    actions.as_mut_ptr(),
                    env.as_mut_ptr(),
                    imagined.as_mut_ptr(),
                    goal_z.as_mut_ptr(),
                    hash.as_mut_ptr(),
                    &mut cost,
                );
                if ok {
                    assert_eq!(status, 0);
                    if s == 0 {
                        assert_eq!(cost, 117440352);
                    }
                } else {
                    assert_eq!(status, -1);
                    assert_eq!(actions, [9; 50]);
                    assert_eq!(env, [11; 50]);
                    assert_eq!(imagined, [7; 192]);
                    assert_eq!(goal_z, [5; 32]);
                    assert_eq!(hash, [3; 64]);
                    assert_eq!(cost, -1);
                }
            }
            jepa_close(m);
        }
    }
}
