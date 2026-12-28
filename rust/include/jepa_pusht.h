/* v1 C ABI, see docs/rfcs/RFC-0007-runtime-interfaces.md. Lengths count elements.
 * Callers provide live aligned buffers with disjoint outputs. Inputs remain
 * borrowed for one call. Close an owned handle once, after all calls have returned.
 * Immutable model reads can overlap. A simulator has exactly one caller. */
#ifndef JEPA_PUSHT_H
#define JEPA_PUSHT_H
#include <stddef.h>
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif

typedef struct jepa_model jepa_model;
typedef struct jepa_sim jepa_sim;
uint8_t *jepa_alloc(size_t bytes); /* zeroed, aligned to 8, NULL on failure */
void jepa_dealloc(uint8_t *ptr, size_t original_bytes);
size_t jepa_last_error(uint8_t *out, size_t cap); /* full byte length, no NUL */
jepa_model *jepa_open(const uint8_t *raw, size_t bytes);
void jepa_close(jepa_model *m);
/* 0..11 side, d, span, horizon, samples, elites, iters, initial std, minimum
 * std, smoke, proposal, file bytes. Unknown field gives UINT32_MAX. */
uint32_t jepa_info(const jepa_model *m, uint32_t field);
int32_t jepa_encode(const jepa_model *m, const uint8_t image[12288], int16_t *z /* d */);
/* 1 <= B <= 5, input sizes d and 10B, output (B+1)d. */
void jepa_rollout(const jepa_model *m, const int16_t *z, const int16_t *actions,
                  size_t B, int16_t *out);
/* An all-zero budget selects defaults. Supply all four fields for overrides.
 * Status 0 on success or -1 on failure. Read the error on the same thread. */
int32_t jepa_plan(const jepa_model *m, const uint8_t obs[12288],
                  const uint8_t goal[12288], uint64_t seed, uint32_t samples,
                  uint32_t elites, uint32_t iters, uint32_t init_std,
                  int16_t actions[50], int32_t env_q16[50], int16_t *imagined /* 6d */,
                  int16_t *goal_z /* d */, uint8_t hash[64], int64_t *cost);
jepa_sim *sim_new(void);
void sim_free(jepa_sim *s);
void sim_set_state(jepa_sim *s, const double state[7]);
void sim_get_state(const jepa_sim *s, double state[7]);
void sim_step(jepa_sim *s, double ax, double ay);
void sim_render(const double state[7], size_t side, uint8_t *rgb); /* 3*side*side, 64 or 224 */
int32_t sim_success(const double state[7], const double goal[7]);

#ifdef __cplusplus
}
#endif
#endif
