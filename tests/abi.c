#include "jepa_pusht.h"
#include <assert.h>
#include <stdio.h>
#include <string.h>

int main(void) {
    FILE *f = fopen("fixtures/random.jepa", "rb");
    assert(f != NULL);
    uint8_t *raw = jepa_alloc(24248);
    assert(raw != NULL && ((uintptr_t)raw % 8) == 0);
    assert(fread(raw, 1, 24248, f) == 24248);
    fclose(f);
    jepa_model *m = jepa_open(raw, 24248);
    jepa_dealloc(raw, 24248);
    assert(m != NULL);
    const uint32_t fields[] = {64, 32, 10, 5, 64, 8, 4, 8192, 1, 1, 1, 24248, UINT32_MAX};
    for (uint32_t i = 0; i < 13; ++i) assert(jepa_info(m, i) == fields[i]);
    uint8_t obs[12288] = {0}, goal[12288], hash[64];
    memset(goal, 255, sizeof goal);
    int16_t z[32], goal_z[32], actions[50], states[192], replay[192];
    int32_t env[50];
    int64_t cost;
    assert(jepa_encode(m, obs, z) == 0);
    assert(jepa_plan(m, obs, goal, 0, 0, 0, 0, 0, actions, env, states, goal_z, hash, &cost) == 0);
    assert(cost == 117440352);
    assert(!memcmp(hash, "6a266c3fa366316777b353c8d5dc45de2d500535c065c5f1aa72a6f2b093d717", 64));
    jepa_rollout(m, z, actions, 5, replay);
    assert(!memcmp(states, replay, sizeof states));
    jepa_close(m);
    assert(jepa_open(NULL, 1) == NULL && jepa_last_error(NULL, 0) > 0);
    jepa_sim *s = sim_new();
    double state[7] = {70, 90, 240, 240, 0, 0, 0};
    sim_set_state(s, state);
    sim_step(s, 0, 0);
    sim_get_state(s, state);
    sim_render(state, 64, obs);
    assert(sim_success(state, state) == 1);
    sim_free(s);
    return 0;
}
