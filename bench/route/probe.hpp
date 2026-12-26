#pragma once
#include "model.hpp"
#include <cuda_runtime_api.h>
#include "expert_team.hpp"

namespace fd3::routing {
// The request thread waits on the same external event exactly once.
// CUDA errors are returned to the caller after workers have retired.
cudaError_t await_route(int layer, ExpertTeam& team, const unsigned char* const* weights,
                        const int* slots, bool frozen, cudaEvent_t ready);
void observe(int layer, const int* ids);
void record(const Codes& codes);
void counters(double ready,double top,double moe,double host,double join);
}
