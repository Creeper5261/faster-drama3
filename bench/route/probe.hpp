#pragma once
#include "model.hpp"
#include "expert_team.hpp"

namespace fd3::routing {
// Host-only probe. No model state, activation or memory owned by the
// decoder is modified here. No-op outside a measured lab request.
void prepare(int layer, ExpertTeam& team, const unsigned char* const* weights,
             const int* slots, bool frozen);
void observe(int layer, const int* ids);
void record(const Codes& codes);
void counters(double ready,double top,double moe,double host,double join);
}
