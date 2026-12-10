#pragma once

#include <cuda_runtime.h>
#include <math.h>

#include "problem.cuh"

namespace candidate_detail {

// The edge resources in Node::edges are already offset past the cell resources.
// Each key is therefore a dense reservation slot, resource * depth + step.
__device__ inline bool walk(Problem p, int r, int o, int* keys,
                            int* key_count, int* final_node,
                            int* first_hit, double* guidance_extra,
                            bool* candidate_ok) {
    const Agent a = p.agent[r];
    const int start_cell = a.node >> 2;
    int cur = a.node;
    int count = 0;
    int hit = -1;
    double extra = 0.0;
    double extra_at_hit = 0.0;
    bool left_start = false;
    bool eligible = true;

    for (int d = 0; d < p.depth; ++d) {
        const int action = p.actions[o * p.depth + d];
        if (d < a.lock_length && action != p.locks[r * p.depth + d])
            eligible = false;

        const Node here = p.node[cur];
        const int next = here.next[action];
        if (next < 0) {
            *key_count = 0;
            *candidate_ok = false;
            return false;
        }

        const int cell = next >> 2;
        if (keys) keys[count] = cell * p.depth + d;
        ++count;
        if (action == 0) {
            for (int e = 0; e < 4; ++e) {
                const int resource = here.edges[e];
                if (resource < 0) continue;
                if (keys) keys[count] = resource * p.depth + d;
                ++count;
            }
            if (p.guided) extra += here.excess;
        }

        if (cell != start_cell) left_start = true;
        if (d >= a.lock_length && left_start) {
            const int owner = p.exclusive[cell];
            if (owner != -1 && owner != r) eligible = false;
        }
        if (hit < 0 && cell == a.target) {
            hit = d;
            extra_at_hit = extra;
        }
        cur = next;
    }

    *key_count = count;
    *final_node = cur;
    *first_hit = hit;
    *guidance_extra = hit < 0 ? extra : extra_at_hit;
    *candidate_ok = eligible;
    return true;
}

__global__ void build(Problem p, Prepared out) {
    const int pair = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = p.agents * p.ops;
    if (pair >= total) return;

    const int r = pair / p.ops;
    const int o = pair - r * p.ops;
    const Agent a = p.agent[r];
    int count, endpoint, hit;
    double extra;
    bool eligible;
    const bool path_ok = walk(p, r, o, out.keys + static_cast<size_t>(pair) * 5 * p.depth,
                              &count, &endpoint, &hit, &extra, &eligible);
    out.key_count[pair] = count;

    // The Python disabled score is the operation index even for an invalid
    // path. Invalid active operations retain their initial zero score.
    if (a.target < 0) {
        out.biased[pair] = static_cast<double>(o);
        out.unbiased[pair] = static_cast<double>(o);
        return;
    }
    if (!path_ok) {
        out.biased[pair] = 0.0;
        out.unbiased[pair] = 0.0;
        return;
    }

    double dist = p.hm[a.row_offset + endpoint] + p.depth;
    if (hit >= 0) {
        dist = static_cast<double>(hit);
        const int turn_start = ((a.node >> 2) == a.target) ? 0 : hit + 1;
        for (int d = turn_start; d < p.depth; ++d) {
            const int action = p.actions[o * p.depth + d];
            if (action == 1 || action == 2) {
                dist += 1.0;
                break;
            }
        }
    }
    if (p.guided) dist += extra;
    const double base_score = dist * p.ops - o;
    out.unbiased[pair] = base_score;

    int match = 0;
    if (p.op_inherit && p.inherit_bonus > 0 &&
        a.inherited > 0 && a.inherited < p.ops) {
        int inherited_count, inherited_endpoint, inherited_hit;
        double inherited_extra;
        bool inherited_eligible;
        const bool inherited_path =
            walk(p, r, a.inherited, nullptr, &inherited_count,
                 &inherited_endpoint, &inherited_hit, &inherited_extra,
                 &inherited_eligible);
        if (inherited_path && inherited_eligible) {
            for (; match < p.depth; ++match) {
                if (p.actions[o * p.depth + match] !=
                    p.actions[a.inherited * p.depth + match]) break;
            }
        }
    }
    const double discount = match == 0 ? 0.0 : trunc(p.inherit_bonus * match);
    out.biased[pair] = (dist - discount) * p.ops - o;
}

__global__ void sort_candidates(Problem p, Prepared out) {
    const int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= p.agents) return;

    for (int phase = 0; phase < 2; ++phase) {
        const double* scores = phase == 0 ? out.biased : out.unbiased;
        int* candidates = out.candidates[phase] + r * p.ops;
        int count = 0;
        for (int o = 1; o < p.ops; ++o) {
            const int pair = r * p.ops + o;
            if (out.key_count[pair] == 0) continue;
            int ignored_count, ignored_endpoint, ignored_hit;
            double ignored_extra;
            bool eligible;
            walk(p, r, o, nullptr, &ignored_count, &ignored_endpoint,
                 &ignored_hit, &ignored_extra, &eligible);
            if (!eligible) continue;

            // Stable insertion sort: equal scores retain pool order.
            int pos = count;
            while (pos > 0 && scores[r * p.ops + candidates[pos - 1]] >
                                  scores[pair]) {
                candidates[pos] = candidates[pos - 1];
                --pos;
            }
            candidates[pos] = o;
            ++count;
        }
        if (count == 0 && p.agent[r].lock_length > 0) {
            candidates[0] = 0;
            count = 1;
        }
        out.candidate_counts[phase][r] = count;
    }
}

}  // namespace candidate_detail

inline void prepare_candidates(Problem p, Prepared out, cudaStream_t stream) {
    constexpr int threads = 128;
    const int total = p.agents * p.ops;
    if (total > 0) {
        candidate_detail::build<<<(total + threads - 1) / threads, threads, 0,
                                  stream>>>(p, out);
        candidate_detail::sort_candidates<<<(p.agents + threads - 1) / threads,
                                            threads, 0, stream>>>(p, out);
    }
}
