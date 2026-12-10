#pragma once

struct SearchStats {
    double score;
    unsigned long long pushes;
    unsigned long long accepts;
    unsigned long long kernel_ns;
    int timed_out;
    int skipped;
    int error;
};

struct Frame {
    int robot;
    int old;
    int next_candidate;
    int blocker;
};

struct SearchMemory {
    int* owners;  // -1 means unreserved
    int* des;
    int* skipped;
    int* visited;
    int* visited_num;
    int* current;
    Frame* stack; // one frame per robot (cycles are excluded by current)
    int* visit_id;
    SearchStats* stats;
};

__device__ inline unsigned long long global_ns() {
    unsigned long long now;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(now));
    return now;
}

// Processing one reservation transaction at a time preserves the priority,
// score accumulation and rollback order of the CPU planner.
struct Search {
    static constexpr unsigned kWarp = 0xffffffffu;
    Problem p;
    Prepared prepared;
    SearchMemory m;
    SearchStats& stats;
    const double* scores;
    const int* candidate_counts;
    const int* candidates;
    unsigned long long start;
    unsigned long long budget;

    __device__ Search(Problem p, Prepared prepared, SearchMemory m, int phase,
                      unsigned long long budget)
        : p(p), prepared(prepared), m(m), stats(*m.stats),
          scores(phase == 0 ? prepared.biased : prepared.unbiased),
          candidate_counts(prepared.candidate_counts[phase]),
          candidates(prepared.candidates[phase]),
          start(__shfl_sync(kWarp, global_ns(), 0)), budget(budget) {}

    __device__ int lane() const { return threadIdx.x & 31; }

    __device__ int lead(int value) const { return __shfl_sync(kWarp, value, 0); }

    __device__ bool deadline() {
        const bool expired = lead(global_ns() - start >= budget);
        if (!expired) {
            return false;
        }
        if (lane() == 0) stats.timed_out = 1;
        __syncwarp(kWarp);
        return true;
    }

    __device__ const int* keys(int pair) const {
        return prepared.keys + static_cast<size_t>(pair) * 5 * p.depth;
    }

    template <int Width = 32>
    __device__ int get_used(int robot, int op) const {
        const int pair = robot * p.ops + max(0, op);
        const int* slots = keys(pair);
        const int group = lane() / Width * Width;
        const unsigned group_mask = (kWarp >> (32 - Width)) << group;
        const int count = op >= 0 ? prepared.key_count[pair] : 0;
        int owner = -1;
        bool multiple = false;
        for (int i = lane() - group; i < count; i += Width) {
            const int other = m.owners[slots[i]];
            if (other >= 0) {
                multiple |= owner >= 0 && owner != other;
                owner = other;
            }
        }
        const unsigned occupied = __ballot_sync(kWarp, owner >= 0) & group_mask;
        if constexpr (Width == 32) {
            if (!occupied) return -1;
        }
        const int first = __shfl_sync(kWarp, owner, occupied ? __ffs(occupied) - 1 : group);
        const unsigned different = __ballot_sync(
            kWarp, multiple || (owner >= 0 && owner != first)
        );
        return (different & group_mask) ? -2 : first;
    }

    struct Choice {
        int index;
        int op;
        int blocker;
    };

    __device__ Choice find_candidate(int robot, int begin, int vc,
                                     double priority, bool lns) const {
        // Test the next four candidates against one reservation snapshot.
        // Commit only the first valid candidate, in the original order.
        constexpr int width = 8;
        constexpr int groups = 32 / width;
        const int group = lane() / width;
        const int count = candidate_counts[robot];
        for (int offset = begin; offset < count; offset += groups) {
            const int index = offset + group;
            const int op = index < count ? candidates[robot * p.ops + index] : -1;
            const int blocker = get_used<width>(robot, op);
            bool try_it = op >= 0 && blocker == -1;
            if (blocker >= 0) {
                try_it = !m.skipped[blocker] && m.current[blocker] != vc &&
                    (m.visited[blocker] != vc || m.visited_num[blocker] < p.revisit) &&
                    (lns || !(p.agent[blocker].priority <= priority));
            }
            const unsigned choices = __ballot_sync(kWarp, try_it && lane() % width == 0);
            if (choices) {
                const int first = __ffs(choices) - 1;
                return {offset + first / width, __shfl_sync(kWarp, op, first),
                        __shfl_sync(kWarp, blocker, first)};
            }
        }
        return {-1, -1, -2};
    }

    __device__ void set_path(int robot, bool add) {
        const int base = robot * p.ops;
        const int pair = base + lead(m.des[robot]);
        const int* slots = keys(pair);
        bool bad = false;
        for (int i = lane(); i < prepared.key_count[pair]; i += 32) {
            bad |= m.owners[slots[i]] != (add ? -1 : robot);
        }
        if (__any_sync(kWarp, bad)) {
            if (lane() == 0) stats.error = add ? 1 : 2;
            __syncwarp(kWarp);
            return;
        }
        for (int i = lane(); i < prepared.key_count[pair]; i += 32)
            m.owners[slots[i]] = add ? robot : -1;
        __syncwarp(kWarp);
        const double delta = (scores[base] - scores[pair]) * p.agent[robot].power;
        if (lane() == 0) {
            if (add) stats.score += delta;
            else stats.score -= delta;
        }
        __syncwarp(kWarp);
    }

    __device__ void reserve_skipped(int robot) {
        if (lane() == 0) {
            m.skipped[robot] = 1;
            ++stats.skipped;
        }
        const int pair = robot * p.ops + m.des[robot];
        const int* slots = keys(pair);
        for (int i = lane(); i < prepared.key_count[pair]; i += 32) {
            int& owner = m.owners[slots[i]];
            if (owner < 0) {
                owner = robot;
            }
        }
        __syncwarp(kWarp);
    }

    __device__ bool place_candidate(int robot, bool locked) {
        const int* row = candidates + robot * p.ops;
        for (int i = 0; i < candidate_counts[robot]; ++i) {
            const int op = row[i];
            if (lane() == 0) m.des[robot] = op;
            __syncwarp(kWarp);
            // Candidate zero is the locked fallback when no operation matches.
            // It is W-only and cannot be seeded for a forward/turn lock.
            if (locked && op == 0) {
                bool matches = true;
                for (int d = 0; d < p.agent[robot].lock_length; ++d) {
                    matches &= p.locks[robot * p.depth + d] == 3;
                }
                if (!matches) {
                    continue;
                }
            }
            if (get_used(robot, op) == -1) {
                set_path(robot, true);
                return true;
            }
        }
        return false;
    }

    __device__ void seed() {
        for (int i = 0; i < p.agents; ++i) {
            const int robot = p.order[i];
            const Agent input = p.agent[robot];
            if (input.lock_length == 0) {
                continue;
            }
            if (input.hold >= 0 && prepared.key_count[robot * p.ops + input.hold] > 0) {
                if (lane() == 0) m.des[robot] = input.hold;
                __syncwarp(kWarp);
                if (get_used(robot, input.hold) == -1) {
                    set_path(robot, true);
                    continue;
                }
            }
            if (!place_candidate(robot, true)) {
                reserve_skipped(robot);
            }
        }
        for (int i = 0; i < p.agents; ++i) {
            const int robot = p.order[i];
            if (p.agent[robot].lock_length > 0) {
                continue;
            }
            if (get_used(robot, 0) == -1) {
                set_path(robot, true);
            } else if (!place_candidate(robot, false)) {
                if (lane() == 0) m.des[robot] = 0;
                __syncwarp(kWarp);
                reserve_skipped(robot);
            }
        }
    }

    __device__ void enter(int level, int robot) {
        if (lane() == 0) {
            const int vc = *m.visit_id;
            if (m.visited[robot] != vc) {
                m.visited_num[robot] = 0;
            }
            ++m.visited_num[robot];
            m.visited[robot] = vc;
            m.current[robot] = vc;
            m.stack[level] = {robot, m.des[robot], 0, -1};
        }
        __syncwarp(kWarp);
    }

    __device__ void rollback_push(Frame& frame) {
        set_path(frame.robot, false);
        set_path(frame.blocker, true);
    }

    __device__ bool chain(int root, double priority, bool lns, double base) {
        if (deadline()) {
            return false;
        }
        int level = 0;
        int recursion = 0;
        const int vc = *m.visit_id;
        enter(level, root);
        while (level >= 0 && !stats.error) {
            Frame& frame = m.stack[level];
            const int robot = frame.robot;
            const Choice choice = find_candidate(robot, frame.next_candidate, vc, priority, lns);
            if (choice.index < 0) {
                if (lane() == 0) {
                    m.des[robot] = frame.old;
                    m.current[robot] = 0;
                }
                __syncwarp(kWarp);
                if (--level >= 0) {
                    rollback_push(m.stack[level]);
                }
                continue;
            }
            if (lane() == 0) {
                frame.next_candidate = choice.index + 1;
                m.des[robot] = choice.op;
            }
            __syncwarp(kWarp);
            const int blocker = choice.blocker;
            if (blocker == -1) {
                set_path(robot, true);
                if (!lns || stats.score >= base - 1e-6) {
                    return true;
                }
                set_path(robot, false);
                if (lane() == 0) m.des[robot] = frame.old;
                __syncwarp(kWarp);
                break;
            }
            set_path(blocker, false);
            set_path(robot, true);
            if (lane() == 0) frame.blocker = blocker;
            ++recursion;
            if (!lns && lane() == 0) {
                ++stats.pushes;
            }
            __syncwarp(kWarp);
            if (recursion % 4 == 0 && deadline()) {
                // The recursive CPU call would reject before visiting the child.
                ++level;
                break;
            }
            enter(++level, blocker);
        }
        if (!stats.error) {
            while (--level >= 0) {
                Frame& frame = m.stack[level];
                rollback_push(frame);
                if (lane() == 0) m.des[frame.robot] = frame.old;
                __syncwarp(kWarp);
            }
        }
        return false;
    }

    __device__ void build(int robot, bool force_top, bool lns) {
        const double base = stats.score;
        const int old = m.des[robot];
        set_path(robot, false);
        if (stats.error) {
            return;
        }
        if (!chain(robot, force_top ? 0.0 : p.agent[robot].priority, lns, base)) {
            if (!stats.error) {
                set_path(robot, true);
            }
        } else if (lns && m.des[robot] != old && lane() == 0) {
            ++stats.accepts;
        }
        __syncwarp(kWarp);
    }

    __device__ void retry_waits() {
        bool push = false;
        for (int pass = 0; pass < p.wait_retry_passes && !stats.error; ++pass) {
            if (deadline()) {
                break;
            }
            if (lane() == 0) ++*m.visit_id;
            __syncwarp(kWarp);
            const double before = stats.score;
            bool accepted = false;
            for (int i = p.agents - 1; i >= 0 && !stats.error; --i) {
                if (deadline()) {
                    break;
                }
                const int robot = p.order[i];
                if (m.skipped[robot] || m.des[robot] != 0 || candidate_counts[robot] == 0) {
                    continue;
                }
                build(robot, push, false);
                accepted |= m.des[robot] != 0;
            }
            if (!accepted) {
                break;
            }
            if (!(stats.score > before + 1e-9)) {
                if (push) {
                    break;
                }
                push = true;
            }
        }
    }

    __device__ void construct(bool initial) {
        if (initial) {
            seed();
        } else if (deadline()) {
            return;
        }
        if (lane() == 0) ++*m.visit_id;
        __syncwarp(kWarp);
        const int vc = *m.visit_id;
        for (int i = 0; i < p.agents && !stats.error; ++i) {
            if (deadline()) {
                break;
            }
            const int robot = p.order[i];
            if (!m.skipped[robot] && m.visited[robot] != vc) {
                build(robot, false, false);
            }
        }
        retry_waits();
    }

    __device__ void sweep(const int* order) {
        for (int i = 0; i < p.agents && !stats.error; ++i) {
            if (deadline()) {
                break;
            }
            const int robot = order[i];
            if (!m.skipped[robot]) {
                if (lane() == 0) ++*m.visit_id;
                __syncwarp(kWarp);
                build(robot, false, true);
            }
        }
    }
};

__global__ void construct_kernel(Problem p, Prepared prepared, SearchMemory memory,
                                 int phase, bool initial, unsigned long long budget) {
    Search search(p, prepared, memory, phase, budget);
    search.construct(initial);
    if (threadIdx.x == 0) search.stats.kernel_ns += global_ns() - search.start;
}

__global__ void sweep_kernel(Problem p, Prepared prepared, SearchMemory memory,
                             const int* order, unsigned long long budget) {
    Search search(p, prepared, memory, 1, budget);
    search.sweep(order);
    if (threadIdx.x == 0) search.stats.kernel_ns += global_ns() - search.start;
}
