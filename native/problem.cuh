#pragma once

struct Agent {
    int node;
    int target;       // -1 for disabled agents
    int row_offset;   // first element of this target's heuristic row
    int lock_length;
    int inherited;    // pool index, 0 means no inherited operation
    int hold;         // pool index, -1 if unavailable or locked_seed=best
    double priority;
    double power;
};

struct Node {
    int next[4];      // F/R/C/W; -1 if the forward move exits the grid
    int edges[4];     // reservation resource IDs (already offset by cells), -1 padded
    double excess;   // guidance cost above the neutral cost for the F edge
};

struct Problem {
    int agents;
    int ops;
    int depth;
    int cells;
    int slots;        // number of reservation resources times depth
    int guided;
    int op_inherit;
    int wait_retry_passes;
    int revisit;
    double inherit_bonus;
    const Agent* agent;
    const Node* node;
    const int* actions;   // [op][depth]: F/R/C/W => 0/1/2/3
    const int* locks;     // [agent][depth]: same encoding, padding ignored
    const int* exclusive; // [cell]: -1 public, -2 owned by absent robot, or robot index
    const double* hm;
    const int* order;     // [agent]: construction order
};

struct Prepared {
    int* key_count;   // [agent * ops + op]: 0 for invalid path
    int* keys;        // [agent * ops + op][5 * depth]
    double* biased;   // [agent * ops + op]
    double* unbiased; // [agent * ops + op]
    int* candidate_counts[2]; // [phase][agent]; phase 0 biased, phase 1 unbiased
    int* candidates[2];       // [phase][agent][ops]
};
