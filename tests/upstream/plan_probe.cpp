#include <planner/epibtx/epibtx.hpp>
#include <planner/epibtx_snapshot/epibtx_snapshot.hpp>

#include <environment/robot.hpp>
#include <planner/epibt/operations.hpp>
#include <utils/config.hpp>
#include <utils/time.hpp>

#include <chrono>
#include <cstdlib>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

int main(int argc, char **argv) {
    const bool pool_only = argc == 3 && std::string(argv[2]) == "--pool-only";
    if (argc != 2 && !pool_only) {
        std::cerr << "usage: epibtx_plan_probe snap_tN.json [--pool-only]\n";
        return 2;
    }
    try {
        const std::filesystem::path snapshot(argv[1]);
        const auto env = straple::epibtx_load_env((snapshot.parent_path() / "env.json").string());
        const auto tick = straple::epibtx_load_tick(snapshot.string());
        for (const auto &kv : env.env) {
            setenv(kv.first.c_str(), kv.second.c_str(), 1);
        }
        setenv("LORR_PLANNER", "EPIBTX", 1);
        setenv("LORR_EPIBTX_DIJKSTRA_LAMBDA", "0", 1);
        setenv("LORR_EPIBTX_STUCK_LAMBDA", "0", 1);
        setenv("LORR_EPIBTX_OP_INHERIT", "0", 1);
        straple::epibtx_rebuild_globals(env);
        const auto &operations = straple::get_operations();
        for (size_t o = 0; o < operations.size(); ++o) {
            std::string operation;
            for (const auto action : operations[o]) {
                operation += "FRCW"[static_cast<int>(action)];
            }
            std::cout << "POOL\t" << o << '\t' << operation << '\n';
        }
        if (pool_only) return 0;

        std::vector<uint32_t> targets;
        for (const auto &robot : tick.robots) {
            targets.push_back(robot.target);
            targets.insert(targets.end(), robot.targets.begin(), robot.targets.end());
        }
        straple::epibtx_sync_targets(targets);
        straple::Robots robots(static_cast<uint32_t>(tick.robots.size()));
        straple::epibtx_fill_robots(tick, robots);

        const auto deadline = straple::get_now() + std::chrono::seconds(10);
        const std::vector<uint32_t> seed(robots.size(), 0u);
        straple::EPIBTX solver(robots, deadline, seed, 0);
        solver.solve();
        const uint32_t passes = straple::get_config().planner.epibtx.solve_passes;
        double previous = solver.get_score();
        for (uint32_t pass = 1; pass < passes; ++pass) {
            solver.solve();
            const double current = solver.get_score();
            if (current <= previous + 1e-9) break;
            previous = current;
        }
        const auto horizons = solver.get_action_horizon();
        const auto desires = solver.get_desires();
        std::cout << "SCORE\t" << std::setprecision(17) << solver.get_score() << '\n';
        for (size_t r = 0; r < horizons.size(); ++r) {
            std::string horizon;
            for (const auto action : horizons[r]) {
                const int code = static_cast<int>(action);
                if (code < 0 || code > 3) throw std::runtime_error("invalid action");
                horizon += "FRCW"[code];
            }
            std::string operation;
            for (const auto action : operations.at(desires.at(r))) {
                operation += "FRCW"[static_cast<int>(action)];
            }
            std::cout << "PLAN\t" << r << '\t' << horizon << '\t' << operation << '\n';
        }
    } catch (const std::exception &error) {
        std::cerr << "epibtx_plan_probe: " << error.what() << '\n';
        return 1;
    }
    return 0;
}
