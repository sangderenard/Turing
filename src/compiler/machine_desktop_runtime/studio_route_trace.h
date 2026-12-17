#pragma once
#ifdef STUDIO_MACHINE_ROW
#error "Machine code cannot include studio_route_trace.h: a machine reads its pins, its own table and the system calls it drives, never the shell."
#endif

#include "nodus_headless_abi.h"

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace studio {

class RouteTrace {
public:
    struct Hop {
        NodusHeadlessGraph* graph{};
        int edge{}, direction{};
        std::string from, to;
        int from_mode{-1}, to_mode{-1};
        int capacity{};
        std::optional<std::uint64_t> occupancy, writes, reads, refused;
        std::optional<double> writes_per_second, reads_per_second;
        bool via_tool{};
    };

    RouteTrace(NodusHeadlessGraph* root, NodusHeadlessGraph* selected, int index, bool edge);
    ~RouteTrace();
    RouteTrace(const RouteTrace&) = delete;
    RouteTrace& operator=(const RouteTrace&) = delete;
    const std::vector<Hop>& hops() const { return hops_; }
    const std::string& origin() const { return origin_; }
    bool sample();

private:
    struct Observer {
        NodusHeadlessGraph* graph{};
        std::uint64_t group{};
        std::vector<std::size_t> hops;
        std::vector<std::uint64_t> previous;
    };
    std::string origin_;
    std::vector<Hop> hops_;
    std::vector<Observer> observers_;
};

}
