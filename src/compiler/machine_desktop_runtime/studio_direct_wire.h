#pragma once

#include "nodus_headless_abi.h"

#include <stdexcept>
#include <string>

namespace studio {

// One direct wire from a row port on one canvas to a row port on another canvas of the same tree: a single FIFO the
// top of the tree owns (nodus_headless_connect_across). No canvas port is declared on any canvas and no holder row
// relays it. Both canvases must have been reached through nodus_headless_row_canvas so each knows its parent.
inline int direct_wire(NodusHeadlessGraph* from, int from_module, int from_contact,
                       NodusHeadlessGraph* to, int to_module, int to_contact,
                       const NodusHeadlessFifoConfig& fifo, const std::string& name, bool on_change = false) {
    char error[256]{};
    const int wire = nodus_headless_connect_across(from, from_module, from_contact, to, to_module, to_contact,
                                                   name.c_str(), &fifo, error, sizeof(error));
    if (wire < 0) throw std::runtime_error("Cannot lay the direct wire " + name + ": " + error);
    if (on_change && !nodus_headless_set_wire_on_change(from, wire, 1))
        throw std::runtime_error("Cannot set the direct wire " + name + " to advance on change");
    return wire;
}

// The top of the tree a canvas is in.
inline NodusHeadlessGraph* tree_of(NodusHeadlessGraph* canvas) {
    while (canvas)
        if (auto* up = nodus_headless_canvas_parent(canvas, nullptr, nullptr)) canvas = up;
        else break;
    return canvas;
}

// One end of a declared cable: the table's place in its tree, its row, its port (a declared name or an index).
inline std::string cable_end(NodusHeadlessGraph* canvas, int table, int row, const std::string& port) {
    char place[512]{};
    if (nodus_headless_place_of(canvas, table, place, sizeof(place)) <= 0)
        throw std::runtime_error("A cable end has no place in its tree");
    return std::string(place) + "." + std::to_string(row) + ":" + port;
}

// A cable the house declares, laid by Nodus (nodus_headless_lay_cable): "<end> > <end>" and its whole contract as text.
// Returns the edge or wire Nodus made.
inline int lay_cable(NodusHeadlessGraph* tree, const std::string& from, const std::string& to, const std::string& contract) {
    char error[256]{};
    int32_t kind{};
    const auto pair = from + " > " + to;
    const int made = nodus_headless_lay_cable(tree, pair.c_str(), contract.c_str(), &kind, error, sizeof(error));
    if (made < 0) throw std::runtime_error("Cannot lay the cable " + pair + ": " + error);
    return made;
}

// A cable on a direct wire pulled or reseated. `tree` is any canvas of the wire's tree.
inline void seat_direct_wire(NodusHeadlessGraph* tree, int wire, bool seated, const std::string& name) {
    if (!nodus_headless_set_wire_plugged(tree, wire, seated ? 1 : 0) ||
        nodus_headless_wire_plugged(tree, wire) != (seated ? 1 : 0))
        throw std::runtime_error("Cannot " + std::string(seated ? "seat " : "unplug ") + name);
}

inline bool direct_wire_seated(NodusHeadlessGraph* tree, int wire) {
    return tree && wire >= 0 && nodus_headless_wire_plugged(tree, wire) == 1;
}

}  // namespace studio
