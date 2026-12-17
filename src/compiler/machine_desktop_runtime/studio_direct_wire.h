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
