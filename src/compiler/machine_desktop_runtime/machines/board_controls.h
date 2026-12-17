// A board's controls: the last gate row of a socketed board's table. A hand on the board's knobs and switches, and
// a supply on its inlets, arrive as orders on its wire; on the board's turn it writes them into its own table's
// fields before the chip runs. A pulse stays set for one turn of the board. Machine code: STUDIO_MACHINE_ROW.
#pragma once

#include <array>
#include <cstdint>
#include <string>

struct ITool;

namespace studio::machines {

struct BoardControl {
    enum Op : std::int32_t { set, add, cycle, pulse, fill };
    std::array<char,32> field{};   // the board's field
    std::int32_t index{}, op{};    // the element (fill: every element)
    double value{}, lo{}, hi{};    // add clamps to [lo, hi]; cycle steps by value modulo hi
};

// What the house's control desk carries: which board, and the control.
struct BoardControlOrder {
    std::int32_t board{};
    BoardControl control;
};

// Pin 0: controls in (BoardControl).
ITool* make_board_controls(std::string id);
// The house's control desk. Pin 0: orders in (BoardControlOrder); pins 1..boards: each board's controls out.
ITool* make_control_desk(std::string id, int boards);

// A board's work gate: the chip runs only on a turn after a work request has arrived (any int32 on pin 0); each
// run's count leaves on pin 1 (uint64), so whoever asked knows the answer on the card's outputs is fresh.
ITool* make_work_gate(std::string id);

} // namespace studio::machines
