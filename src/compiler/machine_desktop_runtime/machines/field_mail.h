// A table's mail slot: a row in a machine's own table that takes mail on a wire and writes it into the table's
// fields (appends a line to a text mailbox, or sets a text, an int64 or a float64), and drains named reply
// mailboxes back out on its other wire. Machine code: compiled with STUDIO_MACHINE_ROW.
#pragma once

#include <array>
#include <cstdint>
#include <string>
#include <vector>

struct ITool;

namespace studio::machines {

struct FieldMail {
    enum Op : std::int32_t { append_text, set_text, set_i64, set_f64 };
    std::array<char,32> field{};
    std::int32_t op{};
    std::uint32_t length{};
    std::uint64_t tag{};                 // returned with a refusal
    std::int64_t i{};
    double d{};
    std::array<char,2048> text{};
};

struct FieldReport {
    enum Kind : std::int32_t { drained, refused };
    std::array<char,32> field{};
    std::int32_t kind{};
    std::uint32_t length{};
    std::uint64_t tag{};
    std::array<char,2048> text{};        // a drained mailbox, in pieces when it is longer
};

// Pins: 0 mail in (FieldMail), 1 reports out (FieldReport).
ITool* make_field_mail(std::string id, std::vector<std::string> drained);

} // namespace studio::machines
