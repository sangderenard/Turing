#pragma once
// The object store (bulletin object-register-2026-12-17): the house's objects, one table per class on the Objects
// canvas the House Map Server's object store board holds. Each class table's object holds every instance of the class
// as columns; its row applies orders addressed by identity and sends only what changed. The board's own row takes
// every order on one input, routes each to its class, and sends every class's changes on one output.
#include "tool_api.h"
#include <cstdint>
#include <string>
#include <vector>

namespace studio::machines {
// An order addressed by identity: the object's class, its column there, the field (its index in the class), and the
// new value: the field's storage class's bytes, little end first (4 for an int32, 8 for an int64 or a handle).
struct ObjectOrder {
    std::uint32_t object_class{}, column{}, field{}, reserved{};
    std::uint64_t value{};
};
// A class's changes, on its row's output and on the board's: a U8 tensor holding this header, then `entries` runs,
// each an ObjectRun followed by its bytes. An offset is bytes from the start of the class's object, as its table
// class lays it out (table_object.h), so a receiver keeps the object without reading the class.
struct ObjectChanges { std::uint32_t object_class{}, entries{}; std::uint64_t object_bytes{}; };
struct ObjectRun { std::uint64_t offset{}, bytes{}; };
// A field of a class as the table lays it out.
struct ObjectField { std::string name; std::uint64_t count{}, itemsize{}, offset{}; };
// What the store adds to every class, after its parts: the picture an object shows (a tensor handle, which the
// receiver of the changes takes) and its revision, which moves with every new picture.
inline constexpr const char* object_texture_field = "@texture";
inline constexpr const char* object_texture_revision_field = "@texture_revision";

// A class table's row: 0 orders in (ObjectOrder), 1 changes out. Its first turn sends the whole object.
ITool* make_object_class_row(const char* id, std::uint32_t object_class, std::vector<ObjectField> fields,
                             std::uint64_t object_bytes);
// The board's row: 0 orders in, 1 changes out, 2 changes in (every class's), then one order output per class.
ITool* make_object_store_row(const char* id, std::uint32_t classes);
inline constexpr int object_store_first_class = 3;
} // namespace studio::machines
