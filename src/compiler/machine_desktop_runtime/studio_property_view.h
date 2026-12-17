#pragma once
#ifdef STUDIO_MACHINE_ROW
#error "Machine code cannot include studio_property_view.h: a machine reads its pins, its own table and the system calls it drives, never the shell."
#endif

#include <filesystem>

struct StudioHdrCapture {
    std::filesystem::path output;
    std::filesystem::path still_input;
    int width = 3840, height = 2160, tile = 1024;
    double exposure{};
    bool check_tiles{};
    bool rack_output{};
};

// The optional walk view of machine_shell. An empty receipt opens the live UI.
int run_studio_property(const std::filesystem::path& property,
                        const std::filesystem::path& receipt = {}, const StudioHdrCapture& hdr = {},
                        bool benchmark_cull = false, bool safety = false, bool benchmark_render = false,
                        bool benchmark_live = false);
int run_studio_still_job(const std::filesystem::path& property);
