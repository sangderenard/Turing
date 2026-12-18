#pragma once
// The Blueprint's LC fiber and DVI-D cable: the transmitter on the Blueprint's board, the receiver on Walk / Collide,
// and the DVI-D output and the ceiling projector's input.
#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

struct ITool;

namespace studio::machines {
inline constexpr char blueprint_publish_tool[] = "nodus.studio.blueprint.publish";
inline constexpr char blueprint_receive_tool[] = "nodus.studio.blueprint.receive";
inline constexpr char blueprint_video_tx_tool[] = "nodus.studio.blueprint.video_tx";
inline constexpr char blueprint_video_rx_tool[] = "nodus.studio.blueprint.video_rx";
inline constexpr std::size_t blueprint_block_bytes = 4 * 1024 * 1024;
// The map as the house was exported: its manifest text, mesh and projection slide, read once at load.
struct BlueprintAssets { std::vector<std::uint8_t> manifest, mesh, slide; };
// The transmitter's front panel for the shell's view.
struct BlueprintStatus {
    std::int64_t channel{}, reference{}, wall{}, revision{};
    bool operator==(const BlueprintStatus&) const = default;
};
// Transmitter pins: 0 fiber out (u8 tensors: 'M' manifest, 'G' mesh block, 'S' slide block), 1 presses in (int64:
// 1, 2 channel; 3, 4 previous or next card; 5 publish a new revision; 6 wall), 2 status out (BlueprintStatus).
ITool* make_blueprint_publisher(std::shared_ptr<const BlueprintAssets> assets, std::int64_t cards);
// Receiver pins: 0 fiber in, 1 every packet out to Walk / Collide's view, checked for kind and size; a bad packet
// goes out as an 'E' packet holding its reason, and the receiver stops.
ITool* make_blueprint_receiver();
// DVI-D output pins: 0 frame out, 1 frame in (u8 tensor; the newest waits). Projector input pins: 0 in, 1 frame out.
ITool* make_blueprint_video_out();
ITool* make_blueprint_video_in();
} // namespace studio::machines
