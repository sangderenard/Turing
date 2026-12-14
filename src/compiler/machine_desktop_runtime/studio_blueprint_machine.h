#pragma once

#include "studio_property_scene.h"
#include "nodus_headless_abi.h"

#include <cstdint>
#include <iosfwd>

namespace studio {
class BlueprintMachine {
public:
    struct Endpoint {
        NodusHeadlessGraph* canvas{};
        int holder{-1}, row{-1};
    };
    struct Spawn { std::string identity, room; Vec eye; bool local{}; };
    struct Card { std::string title, identity, room, drawing; std::vector<std::string> details; };

    explicit BlueprintMachine(std::string board);
    ~BlueprintMachine();
    const std::string& identity() const { return board_; }
    void boot(NodusHeadlessGraph* root, NodusHeadlessGraph* house, Endpoint source, Endpoint sink,
              const std::filesystem::path& folder, Endpoint video, const std::string& video_board,
              Endpoint buffer, int buffer_slots);
    const std::vector<Spawn>& spawns() const;
    const std::string& map_identity() const;
    const std::string& collision() const;
    std::vector<float> take_geometry();
    std::vector<uint8_t> take_slide();
    int channel() const;
    std::size_t reference() const;
    const Card& card() const { return cards_.at(reference()); }
    const std::vector<Card>& reference_cards() const { return cards_; }
    std::size_t card_count() const { return cards_.size(); }
    bool wall_enabled() const;
    const std::vector<uint8_t>& send_video(std::vector<uint8_t> pixels);
    void control(int command);
    void verify(std::ostream& receipt);
    void verify_video_buffer(std::ostream& receipt);

private:
    struct Transport;
    std::unique_ptr<Transport> packet_;
    std::string board_;
    std::vector<Card> cards_;
    NodusHeadlessGraph* root_{}, *canvas_{};
    int table_{-1};
    bool publisher_registered_{}, receiver_registered_{};
    bool video_tx_registered_{}, video_rx_registered_{};
    NodusHeadlessGraph* video_buffer_{};
    int video_buffer_edge_{-1};
    std::int64_t& field(const char* name) const;
};
} // namespace studio
