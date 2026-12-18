#pragma once
// The house network's rows: the Ethernet route-order card, the RestRoute dispatcher and the SpeakToMe Bridge's I/O.
#include <array>
#include <cstddef>
#include <cstdint>

struct ITool;

namespace studio::machines {
// A route order: serial, address, port. Its reply: serial, local port, action count.
using RestOrder = std::array<std::int64_t,3>;
inline constexpr char rest_card_tool[] = "nodus.studio.ethernet.route_orders";
inline constexpr char rest_service_tool[] = "nodus.studio.rest_route.dispatch";
inline constexpr char bridge_io_tool[] = "nodus.studio.speaktome_bridge.fiber";
inline constexpr std::size_t bridge_request_bytes = 8192, bridge_reply_bytes = 196608;
// The route table's compiled lookups (its chip), loaded with the house.
using NativeRestLookup = void (*)(std::int32_t,const std::int64_t*,const std::int64_t*,const std::int64_t*,std::int64_t,
                                  std::int64_t,std::int64_t*);
// Pins: 0 orders in, 1 request out, 2 reply in, 3 results out.
ITool* make_ethernet_orders();
// Pins: request_i in, reply_i out, for each card i. Reads its own table's route columns.
ITool* make_rest_dispatch(std::size_t cards, std::size_t routes, NativeRestLookup resolve, NativeRestLookup actions);
// Pins: 0 request (u8 tensor), 1 response (u8 tensor), 2 route request, 3 route reply. Flow: If.
ITool* make_speaktome_bridge_io(std::int64_t ip, int port);
} // namespace studio::machines
