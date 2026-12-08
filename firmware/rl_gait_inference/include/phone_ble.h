#pragma once
#include <stdint.h>

namespace phone_ble {

// Odd link IDs identify a connected peer. Any change invalidates queued commands.
struct Command {
  uint32_t link;
  uint8_t opcode;
  uint8_t value;
};

void begin();
void print_pairing_code();
uint32_t link_id();
bool receive(Command& command);
void notify(const uint8_t (&data)[20]);

}  // namespace phone_ble
