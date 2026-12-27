// Link-port byte stream to bridge.py. The GBA is the clock master in 32-bit normal mode at 256 kHz.
#pragma once
#include "model.h"
enum { SOH = 1, ETX = 3, EOT = 4, ENQ = 5, FF = 12, SO = 14, SI = 15, DC1 = 17, DC2 = 18, DC3 = 19, DC4 = 20, NAK = 21, SYN = 22, CAN = 24, EM = 25, SUB = 26, FS = 28, GS = 29, RS = 30, US = 31 }; // see tools/bridge.py
void link_init(void);
int link_xfer(const u8 *tx, int n, u8 rx[3]); // send n <= 3 bytes, returns bytes received, or -1 with nothing plugged in
int link_send(const char *s, int n);          // 0 ok, -1 unplugged. Bytes arriving meanwhile are queued
int link_kbd(void);                           // next byte typed on the adapter's keyboard, -1 none; asks the adapter when idle
void link_flush(void);                        // forget received bytes
int link_getc(void);                          // next received byte, -1 none yet, -2 unplugged
