#include "link.h"
#define R16(a) (*(volatile u16 *)(0x04000000 + (a)))
#define SIODATA32 (*(volatile u32 *)0x04000120)
static u8 q[64]; static u8 qr, qw, kq[64], kr, kw; // small: getc drains it before asking for more
void link_init(void) { R16(0x134) = 0; R16(0x128) = 0x1001; qr = qw = 0; }
void link_flush(void) { qr = qw; } // normal mode, 32-bit, internal clock, 256 kHz
int link_xfer(const u8 *tx, int n, u8 rx[3]) {
    u32 w = (0xA0u | n) << 24;
    for (int i = 0; i < n; i++) w |= (u32)tx[i] << (16 - 8 * i);
    SIODATA32 = w;
    R16(0x128) = 0x1081;
    for (int t = 0; R16(0x128) & 0x80; t++) if (t > 20000) return -1;
    w = SIODATA32;
    if (w >> 26 == 0x2C) { for (int i = 0; i < (int)(w >> 24 & 3); i++) if ((u8)(kw - kr) < 64) kq[kw++ & 63] = w >> (16 - 8 * i); return 0; }
    if (w >> 26 != 0x28) return -1;
    n = w >> 24 & 3;
    for (int i = 0; i < n; i++) rx[i] = w >> (16 - 8 * i);
    return n;
}
static int pump(const u8 *tx, int n) {
    u8 rx[3];
    int r = link_xfer(tx, n, rx);
    for (int i = 0; i < r; i++) { q[qw & 63] = rx[i]; qw++; }
    return r;
}
int link_send(const char *s, int n) {
    while (n > 0) {
        int k = n > 3 ? 3 : n;
        if ((u8)(qw - qr) > 60) qr += 3; // only possible if the bridge talks over us; drop the oldest
        if (pump((const u8 *)s, k) < 0) return -1;
        s += k; n -= k;
    }
    return 0;
}
int link_kbd(void) {
    if (kr == kw && (u8)(qw - qr) < 58) pump(0, 0);
    return kr == kw ? -1 : kq[kr++ & 63];
}
int link_getc(void) {
    if (qr == qw && pump(0, 0) < 0) return -2;
    return qr == qw ? -1 : q[qr++ & 63];
}
