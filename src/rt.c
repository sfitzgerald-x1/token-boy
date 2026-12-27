// The few compiler runtime calls clang emits for ARMv4T
#include "model.h"
typedef unsigned long size_t_;
void *memset(void *d, int c, size_t_ n) { volatile u8 *p = d; while (n--) *p++ = c; return d; }
void *memcpy(void *d, const void *s, size_t_ n) {
    u8 *p = d; const u8 *q = s;
    if (!(((u32)d | (u32)s) & 3)) for (; n >= 4; n -= 4, p += 4, q += 4) *(volatile u32 *)p = *(const u32 *)q;
    while (n--) *(volatile u8 *)p++ = *q++;
    return d;
}
void __aeabi_memset(void *d, size_t_ n, int c) { memset(d, c, n); }
void __aeabi_memclr(void *d, size_t_ n) { memset(d, 0, n); }
void __aeabi_memclr4(void *d, size_t_ n) { memset(d, 0, n); }
void __aeabi_memclr8(void *d, size_t_ n) { memset(d, 0, n); }
void __aeabi_memcpy(void *d, const void *s, size_t_ n) { memcpy(d, s, n); }
void __aeabi_memcpy4(void *d, const void *s, size_t_ n) { memcpy(d, s, n); }
void __aeabi_memcpy8(void *d, const void *s, size_t_ n) { memcpy(d, s, n); }
__attribute__((section(".iwram.text"), noinline)) u64 udivmod(u32 n, u32 d) { // quotient low, remainder high
    u32 q = 0, r = 0;
    if (n < d) return (u64)n << 32;
    for (int i = 31; i >= 0; i--) {
        r = r << 1 | (n >> 31); n <<= 1; q <<= 1;
        if (r >= d) { r -= d; q |= 1; }
    }
    return (u64)r << 32 | q;
}
u64 __aeabi_uidivmod(u32 n, u32 d) { return udivmod(n, d); }
u32 __aeabi_uidiv(u32 n, u32 d) { return (u32)udivmod(n, d); }
s32 __aeabi_idiv(s32 n, s32 d) {
    u32 q = (u32)udivmod(n < 0 ? -(u32)n : (u32)n, d < 0 ? -(u32)d : (u32)d);
    return (n ^ d) < 0 ? -(s32)q : (s32)q;
}
u64 __aeabi_idivmod(s32 n, s32 d) { s32 q = __aeabi_idiv(n, d); return (u64)(u32)(n - q * d) << 32 | (u32)q; }
