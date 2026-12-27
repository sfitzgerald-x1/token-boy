// Scripted headless mGBA run.  harness rom.gba cmd...
//   press:KEY  hold one key 4 frames        frames:N     run N frames
//   until:STATE[:maxframes]  wait for report.state    ntok:N[:maxframes]  wait for N generated tokens
//   record:N:prefix  N frames, saving every 6th as prefixNNNN.png    stack:HEXADDR  untouched bytes above HEXADDR (end of .bss)
//   online:N  wait for link mode on/off    type:TEXT  type lowercase letters, spaces and . , ' ? on the keyboard
//   sleep:MS  let the bridge catch up; emulated time stands still
//   kbd:TEXT  type on the adapter's keyboard; ^ typing on, | Enter, ~ Tab    pics:N  wait for the Nth picture
//   slow:TEXT  like kbd, at typing speed    mode:N  wait for video mode N    pace:US  microseconds per frame, 0 = flat out
//   rec:N  from now on append every Nth frame and the held buttons to $GBA_REC, 0 = pause    mark:TEXT  caption for the next frame
//   save:PATH write an mGBA save state
//   want:N  run the next benchmark for N tokens
//   profile:N:out.csv  single-step N million cycles, cycles per 4-byte PC bucket
//   turn:N[:maxframes]  wait for N replies   shot:file.png   text  print the screen's words   report   cycles:file.csv
#include <mgba/core/core.h>
#include <mgba/core/log.h>
#include <mgba/core/timing.h>
#include <mgba/internal/arm/arm.h>
#include <mgba-util/vfs.h>
#include <mgba-util/image/png-io.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "../src/report.h"
#include "link_driver.c"
#include <mgba/core/serialize.h>
#include <mgba-util/vfs.h>
static struct mCore *core; static mColor px[256 * 160];
static void quiet(struct mLogger *l, int c, enum mLogLevel lv, const char *f, va_list a) { (void)l; (void)c; if (lv & (mLOG_FATAL | mLOG_ERROR)) { vfprintf(stderr, f, a); fputc('\n', stderr); } }
static uint32_t rd(size_t off) { return core->busRead32(core, 0x02000000 + (uint32_t)off); }
#define F(f) rd(offsetof(Report, f))
// With a bridge attached emulated time is held back, so its replies are not outpaced: 120 frames a second, or pace:US.
static int pace = -1, held_keys, rec_every, rec_frames; static FILE *rec, *marks;
static void step(void) {
    static double next; static unsigned n;
    core->runFrame(core);
    if (rec && rec_every && n++ % rec_every == 0) { uint32_t k = held_keys; fwrite(&k, 4, 1, rec); for (int y = 0; y < 160; y++) fwrite(px + y * 256, 4, 240, rec); rec_frames++; }
    if (pace < 0) pace = getenv("GBA_LINK_PORT") ? 8333 : 0;
    if (!pace) return;
    double now = _now(); if (next < now - 0.1) next = now;
    next += pace * 1e-6; if (next > now) usleep((next - now) * 1e6);
}
static void keys(int k) { held_keys = k; core->setKeys(core, k); }
static void wait_field(size_t off, uint32_t v, int ge, int max) {
    int i = 0; for (; i < max; i++) { uint32_t c = rd(off); if (ge ? c >= v : c == v) return; step(); }
    fprintf(stderr, "TIMEOUT: field %zu is %u, wanted %u\n", off / 4, rd(off), v); exit(3);
}
static void tap(int n) {
    keys(1 << n); for (int j = 0; j < 4; j++) step();
    keys(0); for (int j = 0; j < 4; j++) step();
}
static void shot(const char *a) {
    struct VFile *f = VFileOpen(a, O_WRONLY | O_CREAT | O_TRUNC); png_structp p = PNGWriteOpen(f); png_infop in = PNGWriteHeader(p, 240, 160, mCOLOR_NATIVE);
    PNGWritePixels(p, 240, 160, 256, px, mCOLOR_NATIVE); PNGWriteClose(p, in); f->close(f);
}
int main(int ac, char **av) {
    static struct mLogger lg = {.log = quiet}; mLogSetDefaultLogger(&lg);
    core = mCoreFind(av[1]); if (!core) return 1;
    core->init(core); mCoreInitConfig(core, NULL); core->setVideoBuffer(core, px, 256);
    if (!mCoreLoadFile(core, av[1])) return 1;
    linkBridgeAttach(core); // when GBA_LINK_PORT is set
    core->reset(core);
    for (int i = 2; i < ac; i++) {
        char *a = strchr(av[i], ':'); if (a) *a++ = 0; char *b = a ? strchr(a, ':') : 0; if (b) *b++ = 0;
        int max = b ? atoi(b) : 3600;
        if (!strcmp(av[i], "frames")) for (int n = atoi(a); n--;) step();
        else if (!strcmp(av[i], "press")) {
            static const char *k[] = {"A", "B", "SELECT", "START", "RIGHT", "LEFT", "UP", "DOWN", "R", "L"}; int n = 0;
            while (n < 10 && strcmp(k[n], a)) n++;
            if (n == 10) return 2;
            tap(n);
        } else if (!strcmp(av[i], "until")) wait_field(offsetof(Report, state), atoi(a), 0, max);
        else if (!strcmp(av[i], "want")) core->busWrite32(core, 0x02000000 + offsetof(Report, want), atoi(a));
        else if (!strcmp(av[i], "online")) wait_field(offsetof(Report, online), atoi(a), 0, 600);
        else if (!strcmp(av[i], "save")) { struct VFile *f = VFileOpen(a, O_CREAT | O_TRUNC | O_RDWR); if (!mCoreSaveStateNamed(core, f, 0)) return 2; f->close(f); }
        else if (!strcmp(av[i], "pics")) wait_field(offsetof(Report, pics), atoi(a), 1, 14000);
        else if (!strcmp(av[i], "kbd")) for (; *a; a++) _kput(*a == '|' ? 13 : *a == '~' ? 9 : *a == '^' ? 15 : *a);
        else if (!strcmp(av[i], "slow")) for (; *a; a++) { _kput(*a == '|' ? 13 : *a == '^' ? 15 : *a); for (int n = 4; n--;) step(); }
        else if (!strcmp(av[i], "mode")) { int n = 14000; while (n-- && (core->busRead16(core, 0x04000000) & 7) != (unsigned) atoi(a)) step(); if (n < 0) { fprintf(stderr, "TIMEOUT: screen mode\n"); return 3; } }
        else if (!strcmp(av[i], "pace")) pace = atoi(a);
        else if (!strcmp(av[i], "rec")) { rec_every = atoi(a); if (!rec) { rec = fopen(getenv("GBA_REC"), "wb"); char nm[512]; snprintf(nm, sizeof nm, "%s.marks", getenv("GBA_REC")); marks = fopen(nm, "w"); if (!rec || !marks) return 2; } }
        else if (!strcmp(av[i], "mark")) fprintf(marks, "%d\t%s\n", rec_frames, a);
        else if (!strcmp(av[i], "sleep")) usleep(atoi(a) * 1000);
        else if (!strcmp(av[i], "type")) for (; *a; a++) {
            static const char keys[] = "qwertyuiopasdfghjkl'zxcvbnm,.?"; static int x, y; // assumes the cursor starts at q
            int t = *a == ' ' ? 33 : (int)(strchr(keys, *a) - keys), n;
            if (t < 0) return 2;
            for (; y != t / 10; y = (y + 1) % 4) tap(7);
            if (t == 33) { if (x < 2 || x > 4) { for (n = 0; !(x >= 2 && x < 5) && n < 4; n++) { x = x < 2 ? 3 : x < 5 ? 5 : x < 7 ? 8 : 0; tap(4); } } }
            else for (; x != t % 10; x = (x + 1) % 10) tap(4);
            tap(0);
        }
        else if (!strcmp(av[i], "ntok")) wait_field(offsetof(Report, ntok), atoi(a), 1, max);
        else if (!strcmp(av[i], "turn")) wait_field(offsetof(Report, turn), atoi(a), 1, max);
        else if (!strcmp(av[i], "shot")) {
            step(); shot(a);
        } else if (!strcmp(av[i], "text")) {
            for (int y = 0; y < 20; y++) { char l[31] = {0}; for (int x = 0; x < 30; x++) { int t = core->busRead16(core, 0x06003800 + y * 64 + x * 2) & 1023; l[x] = t < 95 ? t + 32 : ' '; } puts(l); }
            puts("====");
        } else if (!strcmp(av[i], "record")) {
            static int id; char nm[512];
            for (int n = 0; n < atoi(a); n++) { step(); if (n % 6 == 0) { snprintf(nm, sizeof nm, "%s%04d.png", b, id++); shot(nm); } }
        } else if (!strcmp(av[i], "stack")) {
            uint32_t p = strtoul(a, 0, 16), q = p; while (!core->busRead32(core, q)) q += 4;
            printf("untouched stack: %u bytes\n", q - p);
        } else if (!strcmp(av[i], "cycles")) {
            FILE *f = fopen(a, "w"); uint32_t n = F(ntok); if (n > 640) n = 640;
            for (uint32_t j = 0; j < n; j++) fprintf(f, "%u,%u\n", j, rd(offsetof(Report, tok_cycles) + 4 * j)); fclose(f);
        } else if (!strcmp(av[i], "profile")) {
            static uint64_t h[2][0x10000]; struct ARMCore *cpu = core->cpu;
            uint64_t t0 = mTimingGlobalTime(core->timing), t = t0, end = t0 + 1000000ull * atoi(a);
            while (t < end) {
                uint32_t pc = cpu->gprs[15] - 4; core->step(core);
                uint64_t n = mTimingGlobalTime(core->timing); int r = pc >> 24 == 8;
                if (r || pc >> 24 == 3) h[r][(pc & 0x3FFFF) >> 2] += n - t;
                t = n;
            }
            FILE *f = fopen(b, "w"); for (int r = 0; r < 2; r++) for (int j = 0; j < 0x10000; j++) if (h[r][j]) fprintf(f, "%u,%llu\n", (r ? 0x08000000 : 0x03000000) + j * 4, h[r][j]); fclose(f);
        } else if (!strcmp(av[i], "report")) {
            double c = F(kcycles) * 1024.0; uint32_t n = F(ntok);
            printf("state %u prompt %u ctx %u ntok %u hash %08x cycles/tok %.0f tok/s %.3f prefill tok/s %.3f prof%%", F(state), F(prefill_tok), F(ctx), n, F(hash),
                   n ? c / n : 0, c ? 16777216.0 * n / c : 0, 16384.0 * F(prefill_tok) / F(prefill_kcycles));
            for (int j = 0; j < 4; j++) printf(" %.1f", 100.0 * rd(offsetof(Report, prof) + 4 * j) / (c ? c : 1)); puts("");
        } else return 2;
    }
    core->deinit(core); return 0;
}
