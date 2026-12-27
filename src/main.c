// GBA front end: tile-mode chat screen, on-screen keyboard, benchmark.
#include "engine.h"
#include "report.h"
#include "link.h"
#include "words.h"
#define R16(a) (*(volatile u16 *)(0x04000000 + (a)))
#define PAL ((volatile u16 *)0x05000000)
#define VRAM16 ((volatile u16 *)0x06000000)
#define MAP ((volatile u16 *)0x06003800)      // screenblock 7; tiles sit below it, KV cache above 0x06004000
#define DECO ((volatile u16 *)0x06003000)     // screenblock 6: panels, keys and message bands, behind the text
#define HEAD ((volatile u16 *)0x06002800)     // screenblock 5: header text, shifted down 3 pixels to sit in a taller bar
#define SHOW 0x700
#define KV_VRAM ((void *)0x06004000)
#define IRQ_VEC (*(void (*volatile *)(void))0x03007FFC)
#define IRQ_BIOS (*(volatile u16 *)0x03007FF8)
#define CLOCK 16777216u
extern const Model __model;
extern const u8 font5x7[95][5];

__attribute__((section(".ewram.report"))) Report rep;
static EWRAM_BSS u32 kv_ew[KV_EWRAM_BYTES / 4];

enum { K_A = 1, K_B = 2, K_SEL = 4, K_START = 8, K_RIGHT = 16, K_LEFT = 32, K_UP = 64, K_DOWN = 128, K_R = 256, K_L = 512 };
enum { P_TEXT, P_USER, P_BAR, P_KEY, P_KEYSEL, P_DIM, P_INPUT, P_GOOD }; // palette banks
#define RGB(r, g, b) ((r) | (g) << 5 | (b) << 10)
enum { T_CURSOR = 95, T_FILL = 96, T_DOT = 105, T_COIN, T_LAMP, // T_FILL..+8: bar cells with 0..8 pixels lit
       D_LEFT, D_MID, D_RIGHT, D_ONE, D_BAND, D_BANDL, D_PANEL, D_PANELT, D_HEAD0, D_HEAD1, T_LOGO, T_END = T_LOGO + 28 };
enum { B_KEY = 8, B_SEL, B_CHIP, B_FIELD, B_BADGE, B_DECO, B_LOGO }; // palette banks of the box shapes and the rest

// ---- time and input ----
static volatile u32 frames, pressed;
static u32 held, repeat_at;
IWRAM_CODE static void on_irq(void) {
    static u16 last;
    u16 f = R16(0x202);
    if (f & 1) {
        u16 k = ~R16(0x130) & 0x3FF;
        frames++;
        pressed |= k & ~last;
        if (k & ~last & 0xF2) { held = k & 0xF2; repeat_at = frames + 18; }      // d-pad and B repeat
        else if (!(k & held)) held = 0;
        else if (frames >= repeat_at) { pressed |= held; repeat_at = frames + 5; }
        last = k;
    }
    R16(0x202) = f; IRQ_BIOS |= f;
}
static u32 take_keys(void) { R16(0x208) = 0; u32 k = pressed; pressed = 0; R16(0x208) = 1; return k; }
static void wait_frame(void) { u32 f = frames; while (f == frames) __asm__ volatile("swi 0x020000" ::: "r0", "r1", "r2", "r3", "r12", "lr", "memory"); }
IWRAM_CODE u32 cycles_now(void) {
    u32 h = R16(0x10C), l = R16(0x108), h2 = R16(0x10C);
    if (h != h2) l = R16(0x108);
    return h2 << 16 | l;
}

// ---- drawing ----
static void cell(int x, int y, int tile, int pal) { // a glyph, and the background that goes with its palette
    if (!y) { HEAD[x] = tile | pal << 12; return; }
    MAP[y * 32 + x] = tile | pal << 12;
    DECO[y * 32 + x] = pal == P_KEY || pal == P_INPUT ? D_PANEL | B_DECO << 12 : 0;
}
static void box(int x, int y, int w, int bank) { // a rounded box behind w cells
    for (int i = 0; i < w; i++) DECO[y * 32 + x + i] = (w == 1 ? D_ONE : !i ? D_LEFT : i == w - 1 ? D_RIGHT : D_MID) | bank << 12;
}
static void clear_rows(int y0, int y1, int pal) { for (int y = y0; y < y1; y++) for (int x = 0; x < 30; x++) cell(x, y, 0, pal); }
static int text(int x, int y, const char *s, int pal) { for (; *s && x < 30; s++) cell(x++, y, *s - 32, pal); return x; }
static char *put_u(char *p, u32 v) { char t[10]; int n = 0; do t[n++] = '0' + v % 10; while (v /= 10); while (n) *p++ = t[--n]; *p = 0; return p; }
static char *put_s(char *p, const char *s) { while (*s) *p++ = *s++; *p = 0; return p; }
static char *put_fix2(char *p, u32 v100) { p = put_u(p, v100 / 100); *p++ = '.'; *p++ = '0' + v100 / 10 % 10; *p++ = '0' + v100 % 10; *p = 0; return p; }
static u32 rate100(u32 tok, u32 cyc) { // tok/s * 100 without 64-bit division
    u32 k = cyc >> 10; return k ? tok * ((CLOCK >> 10) * 100) / k : 0;
}

static void set_palette(void) {
    static const u16 pal[8][3] = { // text, empty part of a progress bar, soft right edge that fills out the thin font
        {RGB(30, 30, 31), 0, RGB(12, 12, 17)}, {RGB(25, 22, 31), 0, RGB(13, 11, 21)}, {RGB(31, 31, 31), 0, RGB(20, 17, 29)},
        {RGB(28, 28, 31), 0, RGB(16, 16, 24)}, {RGB(5, 2, 1), 0, RGB(19, 13, 4)}, {RGB(16, 16, 23), 0, RGB(7, 7, 12)},
        {RGB(31, 31, 31), 0, RGB(14, 14, 21)}, {RGB(13, 29, 20), RGB(5, 6, 11), RGB(6, 13, 12)}};
    static const u16 shape[5][4] = { // face, top edge, bottom edge, corners
        {RGB(8, 8, 17), RGB(12, 12, 23), RGB(3, 3, 8), RGB(4, 4, 10)}, {RGB(31, 23, 8), RGB(31, 29, 17), RGB(20, 11, 3), RGB(4, 4, 10)},
        {RGB(6, 6, 14), RGB(8, 8, 17), RGB(3, 3, 8), RGB(4, 4, 10)}, {RGB(1, 1, 4), RGB(1, 1, 3), RGB(8, 7, 17), RGB(4, 4, 10)},
        {RGB(16, 11, 29), RGB(21, 17, 31), RGB(9, 6, 18), RGB(4, 4, 10)}};
    static const u16 deco[15] = {RGB(5, 4, 12), RGB(19, 14, 31), RGB(4, 4, 10), RGB(10, 9, 20), RGB(20, 16, 31), RGB(15, 11, 28), RGB(14, 10, 27), RGB(13, 9, 25),
        RGB(12, 8, 23), RGB(11, 7, 22), RGB(10, 6, 20), RGB(6, 4, 13), RGB(31, 24, 9), RGB(20, 12, 3), RGB(13, 30, 17)};
    PAL[0] = RGB(2, 2, 5);
    for (int i = 0; i < 8; i++) for (int c = 0; c < 3; c++) PAL[i * 16 + 1 + c] = pal[i][c];
    for (int i = 0; i < 8; i++) { PAL[i * 16 + 13] = deco[12]; PAL[i * 16 + 14] = deco[13]; PAL[i * 16 + 15] = deco[14]; }
    for (int i = 0; i < 5; i++) for (int c = 0; c < 4; c++) PAL[(B_KEY + i) * 16 + 1 + c] = shape[i][c];
    for (int c = 0; c < 15; c++) PAL[B_DECO * 16 + 1 + c] = deco[c];
    for (int c = 0; c < 14; c++) PAL[B_LOGO * 16 + 1 + c] = RGB(31, 29 - c, 20 - c); // the logo fades from cream to orange
}
static int font_at(int g, int x, int y) { return x >= 0 && x < 5 && y >= 0 && (font5x7[g][x] >> y & 1); }
static int tile_pixel(int t, int x, int y) { // palette index of one pixel of one tile
    static const u8 coin[8] = {0x3C, 0x7E, 0xE7, 0xE7, 0xE7, 0xE7, 0x7E, 0x3C};
    int edge = (x == 0 || x == 7), end = y == 0 || y == 7;
    if (t < 95) return font_at(t, x - 1, y) ? 1 : font_at(t, x - 2, y) ? 3 : 0;
    if (t == T_CURSOR) return x >= 1 && x < 7 && y >= 6 ? 1 : 0;
    if (t < T_DOT) return y > 1 && y < 6 ? x < t - T_FILL ? 1 : 2 : 0;
    if (t >= T_LOGO) {
        static const char name[] = "TOKEN-BOY";
        int px = ((t - T_LOGO) % 14 * 8 + x), py = (t - T_LOGO) / 14 * 8 + y;
        return px < 108 && font_at(name[px / 12] - 32, px % 12 / 2, py / 2) && py < 14 ? 1 + py : 0;
    }
    switch (t) {
    case T_DOT: return x > 1 && x < 6 && y > 1 && y < 6 && !((x == 2 || x == 5) && (y == 2 || y == 5)) ? 1 : 0;
    case T_COIN: return coin[y] >> x & 1 ? 13 : x > 1 && x < 6 && y > 1 && y < 6 ? 14 : 0;
    case T_LAMP: return x > 1 && x < 6 && y > 1 && y < 6 && !((x == 2 || x == 5) && (y == 2 || y == 5)) ? 15 : 0;
    case D_LEFT: case D_MID: case D_RIGHT: case D_ONE:
        if ((t == D_LEFT || t == D_ONE) && (x == 0 || (x == 1 && end))) return 4;
        if ((t == D_RIGHT || t == D_ONE) && (x == 7 || (x == 6 && end))) return 4;
        return y == 7 ? 3 : y == 0 ? 2 : 1;
    case D_BAND: return 1;
    case D_BANDL: return x == 2 || x == 3 ? 2 : x > 3 ? 1 : 0;
    case D_PANEL: return 3;
    case D_PANELT: return y ? 3 : 4;
    case D_HEAD0: return 5 + (y + 1) / 2;
    case D_HEAD1: return y < 5 ? 9 + (y + 1) / 2 : y == 5 ? 12 : 0;
    }
    return edge;
}
static void video_init(void) {
    R16(0) = 0x80;
    set_palette();
    for (int t = 0; t < T_END; t++)
        for (int y = 0; y < 8; y++) {
            u32 row = 0;
            for (int x = 0; x < 8; x++) row |= (u32)tile_pixel(t, x, y) << 4 * x;
            VRAM16[(t * 8 + y) * 2] = row; VRAM16[(t * 8 + y) * 2 + 1] = row >> 16;
        }
    for (int i = 0; i < 1024; i++) MAP[i] = DECO[i] = HEAD[i] = 0;
    for (int x = 0; x < 30; x++) { DECO[x] = D_HEAD0 | B_DECO << 12; DECO[32 + x] = D_HEAD1 | B_DECO << 12; }
    R16(0x08) = 7 << 8; R16(0x0A) = 6 << 8 | 1; R16(0x0C) = 5 << 8;
    R16(0x10) = R16(0x12) = R16(0x14) = R16(0x16) = R16(0x18) = 0; R16(0x1A) = 512 - 3;
    R16(0) = SHOW;
}

#define COLS 28 // text columns, one blank cell each side
// ---- transcript: ring of finished map rows, word-wrapped as text streams in ----
#define LINES 128
static EWRAM_BSS u16 line[LINES][COLS];
static int cur, col, nlines, scroll, view_h = 12;
static void draw_row(int back) {
    int y = view_h - back;
    if (y < 2) return;
    const u16 *l = line[(cur - back - scroll) & (LINES - 1)];
    int mine = l[0] >> 12 == P_USER; // what the player said gets a band across the screen
    for (int x = 0; x < COLS; x++) MAP[y * 32 + 1 + x] = l[x];
    for (int x = 0; x < 30; x++) DECO[y * 32 + x] = !mine ? 0 : (x ? D_BAND : D_BANDL) | B_DECO << 12;
}
static void draw_transcript(void) { for (int b = 0; b < view_h; b++) draw_row(b); }
static void newline(void) {
    cur = (cur + 1) & (LINES - 1); col = 0; if (nlines < LINES - 1) nlines++;
    for (int i = 0; i < COLS; i++) line[cur][i] = 0;
    draw_transcript();
}
static void put(int c, int pal) {
    if (c == '\n') { newline(); return; }
    if (c < 32 || c > 126) return;
    if (col == COLS) {
        u16 tail[COLS]; int n = 0, from = COLS;
        while (from > 0 && (line[cur][from - 1] & 0xFFF)) from--;
        if (c != ' ' && from > 8) while (from + n < COLS) { tail[n] = line[cur][from + n]; line[cur][from + n] = 0; n++; }
        newline();
        for (; col < n; col++) line[cur][col] = tail[col];
    }
    if (c == ' ' && !col) return;
    line[cur][col++] = (c - 32) | pal << 12;
}
static void logo(void) {
    for (int r = 0; r < 2; r++) { for (int i = 0; i < 14; i++) line[cur][i] = (T_LOGO + r * 14 + i) | B_LOGO << 12; newline(); }
    newline();
}
static void puts_t(const char *s, int pal) { while (*s) put(*s++, pal); draw_row(0); }
static void put_utf8(const char *s, int pal) { // fold the punctuation TinyStories uses to ASCII
    static u32 cp; static int need;
    for (; *s; s++) {
        u8 b = *s;
        if (b < 0x80) { need = 0; put(b, pal); }
        else if (b >= 0xC0) { need = b >= 0xF0 ? 3 : b >= 0xE0 ? 2 : 1; cp = b & (0x3F >> need); }
        else if (need && (cp = cp << 6 | (b & 0x3F), !--need))
            put(cp == 0x2018 || cp == 0x2019 ? '\'' : cp == 0x201C || cp == 0x201D ? '"' : cp == 0x2013 || cp == 0x2014 ? '-' : cp == 0xE9 ? 'e' : '?', pal);
    }
    draw_row(0);
}

static int online; static char remote[20]; // link mode and the hosted model's name
static void status(const char *right) {
    clear_rows(0, 1, P_BAR);
    PAL[P_BAR * 16 + 15] = online ? RGB(13, 30, 17) : RGB(31, 24, 9); // lamp: green online, amber on the GBA's own CPU
    cell(1, 0, T_COIN, P_BAR); text(3, 0, online ? remote : __model.name, P_BAR);
    int n = 0; while (right[n]) n++;
    text(29 - n, 0, right, P_BAR); if (n < 10) cell(27 - n, 0, T_LAMP, P_BAR);
}

// ---- progress within a token: only the big model needs it, but it costs almost nothing ----
static u32 layer_px; // pixels of the 80-pixel bar covered by the transformer layers
static int bar_on, stopping;
static void progress(int step, int total) {
    if (!bar_on) return;
    if (rep.state == ST_GEN && !stopping && (pressed & K_B)) { stopping = 1; text(20, 19, "stopping", P_USER); } // a token can take seconds
    u32 px = total > 0 ? layer_px * step / total : layer_px + ((80 - layer_px) * (u32)step) / (u32)-total;
    for (int i = 0; i < 10; i++) { int p = (int)px - i * 8; cell(1 + i, 19, T_FILL + (p < 0 ? 0 : p > 8 ? 8 : p), P_GOOD); }
}

// ---- keyboard ----
static const char keys[3][31] = {"qwertyuiopasdfghjkl'zxcvbnm,.?", "QWERTYUIOPASDFGHJKL\"ZXCVBNM!-:", "1234567890@#$%&*()+=-/:;\"'!,.?"};
static const char *const questions[] = {
    "What is the capital of Japan?", "Tell me a joke.", "Who walked on the moon first?", "What gas do plants absorb?",
    "Give me a tip for staying healthy.", "Write a short poem about the moon."};
static const char *const asks[] = {
    "Draw a dragon playing a Game Boy.", "Tell me a joke.", "What should I cook tonight?", "Write a haiku about batteries.",
    "Quiz me on space.", "Draw a tiny island at sunset."};
static const char *const samples[] = {
    "Once upon a time", "The little dragon was sad because", "Tom found a big red box.", "One day, a cat named Lily",
    "\"I have an idea,\" said the frog.", "The moon was bright and"};
static const u16 temps[] = {0, 128, 205, 256};
static const char *const temp_names[] = {"0.0", "0.5", "0.8", "1.0"};
#define MAXIN 120
#define MAXIN_ONLINE 240
static EWRAM_BSS char input[MAXIN_ONLINE + 1], sug[NSUG][SUG_LEN], recent[48][SUG_LEN], mlist[32 * 30];
static int qa; // question-and-answer model rather than a story model
static int in_len, kx, ky, shift, temp_i = 2, sample_i;
static int nsug, styped, nrecent, auto_sp, mac; // suggestions, a space we added ourselves, typing on the Mac keyboard

static void draw_input(void) {
    clear_rows(13, 14, P_INPUT);
    int from = in_len > 25 ? in_len - 25 : 0;
    int x = in_len ? text(2, 13, input + from, P_INPUT) : 2;
    if (!in_len) text(3, 13, "say something", P_DIM);
    cell(x, 13, frames & 16 ? T_CURSOR : 0, P_INPUT);
    box(1, 13, 28, B_FIELD);
}
static void draw_sug(void) {
    clear_rows(14, 15, P_INPUT);
    nsug = suggest(input, in_len, recent, nrecent, sug, &styped);
    for (int i = 0; i < nsug; i++) {
        int n = 0; while (sug[i][n]) n++;
        if (n > 11) n = 11;
        int x = i ? 27 - n : 3;
        for (int j = 0; j < n; j++) cell(x + j, 14, sug[i][j] - 32, P_INPUT);
        cell(i ? 28 : 1, 14, (i ? 'R' : 'L') - 32, P_BAR);
        box(i ? x - 1 : 1, 14, n + 3, B_CHIP); box(i ? 28 : 1, 14, 1, B_BADGE);
    }
}
static void draw_keys(void) {
    for (int r = 0; r < 3; r++) for (int c = 0; c < 10; c++) {
        int on = r == ky && c == kx && !mac, p = on ? P_KEYSEL : P_KEY;
        cell(c * 3, 15 + r, 0, p); cell(c * 3 + 1, 15 + r, keys[shift][r * 10 + c] - 32, p); cell(c * 3 + 2, 15 + r, 0, p);
        box(c * 3, 15 + r, 3, on ? B_SEL : B_KEY);
    }
    static const char *const lab[3][4] = {{" SHIFT", "  SPACE ", "  DEL  ", "  SEND  "}, {"  123 ", "  SPACE ", "  DEL  ", "  SEND  "}, {"  abc ", "  SPACE ", "  DEL  ", "  SEND  "}};
    static const u8 at[5] = {0, 7, 15, 22, 30};
    int sel = kx < 2 ? 0 : kx < 5 ? 1 : kx < 7 ? 2 : 3;
    clear_rows(18, 19, P_KEY);
    for (int i = 0; i < 4; i++) {
        int on = ky == 3 && sel == i && !mac;
        text(at[i], 18, lab[shift][i], on ? P_KEYSEL : P_KEY); box(at[i], 18, at[i + 1] - at[i], on ? B_SEL : i == 3 || (i == 0 && shift) ? B_BADGE : B_KEY);
    }
}
static void draw_help(void) {
    clear_rows(19, 20, P_TEXT);
    text(1, 19, mac ? "Enter:send Tab:word Esc:pad" : "START:send B:del SELECT:menu", P_DIM);
}
static void idle_screen(void) { view_h = 12; scroll = 0; draw_transcript(); draw_input(); draw_sug(); draw_keys(); draw_help(); }

static void type(char c) {
    if (auto_sp && c == ' ') { auto_sp = 0; return; }
    if (auto_sp && (c == '.' || c == ',' || c == '?' || c == '!')) in_len--;
    auto_sp = 0;
    if (in_len < (online ? MAXIN_ONLINE : MAXIN)) input[in_len++] = c;
    input[in_len] = 0;
}
static void del(void) { auto_sp = 0; if (in_len) input[--in_len] = 0; }
static void accept(int i) {
    if (i >= nsug) return;
    for (const char *w = sug[i] + styped; *w; w++) type(*w);
    type(' '); auto_sp = input[in_len - 1] == ' ';
}
static void find_recent(void) { // unusual words from the conversation, newest first, so names can be completed
    nrecent = 0;
    char w[SUG_LEN]; int n = 0;
    for (int b = 0; b < 40 && nrecent < 48; b++) for (int x = COLS; x >= 0 && nrecent < 48; x--) {
        u16 v = x ? line[(cur - b) & (LINES - 1)][x - 1] : 0;
        int c = (v & 0x3FF) + 32, p = v >> 12;
        if ((p == P_TEXT || p == P_USER) && (((c | 32) >= 'a' && (c | 32) <= 'z') || (c == '\'' && n))) { if (n < SUG_LEN) w[n] = c; n++; continue; }
        if (n > 3 && n < SUG_LEN) {
            char *o = recent[nrecent]; for (int i = 0; i < n; i++) o[i] = w[n - 1 - i];
            o[n] = 0;
            int dup = word_common(o);
            for (int i = 0; i < nrecent && !dup; i++) { int j = 0; while (o[j] && recent[i][j] == o[j]) j++; dup = recent[i][j] == o[j]; }
            nrecent += !dup;
        }
        n = 0;
    }
}

// ---- menus ----
static void menu_row(int y, const char *s, int pal) { // text after a tab is right-aligned
    for (int x = 1; x < 29; x++) cell(x, y, 0, pal);
    for (int x = 2; *s && *s != '\t'; s++) cell(x++, y, *s - 32, pal);
    if (*s) { int n = 0; s++; while (s[n]) n++; text(28 - n, y, s, pal); }
    cell(0, y, 0, P_INPUT);
    if (pal == P_KEYSEL) box(1, y, 28, B_SEL);
}
static int pick_del; // the next list also offers SELECT to delete
static int pick(const char *title, const char *const *item, int n, int at) { // -1 = cancelled, -2 - i = delete item i
    int del = pick_del; pick_del = 0;
    clear_rows(12, 20, P_INPUT);
    text(1, 12, title, P_INPUT); text(1, 19, del ? "A:open B:back SELECT:delete" : "A:choose  B:back", P_INPUT);
    for (int x = 0; x < 30; x++) DECO[12 * 32 + x] = D_PANELT | B_DECO << 12;
    for (int top = 0;;) {
        if (at < top) top = at;
        if (at > top + 5) top = at - 5;
        for (int i = 0; i < 6; i++) menu_row(13 + i, top + i < n ? item[top + i] : "", top + i == at ? P_KEYSEL : P_INPUT);
        cell(29, 13, top ? '^' - 32 : 0, P_INPUT); cell(29, 18, top + 6 < n ? 'v' - 32 : 0, P_INPUT);
        u32 k;
        do { wait_frame(); k = take_keys(); } while (!k);
        if (k & K_UP) at = (at + n - 1) % n;
        if (k & K_DOWN) at = (at + 1) % n;
        if (del && k & K_SEL) return -2 - at;
        if (k & (K_B | K_SEL)) return -1;
        if (k & (K_A | K_START)) return at;
    }
}
static void go_online(void);
static void new_chat(void);
static void choose_model(void);
static void saved_chats(void);
static void view_picture(void);
static int pic; // a picture is in video memory
static void read_back(void) {
    view_h = 18; clear_rows(12, 20, P_TEXT); text(1, 19, "Up Down L R:scroll  B:back", P_DIM);
    int max = nlines > 16 ? nlines - 16 : 0;
    for (;;) {
        draw_transcript();
        u32 k;
        do { wait_frame(); k = take_keys(); } while (!k);
        scroll += (k & K_UP ? 1 : 0) - (k & K_DOWN ? 1 : 0) + (k & K_L ? 15 : 0) - (k & K_R ? 15 : 0);
        if (scroll > max) scroll = max;
        if (scroll < 0) scroll = 0;
        if (k & (K_B | K_SEL | K_A)) break;
    }
    scroll = 0;
}
static int menu(void) { // 1 = run the benchmark
    enum { M_MODEL, M_PIC, M_BACK, M_IDEA, M_NEW, M_CHATS, M_TEMP, M_NET, M_BENCH };
    for (int at = 0;;) {
        const char *it[9]; u8 id[9]; int n = 0; char mb[32], tb[24];
#define ITEM(i, s) (id[n] = i, it[n++] = s)
        if (online) { put_s(put_s(mb, "Model\t"), remote); ITEM(M_MODEL, mb); }
        else ITEM(M_NET, "Go online");
        if (pic) ITEM(M_PIC, "Last picture");
        ITEM(M_BACK, "Read back"); ITEM(M_IDEA, "Give me an idea"); ITEM(M_NEW, "New chat");
        if (online) ITEM(M_CHATS, "Saved chats");
        if (online) ITEM(M_NET, "Use the model on this GBA");
        else { put_s(put_s(tb, "Randomness\t"), temp_names[temp_i]); ITEM(M_TEMP, tb); }
        ITEM(M_BENCH, "Benchmark this GBA");
        at = pick("MENU", it, n, at);
        if (at < 0) return 0;
        switch (id[at]) {
        case M_MODEL: choose_model(); return 0;
        case M_PIC: view_picture(); return 0;
        case M_BACK: read_back(); return 0;
        case M_IDEA:
            in_len = auto_sp = 0; for (const char *s = (online ? asks : qa ? questions : samples)[sample_i]; *s; s++) type(*s);
            sample_i = (sample_i + 1) % 6; return 0;
        case M_NEW: new_chat(); return 0;
        case M_CHATS: saved_chats(); return 0;
        case M_TEMP: temp_i = (temp_i + 1) & 3; break;
        case M_NET: go_online(); return 0;
        case M_BENCH: return 1;
        }
    }
}

// Returns 1 to send, 2 for the benchmark
static int edit(void) {
    find_recent();
    idle_screen();
    rep.state = ST_IDLE;
    for (;;) {
        wait_frame();
        int was = in_len, c;
        while ((c = link_kbd()) >= 0) {
            if (c == SI || c == SO) { mac = c == SI; draw_keys(); draw_help(); }
            else if (c == 13) { if (in_len) return 1; }
            else if (c == 8) del();
            else if (c == 9) { draw_sug(); accept(0); }
            else type(c);
        }
        link_flush(); // nothing is expected now: the tail of a stopped reply at most
        u32 k = take_keys();
        if (k & K_START && (in_len || !online)) return 1;
        if (k & K_SEL) { if (menu()) return 2; idle_screen(); continue; }
        if (k & K_UP) ky = (ky + 3) & 3;
        if (k & K_DOWN) ky = (ky + 1) & 3;
        if (k & (K_LEFT | K_RIGHT)) {
            int d = k & K_LEFT ? 9 : 1;
            if (ky < 3) kx = (kx + d) % 10;
            else { static const u8 mid[4] = {0, 3, 5, 8}; int s = kx < 2 ? 0 : kx < 5 ? 1 : kx < 7 ? 2 : 3; kx = mid[(s + (k & K_LEFT ? 3 : 1)) & 3]; }
        }
        if (k & K_B) del();
        if (k & K_L) accept(0);
        if (k & K_R) accept(1);
        if (k & K_A) {
            if (ky < 3) { type(keys[shift][ky * 10 + kx]); if (shift == 1) shift = 0; }
            else if (kx < 2) shift = (shift + 1) % 3;
            else if (kx < 5) type(' ');
            else if (kx < 7) del();
            else if (in_len || !online) return 1;
        }
        if (k) draw_keys();
        if (in_len != was) draw_sug();
        draw_input();
    }
}

// ---- generation ----
static int prev_tok, story_open;
static EWRAM_BSS u16 ptok[MAXIN + 32];

static void gen_footer(void) {
    if (stopping) return;
    char b[24], *p = put_u(b, eng.pos < eng.ctx ? eng.pos : eng.ctx);
    *p++ = '/'; p = put_u(p, eng.ctx); p = put_s(p, " B:stop ");
    text(13, 19, b, P_DIM);
}
static void prefill(int n) {
    u32 t = cycles_now(), k = 0;
    rep.state = ST_PREFILL;
    for (int i = 0; i < n; i++) { engine_forward(ptok[i]); prev_tok = ptok[i]; gen_footer(); u32 now = cycles_now(); k += (now - t) >> 10; t = now; }
    rep.prefill_kcycles = k; rep.prefill_tok = n;
}

static void reply(int slow) {
    pic = 0; // the KV cache is about to overwrite it
    view_h = 18; clear_rows(12, 20, P_TEXT); draw_transcript();
    if (eng.pos + MAXIN + 200 > __model.rope_pos) { story_open = 0; puts_t("- context full, new story -", P_DIM); newline(); }
    if (qa) story_open = 0; // every question starts from the cached prompt
    if (!story_open) engine_load_prefix();
    if (in_len) { puts_t(input, P_USER); newline(); }
    // empty input: carry on with the open story, or let the model open one from BOS alone
    int n = in_len || !story_open ? tok_prompt(&__model, input, !story_open, ptok, MAXIN + 32) : 0;
    if (!story_open) prev_tok = 1;
    if (qa) while (n + eng.pos > eng.ctx - 8) { n--; for (int i = n - __model.n_suffix; i < n; i++) ptok[i] = ptok[i + 1]; } // too long: drop the end of the question
    status("reading");
    bar_on = 1; gen_footer();
    eng.rng ^= cycles_now() | 1; if (!eng.rng) eng.rng = 1;
    prefill(n);
    story_open = 1; in_len = auto_sp = 0; input[0] = 0;
    take_keys();
    rep.state = ST_GEN; rep.ntok = 0;
    int limit = slow ? 60 : 160, last = 0;
    u32 total = 0, t = cycles_now();
    for (int i = 0; i < limit * 2; i++) {
        int tok = engine_sample(temps[temp_i]);
        if (tok_is_stop(&__model, tok)) {
            if (!qa) { newline(); puts_t("- the end -", P_DIM); }
            story_open = 0; break;
        }
        char s[256]; int l = tok_decode(&__model, prev_tok, tok, s);
        put_utf8(s, P_TEXT);
        if (l) last = s[l - 1];
        prev_tok = tok;
        engine_forward(tok);
        u32 now = cycles_now(), dt = now - t; t = now;
        total += dt >> 4;
        if (rep.ntok < 640) { rep.tok_cycles[rep.ntok] = dt; rep.tok[rep.ntok] = tok; }
        rep.ntok++; rep.hash = eng.hash;
        char b[24]; put_s(put_fix2(b, rate100(16, dt) >> 4), " tok/s"); status(b);
        gen_footer();
        if (take_keys() & K_B || (stopping && !(stopping = 0))) break;
        if (i >= limit && (last == '.' || last == '!' || last == '?' || last == '"')) break;
    }
    bar_on = stopping = 0;
    char b[24]; u32 k = total >> 6;
    put_s(put_fix2(b, k ? rep.ntok * ((CLOCK >> 10) * 100) / k : 0), " avg"); status(b);
    newline();
    rep.turn++;
}

#define BENCH_TEXT (qa ? questions[0] : samples[0])
static void new_chat(void) {
    if (online) { char c = FF; link_send(&c, 1); }
    story_open = 0;
    newline(); puts_t("- new chat -", P_DIM); newline();
}
static int hello(u32 wait) { // SOH name ETX: which model we are talking to
    char nm[20]; int n = -1;
    for (u32 end = frames + wait; frames != end;) {
        int b = link_getc();
        if (b < 0) { wait_frame(); continue; }
        if (b == SOH) n = 0;
        else if (n >= 0 && b == ETX) { nm[n] = 0; put_s(remote, nm); return 1; }
        else if (n >= 0 && n < 18) nm[n++] = b;
    }
    return 0;
}
static int connect(void) {
    link_init();
    char c = ENQ;
    return rep.online = online = link_send(&c, 1) == 0 && hello(120);
}
static int fetch_list(char c, const char **it) { // up to 32 lines from the bridge, into mlist; -1 = no answer
    int n = 0, len = 0, on = 0;
    link_flush(); link_send(&c, 1);
    for (u32 end = frames + 180; frames != end && on < 2;) {
        int b = link_getc();
        if (b < 0) { wait_frame(); continue; }
        if (b == GS) { on = 1; it[n++] = mlist; }
        else if (!on || len >= (int)sizeof mlist - 1) continue;
        else if (b == ETX) { mlist[len] = 0; on = 2; }
        else if (b == '\n') { mlist[len++] = 0; if (n < 32) it[n++] = mlist + len; }
        else mlist[len++] = b;
    }
    if (on == 2) return n;
    newline(); puts_t("- no answer from the bridge -", P_DIM); newline();
    return -1;
}
static int marked(const char *const *it, int n) { for (int i = 0; i < n; i++) if (it[i][0] == '*') return i; return -1; }
static void choose_model(void) {
    const char *it[32]; int n = fetch_list(DC1, it), at;
    if (n < 0) return;
    at = marked(it, n); if (at < 0) at = 0;
    at = pick("Which model?", it, n, at);
    if (at < 0) return;
    char m[2] = {DC2, 32 + at};
    link_send(m, 2);
    int ok = hello(60 * 20);
    status("online");
    newline(); puts_t(ok ? "- now talking to " : "- could not switch from ", P_DIM); puts_t(remote, P_DIM); puts_t(" -", P_DIM); newline();
}

// ---- pictures: 256 colours, 240x160, on the second bitmap page so the text screen survives underneath ----
#define PIC ((volatile u16 *)0x0600A000)
#define PIC_PAL ((u16 *)kv_ew)
static void picture_mode(void) {
    for (int i = 0; i < 256; i++) PAL[i] = PIC_PAL[i];
    R16(0x20) = 0x100; R16(0x22) = 0; R16(0x24) = 0; R16(0x26) = 0x100;
    for (int i = 0x28; i < 0x30; i += 2) R16(i) = 0;
    R16(0) = 0x0414;
}
static void picture_wait(void) {
    take_keys();
    do wait_frame(); while (!take_keys() && link_kbd() < 0);
    R16(0) = 0x80; set_palette(); R16(0) = SHOW;
}
static void view_picture(void) { picture_mode(); picture_wait(); }
static int next_byte(void) {
    int b; u32 t = frames;
    while ((b = link_getc()) < 0) if (frames - t > 300) return -1;
    return b;
}
static int receive_picture(int show) { // draws it as it arrives, about 1.6 s
    story_open = pic = 0; // it takes over the local model's KV cache
    for (int i = 0; i < 256; i++) { int l = next_byte(); PIC_PAL[i] = l | next_byte() << 8; }
    for (int i = 0; i < 19200; i++) PIC[i] = 0;
    if (show) picture_mode();
    int b = 0;
    for (int i = 0; i < 19200 && b >= 0; i++) { b = next_byte(); int h = next_byte(); PIC[i] = (b & 255) | h << 8; b |= h; }
    pic = b >= 0; rep.pics++;
    if (show) picture_wait();
    return b >= 0;
}
static void clear_transcript(void) {
    for (int l = 0; l < LINES; l++) for (int x = 0; x < COLS; x++) line[l][x] = 0;
    cur = col = nlines = scroll = 0;
}
static void open_chat(int i) { // the bridge replays the conversation, then its last picture
    char m[2] = {DC4, 32 + i};
    text(1, 19, "opening...                 ", P_INPUT);
    link_flush(); link_send(m, 2);
    if (!hello(60 * 20)) { newline(); puts_t("- could not open that chat -", P_DIM); newline(); return; }
    status("online");
    clear_transcript(); pic = 0;
    int b, pal = P_DIM;
    while ((b = next_byte()) >= 0 && b != EOT) {
        int p = b == RS ? P_USER : b == FS ? P_TEXT : b == SUB ? P_GOOD : b == NAK ? P_DIM : -1;
        if (p >= 0) { pal = p; if (col) newline(); }
        else if (b == SO) { if (!receive_picture(0)) break; }
        else put(b, pal);
    }
    if (col) newline();
    if (b != EOT) { puts_t("- link lost -", P_DIM); newline(); }
}
static void saved_chats(void) {
    const char *it[32];
    for (int at = 0;;) {
        int n = fetch_list(DC3, it);
        if (n < 0) return;
        if (!it[0][0]) { newline(); puts_t("- no saved chats yet -", P_DIM); newline(); return; }
        pick_del = 1;
        int got = pick("SAVED CHATS", it, n, at < n ? at : n - 1);
        if (got == -1) return;
        if (got >= 0) { open_chat(got); return; }
        at = -2 - got;
        const char *sure[2] = {"Keep it", "Delete it for good"}; char t[32];
        const char *s = it[at] + 1; int w = 0;
        char *p = put_s(t, "Delete "); while (s[w] && s[w] != '\t') *p++ = s[w++]; put_s(p, "?");
        if (pick(t, sure, 2, 0) != 1) continue;
        char m[2] = {EM, 32 + at};
        link_send(m, 2);
        if (it[at][0] == '*') { clear_transcript(); pic = 0; new_chat(); } // it was the one on screen
    }
}
static void go_online(void) {
    if (online) { online = rep.online = 0; status("ready"); newline(); puts_t(qa ? "- now on the GBA's own CPU: minutes per answer -" : "- now on the GBA's own CPU -", P_DIM); newline(); return; }
    connect();
    newline();
    if (online) { status("online"); puts_t("- online: replies come from a hosted model -", P_DIM); }
    else puts_t("No link adapter found. Start token-boy on the Mac.", P_DIM);
    newline();
}
static void reply_online(void) {
    view_h = 18; clear_rows(12, 20, P_TEXT); draw_transcript();
    puts_t(input, P_USER); newline();
    text(1, 19, "B:stop", P_DIM);
    input[in_len] = ETX; int lost = link_send(input, in_len + 1) < 0, err = 0, stopped = 0, done = 0; // ETX overwrites the NUL
    in_len = auto_sp = 0; input[0] = 0;
    rep.state = ST_GEN; rep.rx_bytes = 0;
    take_keys();
    u32 heard = frames, start = frames;
    char doing[12]; put_s(doing, "thinking"); // shown until text arrives
    while (!done && !lost) {
        wait_frame();
        if (doing[0]) { char d[16]; char *p = put_s(d, stopped ? "stopping" : doing); for (u32 i = (frames - start) / 20 % 4; i--;) *p++ = '.'; *p = 0; status(d); }
        for (int i = 0; i < 8 && !done; i++) { // a few characters per frame reads like typing
            int b = link_getc();
            if (b == -2) { lost = frames - heard > 30; break; }
            if (b < 0) break;
            heard = frames;
            if (b == EOT) done = 1;
            else if (b == NAK) { err = 1; if (col) newline(); }
            else if (b == US) { int n = 0; while ((b = next_byte()) >= 0 && b != ETX) if (n < 11) doing[n++] = b; doing[n] = 0; }
            else if (b == SO) {
                lost = !receive_picture(!stopped); heard = frames; doing[0] = 0; status("online"); take_keys();
                if (!stopped && !lost) { if (col) newline(); puts_t("[picture: see the menu]", P_GOOD); newline(); }
                break;
            } else if (b != SYN && !stopped) {
                rep.rx_bytes++;
                if (doing[0]) { doing[0] = 0; status("online"); }
                put(b, err ? P_DIM : P_TEXT);
            }
        }
        draw_row(0);
        if (doing[0] && !col && !done) for (int i = 0; i < 3; i++) cell(1 + i, view_h, T_DOT, (frames - start) / 10 % 3 == (u32)i ? P_USER : P_DIM);
        if (take_keys() & K_B && !stopped) { char c = CAN; link_send(&c, 1); stopped = 1; text(1, 19, "stopping", P_USER); }
        if (frames - heard > 60 * 60) lost = 1;
    }
    if (col) newline();
    if (lost) { puts_t("- link lost -", P_DIM); newline(); }
    status(lost ? "no link" : "online");
    rep.turn++;
}

static void bench(int slow) {
    int was = online; online = 0; pic = 0;
    int want = rep.want ? (int)rep.want : qa ? 4 : slow ? 8 : 64;
    if (want > 640) want = 640;
    view_h = 18; clear_rows(2, 20, P_TEXT); status("benchmark");
    text(1, 2, BENCH_TEXT, P_USER);
    engine_load_prefix(); story_open = 0;
    int n = tok_prompt(&__model, BENCH_TEXT, 1, ptok, MAXIN);
    bar_on = 1; gen_footer();
    prefill(n);
    for (int i = 0; i < PROF_N; i++) eng.prof[i] = 0;
    rep.state = ST_BENCH;
    u32 t0 = cycles_now();
    int g = 0;
    u32 t = t0, kcyc = 0;
    for (; g < want; g++) {
        int tok = engine_sample(0);
        if (tok_is_stop(&__model, tok) && !rep.want) break;
        rep.tok[g] = tok;
        engine_forward(tok);
        u32 now = cycles_now(); rep.tok_cycles[g] = now - t; kcyc += (now - t) >> 10; t = now;
    }
    u32 cyc = cycles_now() - t0;
    bar_on = 0;
    rep.ntok = g; rep.cycles = cyc; rep.kcycles = kcyc; rep.hash = eng.hash;
    clear_rows(19, 20, P_TEXT);
    char b[32], *p;
    p = put_fix2(b, rate100(g, cyc)); put_s(p, " tok/s"); text(1, 4, b, P_GOOD);
    p = put_u(b, cyc / g / 1000); put_s(p, "k cycles per token"); text(1, 5, b, P_TEXT);
    p = put_fix2(b, rep.prefill_tok * ((CLOCK >> 10) * 100) / rep.prefill_kcycles); put_s(p, " tok/s reading prompt"); text(1, 6, b, P_TEXT);
    static const char *const names[PROF_N] = {"attention", "KV cache", "feedfwd", "logits"};
    for (int i = 0; i < PROF_N; i++) {
        u32 pc = (eng.prof[i] >> 8) * 100 / (cyc >> 8);
        rep.prof[i] = eng.prof[i];
        text(1, 8 + i, names[i], P_TEXT);
        for (int c = 0; c < 12; c++) { int px = (int)(pc * 96 / 100) - c * 8; cell(12 + c, 8 + i, T_FILL + (px < 0 ? 0 : px > 8 ? 8 : px), P_GOOD); }
        put_s(put_u(b, pc), "%"); text(25, 8 + i, b, P_TEXT);
    }
    p = put_s(b, "context "); p = put_u(p, eng.ctx); put_s(p, " tokens"); text(1, 13, b, P_TEXT);
    p = put_s(b, "hash "); for (int i = 28; i >= 0; i -= 4) *p++ = "0123456789abcdef"[rep.hash >> i & 15]; *p = 0; text(1, 14, b, P_TEXT);
    text(1, 19, "Press B to go back", P_DIM);
    rep.state = ST_BENCH_DONE;
    while (!(take_keys() & (K_B | K_START | K_A))) wait_frame();
    engine_reset();
    online = was;
    clear_rows(2, 20, P_TEXT);
}

int main(void) {
    rep.magic = 0x31545052; rep.state = ST_BOOT;
    video_init();
    IRQ_VEC = on_irq;
    R16(4) = 8; R16(0x200) = 1; R16(0x208) = 1;
    R16(0x108) = 0; R16(0x10C) = 0; R16(0x10E) = 0x84; R16(0x10A) = 0x80; // TM2 free-running, TM3 cascades
    int rc = engine_init(&__model, kv_ew, KV_VRAM);
    if (rc) { text(1, 2, "model.bin not usable", P_TEXT); rep.state = ST_ERROR; rep.ctx = rc; for (;;) wait_frame(); }
    rep.ctx = eng.ctx;
    const Model *m = &__model;
    u32 lay = m->layers * (m->dim * 2 * (m->dim + m->head_dim * m->kv_heads) + 3 * m->dim * m->hidden), out = m->head_rows * m->dim;
    layer_px = (lay >> 8) * 80 / ((lay + out) >> 8);
    int slow = lay + out > 2000000;
    engine_progress = progress;
    status("ready");
    qa = m->style == STYLE_QA;
    if (qa) temp_i = 0;
    if (connect()) { // an adapter is plugged in and a bridge answered: start there
        status("online");
        logo(); puts_t("Online chat with ", P_DIM); puts_t(remote, P_DIM);
        puts_t(".\n\nSELECT opens the menu.\nPress / to type on your Mac.", P_DIM);
    } else if (qa) {
        puts_t("A chat model running on the GBA's own CPU.\n\nAsk one short question and press START. Answers take several minutes and are often wrong.", P_DIM);
    } else { logo(); puts_t("A tiny story model running on the GBA's own CPU.\n\nType an opening and press START. It writes what comes next. Reply to steer the story.", P_DIM); }
    newline();
    for (;;) {
        if (edit() == 2) { bench(slow); status(online ? "online" : "ready"); }
        else if (online) reply_online();
        else reply(slow);
    }
}
