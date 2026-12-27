// mGBA link-port device: answers 32-bit "normal mode" transfers and carries their payload to bridge.py over
// localhost TCP. On a real GBA an ESP32 or Pico on the link port would do this job.
// Word format, both ways: 0xA0 | n in the top byte, then up to n = 3 payload bytes, first byte highest.
// Words tagged 0xB0 | n carry typing from a keyboard on the adapter: here the Mac's own, once "/" has been pressed.
// Typed characters, then BS, CR, TAB (take the first suggestion), SI typing on, SO typing off.
#include <mgba/internal/gba/gba.h>
#include <mgba/internal/gba/io.h>
#include <mgba/gba/interface.h>
#include <arpa/inet.h>
#include <errno.h>
#include <fcntl.h>
#include <netinet/tcp.h>
#include <signal.h>
#include <string.h>
#include <sys/socket.h>
#include <time.h>
#include <unistd.h>

static struct LinkBridge { struct GBASIODriver d; int port, fd; double retry; uint8_t rx[4096]; int rn, ri; } _link;

static volatile uint8_t _kb[256];
static volatile unsigned _kw, _kr; // one writer (the window's thread), one reader (the emulated GBA's)
static void _kput(int c) { if (_kw - _kr < 256) { _kb[_kw & 255] = c; __sync_synchronize(); _kw++; } }

#ifdef GBA_LINK_DRIVER // the windowed player
static bool _typing, _eat;
static int _filter(void *u, SDL_Event *e) { // returns 0 to keep an event from the emulator's button mapping
	(void) u;
	if (e->type == SDL_TEXTINPUT) {
		if (!_typing || _eat) { _eat = false; return _typing ? 0 : 1; }
		for (const char *s = e->text.text; *s; s++) if (*s >= 32 && *s < 127) _kput(*s);
		return 0;
	}
	if (e->type != SDL_KEYDOWN || (e->key.keysym.mod & (KMOD_GUI | KMOD_CTRL))) return 1;
	int k = e->key.keysym.sym;
	if (!_typing) {
		if (k != SDLK_SLASH) return 1;
		_typing = _eat = true; SDL_StartTextInput(); _kput(15);
		return 0;
	}
	_eat = false;
	switch (k) {
	case SDLK_ESCAPE: _typing = false; _kput(14); return 0;
	case SDLK_RETURN: case SDLK_KP_ENTER: _kput(13); return 0;
	case SDLK_BACKSPACE: _kput(8); return 0;
	case SDLK_TAB: _kput(9); return 0;
	case SDLK_UP: case SDLK_DOWN: case SDLK_LEFT: case SDLK_RIGHT: return 1;
	}
	return 0;
}
#endif

static double _now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + t.tv_nsec * 1e-9; }
static void _drop(struct LinkBridge *b) { if (b->fd >= 0) close(b->fd); b->fd = -1; b->rn = b->ri = 0; }
static bool _up(struct LinkBridge *b) {
	if (b->fd >= 0) return true;
	if (_now() < b->retry) return false;
	b->retry = _now() + 0.25;
	struct sockaddr_in a = {.sin_family = AF_INET, .sin_port = htons(b->port), .sin_addr.s_addr = htonl(INADDR_LOOPBACK)};
	int fd = socket(AF_INET, SOCK_STREAM, 0), one = 1;
	if (connect(fd, (struct sockaddr *) &a, sizeof(a)) < 0) { close(fd); return false; }
	setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
	setsockopt(fd, SOL_SOCKET, SO_NOSIGPIPE, &one, sizeof(one));
	fcntl(fd, F_SETFL, O_NONBLOCK);
	b->fd = fd;
	return true;
}
static uint32_t _finish32(struct GBASIODriver *d) {
	struct LinkBridge *b = (struct LinkBridge *) d;
	uint16_t *io = d->p->p->memory.io;
	uint32_t out = io[GBA_REG(SIODATA32_LO)] | (uint32_t) io[GBA_REG(SIODATA32_HI)] << 16;
	int kn = 0; uint32_t kw = 0;
	bool idle = out >> 26 != 0x28 || !(out >> 24 & 3);
	for (; idle && kn < 3 && _kr != _kw; kn++) kw |= (uint32_t) _kb[_kr++ & 255] << (16 - 8 * kn);
	if (kn) return kw | (0xB0u | kn) << 24;
	if (!_up(b)) return 0xFFFFFFFF; // open line: nothing plugged in
	int n = out >> 26 == 0x28 ? out >> 24 & 3 : 0;
	uint8_t p[3] = {out >> 16, out >> 8, out};
	if (n && send(b->fd, p, n, 0) != n) { _drop(b); return 0xFFFFFFFF; }
	if (b->ri == b->rn) {
		ssize_t r = recv(b->fd, b->rx, sizeof(b->rx), 0);
		if (r == 0 || (r < 0 && errno != EAGAIN && errno != EWOULDBLOCK)) { _drop(b); return 0xFFFFFFFF; }
		b->ri = 0; b->rn = r > 0 ? r : 0;
	}
	uint32_t w = 0; int k = 0;
	for (; k < 3 && b->ri < b->rn; k++) w |= (uint32_t) b->rx[b->ri++] << (16 - 8 * k);
	return w | (0xA0u | k) << 24;
}
static bool _handles(struct GBASIODriver *d, enum GBASIOMode m) { (void) d; return m == GBA_SIO_NORMAL_32; }
static int _devices(struct GBASIODriver *d) { (void) d; return 1; }

// Plug the device in when GBA_LINK_PORT is set
static void linkBridgeAttach(struct mCore *core) {
	const char *port = getenv("GBA_LINK_PORT");
	if (!port || !atoi(port)) return;
	_link.port = atoi(port); _link.fd = -1;
	_link.d.finishNormal32 = _finish32; _link.d.handlesMode = _handles; _link.d.connectedDevices = _devices;
#ifdef GBA_LINK_DRIVER
	SDL_SetEventFilter(_filter, NULL);
#endif
	core->setPeripheral(core, mPERIPH_GBA_LINK_PORT, &_link.d);
}
