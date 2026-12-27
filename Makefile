# make            all ROMs into out/      make test   host/GBA parity on every ROM
LLVM  ?= $(shell brew --prefix 2>/dev/null || echo /opt/homebrew)/opt/llvm/bin
LLD   ?= ld.lld
PY    ?= .venv/bin/python
M     := third_party/models
CMAKE := .venv/bin/cmake
BREW  := $(shell brew --prefix 2>/dev/null || echo /opt/homebrew)
MGBA  := third_party/mgba-src
ROMS  := stories260K-q8 stories260K-q4 stories15M-q4 stories15M-q8
AFLAGS := --target=armv4t-none-eabi -mcpu=arm7tdmi -marm
CFLAGS := $(AFLAGS) -O2 -DGBA -ffreestanding -fno-builtin -fomit-frame-pointer -Wall -Wextra -std=gnu11
OBJ   := $(addprefix build/gba/,crt0.o main.o engine.o tokenizer.o rt.o link.o words.o words_data.o tables.o font.o kernels.o)

all: rom/token-boy.gba $(ROMS:%=out/%.gba)
rom/token-boy.gba: out/stories260K-q8.gba ; @mkdir -p rom; cp $< $@
build/gba/%.o: src/%.c $(wildcard src/*.h) ; @mkdir -p $(@D); $(LLVM)/clang $(CFLAGS) -c $< -o $@
build/gba/%.o: src/%.s ; @mkdir -p $(@D); $(LLVM)/clang $(AFLAGS) -c $< -o $@
build/gba/rom.elf: $(OBJ) src/gba.ld ; $(LLD) -T src/gba.ld -Map=build/gba/rom.map $(OBJ) -o $@
build/gba/rom.bin: build/gba/rom.elf ; $(LLVM)/llvm-objcopy -O binary -j .text -j .iwram $< $@
out/%.gba: build/gba/rom.bin build/%.bin tools/pack_rom.py ; $(PY) tools/pack_rom.py $< build/$*.bin $@ "TOKEN BOY"

build/stories260K-q%.bin: tools/convert.py ; $(PY) tools/convert.py $(M)/stories260K.bin $(M)/tok512.bin $@ --name "stories260K Q$*" --wbits $* --kvbits 8
build/stories15M-q%.bin: tools/convert.py ; $(PY) tools/convert.py $(M)/stories15M.bin $(M)/tokenizer.bin $@ --name "stories15M Q$*" --wbits $* --kvbits 4 --head data/stories15M-head8192.u16
src/words_data.c: tools/gen_words.py data/chat-corpus.txt ; $(PY) -I $< $@
src/tables.c: tools/gen_tables.py ; python3 $< > $@
src/font.c: tools/gen_font.py ; python3 $< > $@

build/host: $(wildcard src/*.[ch]) ; clang -O3 -Wall -Wextra -o $@ src/host_main.c src/engine.c src/tokenizer.c src/kernels_c.c src/tables.c
build/harness: tools/harness.c tools/link_driver.c src/report.h
	clang -O2 -I$(MGBA)/include -Ibuild/mgba/include -I$(BREW)/include $(shell cat tools/mgba.defs) -o $@ $< build/mgba/libmgba.a -L$(BREW)/lib -lpng -lz -framework Foundation -framework CoreFoundation -framework OpenGL
# mGBA player with the link-port bridge device; set GBA_LINK_PORT to plug it in
player: tools/link_driver.c tools/mgba-link.patch
	grep -q GBA_LINK_DRIVER $(MGBA)/src/platform/sdl/main.c || patch -d $(MGBA) -p1 < tools/mgba-link.patch
	$(CMAKE) -S $(MGBA) -B build/mgba-link $(shell cat tools/mgba.flags) -DCMAKE_PREFIX_PATH=$(BREW) -DCMAKE_C_FLAGS='-DGBA_LINK_DRIVER=\"$(CURDIR)/tools/link_driver.c\"' > build/mgba-link.log 2>&1
	$(CMAKE) --build build/mgba-link -j 12 >> build/mgba-link.log 2>&1
# headless mGBA for the tests
build/mgba/libmgba.a: ; $(CMAKE) -S $(MGBA) -B build/mgba $(shell cat tools/mgba.flags) -DCMAKE_PREFIX_PATH=$(BREW) > /dev/null && $(CMAKE) --build build/mgba -j 8 > build/mgba-build.log
build/harness: | build/mgba/libmgba.a
# the TinyStories checkpoints (MIT, 62 MB), only needed to rebuild ROMs
HF := https://huggingface.co/karpathy/tinyllamas/resolve/main
models:
	mkdir -p $(M)
	curl -fL -o $(M)/stories260K.bin $(HF)/stories260K/stories260K.bin
	curl -fL -o $(M)/tok512.bin $(HF)/stories260K/tok512.bin
	curl -fL -o $(M)/stories15M.bin $(HF)/stories15M.bin
	curl -fL -o $(M)/tokenizer.bin https://github.com/karpathy/llama2.c/raw/master/tokenizer.bin
test: all build/host build/harness ; $(PY) tools/parity.py $(ROMS)
.PHONY: all test player models
.PRECIOUS: build/stories260K-q%.bin build/stories15M-q%.bin build/gba/%.o
