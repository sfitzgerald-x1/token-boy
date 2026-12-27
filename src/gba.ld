/* The model is appended by tools/pack_rom.py at MODEL_BASE, so any model.bin works with one code build. */
OUTPUT_ARCH(arm)
ENTRY(_start)
MEMORY {
    rom   (rx)  : ORIGIN = 0x08000000, LENGTH = 256K
    iwram (rwx) : ORIGIN = 0x03000000, LENGTH = 32K - 0x900   /* leaves 2 KB of stack below 0x03007F00 */
    ewram (rw)  : ORIGIN = 0x02000000, LENGTH = 256K
}
__model = 0x08040000;
SECTIONS {
    .text : { KEEP(*(.crt0)) *(.text*) *(.rodata*) . = ALIGN(4); } > rom
    .iwram : { __iwram_start = .; *(.iwram.text*) *(.data*) . = ALIGN(4); __iwram_end = .; } > iwram AT > rom
    __iwram_lma = LOADADDR(.iwram);
    .bss (NOLOAD) : { __bss_start = .; *(.bss*) *(COMMON) . = ALIGN(4); __bss_end = .; } > iwram
    .ewbss (NOLOAD) : { __ewbss_start = .; KEEP(*(.ewram.report)) *(.ewram.bss*) . = ALIGN(4); __ewbss_end = .; } > ewram
    /DISCARD/ : { *(.ARM.exidx*) *(.ARM.attributes) *(.comment) *(.note*) }
}
