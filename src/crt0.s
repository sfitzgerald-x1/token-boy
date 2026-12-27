    .syntax unified
    .cpu arm7tdmi
    .arm
    .section .crt0, "ax", %progbits
    .global _start
_start:
    b       boot
    .space  188                     @ header fields, filled in by tools/pack_rom.py
boot:
    mov     r0, #0x04000000
    str     r0, [r0, #0x208]        @ IME = 0
    ldr     r1, =0x4317             @ ROM 3/1 wait states with prefetch, the fastest setting carts support
    add     r2, r0, #0x200
    strh    r1, [r2, #4]
    msr     cpsr_c, #0xD2           @ IRQ mode
    ldr     sp, =0x03007FA0
    msr     cpsr_c, #0x1F           @ system mode, interrupts on
    ldr     sp, =0x03007F00
    ldr     r0, =__iwram_lma
    ldr     r1, =__iwram_start
    ldr     r2, =__iwram_end
1:  cmp     r1, r2
    ldrlo   r3, [r0], #4
    strlo   r3, [r1], #4
    blo     1b
    mov     r3, #0
    ldr     r1, =__bss_start
    ldr     r2, =__bss_end
2:  cmp     r1, r2
    strlo   r3, [r1], #4
    blo     2b
    ldr     r1, =__ewbss_start
    ldr     r2, =__ewbss_end
3:  cmp     r1, r2
    strlo   r3, [r1], #4
    blo     3b
    ldr     r0, =main
    mov     lr, pc
    bx      r0
4:  b       4b
    .ltorg
