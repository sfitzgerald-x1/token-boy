@ IWRAM ARM kernels. ARM7TDMI multiplies finish early when Rs is small, so Rs is always the s8 activation.
    .syntax unified
    .cpu arm7tdmi
    .arm
    .section .iwram.text, "ax", %progbits

@ const u32 *q8_panel(const u32 *w, const s32 *x, int ncols, s32 out[4], s32 corr)
@ Two weights sit 24 bits apart in one multiplicand, so each SMLAL does two MACs into a 64-bit
@ accumulator with two 24-bit lanes. ncols is a multiple of 4.
@ r0 w  r1 x  r2 mask  r3:r4 rows 0,3  r5:r6 rows 2,1  r7 tmp  r8-r11 weights  r12,lr activations
.macro Q8COL w, x
    and     r7, r2, \w
    smlal   r3, r4, r7, \x
    and     r7, r2, \w, ror #16
    smlal   r5, r6, r7, \x
.endm
    .global q8_panel
    .type q8_panel, %function
    .align 2
q8_panel:
    push    {r2-r11, lr}            @ [sp] loop count, [sp,#4] out, [sp,#44] corr
    mov     r7, r2, lsr #2
    and     r8, r7, #7
    add     r7, r7, #7
    mov     r7, r7, lsr #3
    str     r7, [sp]
    ldr     r2, =0xFF0000FF
    mov     r3, #0
    mov     r4, #0
    mov     r5, #0
    mov     r6, #0
    cmp     r8, #0
    beq     1f
    rsb     r8, r8, #8              @ units to skip in the first pass
    mov     r9, #(Q8_UNIT_END - Q8_UNIT)
    mul     r10, r8, r9
    adr     r9, 1f
    add     pc, r9, r10
1:
Q8_UNIT:
    ldmia   r0!, {r8-r11}
    ldmia   r1!, {r12, lr}
    Q8COL   r8, r12
    Q8COL   r9, lr
    ldmia   r1!, {r12, lr}
    Q8COL   r10, r12
    Q8COL   r11, lr
Q8_UNIT_END:
    .rept 7
    ldmia   r0!, {r8-r11}
    ldmia   r1!, {r12, lr}
    Q8COL   r8, r12
    Q8COL   r9, lr
    ldmia   r1!, {r12, lr}
    Q8COL   r10, r12
    Q8COL   r11, lr
    .endr
    ldr     r7, [sp]
    subs    r7, r7, #1
    str     r7, [sp]
    bne     1b
    ldr     r7, [sp, #44]           @ remove the +128 bias from the low lanes, then split
    subs    r3, r3, r7
    sbc     r4, r4, r7, asr #31
    mov     r8, r3, lsl #8
    mov     r8, r8, asr #8
    subs    r3, r3, r8
    sbc     r4, r4, r8, asr #31
    mov     r11, r3, lsr #24
    orr     r11, r11, r4, lsl #8
    subs    r5, r5, r7
    sbc     r6, r6, r7, asr #31
    mov     r10, r5, lsl #8
    mov     r10, r10, asr #8
    subs    r5, r5, r10
    sbc     r6, r6, r10, asr #31
    mov     r9, r5, lsr #24
    orr     r9, r9, r6, lsl #8
    ldr     r7, [sp, #4]
    stmia   r7, {r8-r11}
    add     sp, sp, #8
    pop     {r4-r11, lr}
    bx      lr
    .ltorg

@ Q4: eight biased nibbles per word. Rows k and k+4 share a 32-bit accumulator as two 16-bit lanes,
@ so each MLA does two MACs. 32 columns of s4 x s8 fit a signed 16-bit lane exactly.
@ r0 w  r1 x  r2 mask  r3-r6 rows (0,4)(1,5)(2,6)(3,7)  r7 tmp  r8-r11 weights  r12,lr activations
.macro Q4COL w, x
    and     r7, r2, \w
    mla     r3, r7, \x, r3
    and     r7, r2, \w, lsr #4
    mla     r4, r7, \x, r4
    and     r7, r2, \w, lsr #8
    mla     r5, r7, \x, r5
    and     r7, r2, \w, lsr #12
    mla     r6, r7, \x, r6
.endm
.macro Q4UNIT
    ldmia   r0!, {r8-r11}
    ldmia   r1!, {r12, lr}
    Q4COL   r8, r12
    Q4COL   r9, lr
    ldmia   r1!, {r12, lr}
    Q4COL   r10, r12
    Q4COL   r11, lr
.endm

@ const u32 *q4_panel(const u32 *w, const s32 *x, int groups, const u32 *corr, s32 acc[8])
.macro Q4SCALE t, s                 @ split lanes, multiply by the two row scales, accumulate
    mov     r7, \t, lsl #16
    sub     \t, \t, r7, asr #16
    mov     r7, r7, asr #16
    mov     \t, \t, asr #16
    ldmia   r12, {r1, lr}
    mov     r2, \s, lsl #16
    mov     r2, r2, asr #16
    mla     r1, r7, r2, r1
    mov     \s, \s, asr #16
    mla     lr, \t, \s, lr
    stmia   r12!, {r1, lr}
.endm
    .global q4_panel
    .type q4_panel, %function
    .align 2
q4_panel:
    push    {r4-r11, lr}
    ldr     r12, [sp, #36]          @ acc
    sub     sp, sp, #48             @ 0 groups, 4 corr, 8 x, 12 acc, 16.. local acc in 0,4,1,5,2,6,3,7 order
    str     r2, [sp]
    str     r3, [sp, #4]
    str     r12, [sp, #12]
    add     r12, sp, #16
    mov     r4, #0
    mov     r5, #0
    mov     r6, #0
    mov     r7, #0
    stmia   r12!, {r4-r7}
    stmia   r12!, {r4-r7}
1:  ldr     r2, =0x000F000F
    mov     r3, #0
    mov     r4, #0
    mov     r5, #0
    mov     r6, #0
    .rept 8
    Q4UNIT
    .endr
    str     r1, [sp, #8]
    ldr     r12, [sp, #4]
    ldr     r7, [r12], #4
    str     r12, [sp, #4]
    sub     r3, r3, r7
    sub     r4, r4, r7
    sub     r5, r5, r7
    sub     r6, r6, r7
    ldmia   r0!, {r8-r11}
    add     r12, sp, #16
    Q4SCALE r3, r8
    Q4SCALE r4, r9
    Q4SCALE r5, r10
    Q4SCALE r6, r11
    ldr     r1, [sp, #8]
    ldr     r7, [sp]
    subs    r7, r7, #1
    str     r7, [sp]
    bne     1b
    ldr     r12, [sp, #12]
    add     r1, sp, #16
    ldmia   r1, {r2-r9}             @ rows 0,4,1,5,2,6,3,7
    stmia   r12!, {r2}
    stmia   r12!, {r4}
    stmia   r12!, {r6}
    stmia   r12!, {r8}
    stmia   r12!, {r3}
    stmia   r12!, {r5}
    stmia   r12!, {r7}
    stmia   r12!, {r9}
    add     sp, sp, #48
    pop     {r4-r11, lr}
    bx      lr
    .ltorg

@ void q4_raw(const u32 *w, const s32 *x, int ncols, u32 corr, s32 acc[8])   ncols: multiple of 4, <= 32
    .global q4_raw
    .type q4_raw, %function
    .align 2
q4_raw:
    push    {r3-r11, lr}            @ [sp] corr, [sp,#40] acc
    rsb     r8, r2, #32
    mov     r8, r8, lsr #2          @ units to skip
    mov     r9, #(Q4_UNIT_END - Q4_UNIT)
    mul     r10, r8, r9
    ldr     r2, =0x000F000F
    mov     r3, #0
    mov     r4, #0
    mov     r5, #0
    mov     r6, #0
    adr     r9, Q4_UNIT
    add     pc, r9, r10
Q4_UNIT:
    Q4UNIT
Q4_UNIT_END:
    .rept 7
    Q4UNIT
    .endr
    ldr     r7, [sp]
    ldr     r12, [sp, #40]
    ldmia   r12, {r0, r1, r2, lr}
.macro Q4SPLIT t, acc, hi
    sub     \t, \t, r7
    mov     r8, \t, lsl #16
    add     \acc, \acc, r8, asr #16
    sub     \t, \t, r8, asr #16     @ high lane left in \t[31:16]
.endm
    Q4SPLIT r3, r0
    Q4SPLIT r4, r1
    Q4SPLIT r5, r2
    Q4SPLIT r6, lr
    stmia   r12!, {r0, r1, r2, lr}
    ldmia   r12, {r0, r1, r2, lr}
    add     r0, r0, r3, asr #16
    add     r1, r1, r4, asr #16
    add     r2, r2, r5, asr #16
    add     lr, lr, r6, asr #16
    stmia   r12, {r0, r1, r2, lr}
    pop     {r3-r11, lr}
    bx      lr
    .ltorg
