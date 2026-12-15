OUTPUT_ARCH(riscv)
ENTRY(_start)
SECTIONS
{
    . = __jeth_ram_start;
    .text : ALIGN(4) { KEEP(*(.text.start)) *(.text .text.*) . = ALIGN(4); }
    .rodata : ALIGN(8) { *(.rodata .rodata.* .srodata .srodata.*) }
    .data : ALIGN(8) { *(.data .data.* .sdata .sdata.*) }
    .bss (NOLOAD) : ALIGN(8) { *(.bss .bss.* .sbss .sbss.* COMMON) }
    .image_end : ALIGN(16) { QUAD(0); QUAD(0); }
    __program_end = .;
    __global_pointer$ = __program_end;
    __stack_top = __program_end + __jeth_stack_canary_size + __jeth_stack_size;
    /DISCARD/ : { *(.eh_frame .eh_frame_hdr) }
}
