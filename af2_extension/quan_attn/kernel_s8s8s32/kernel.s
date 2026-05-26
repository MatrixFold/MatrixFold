// extern "C" void load_c_i32_32x32(int32_t* C, int ldc, int SVL_s);
.global load_c_i32_32x32
.align 4
load_c_i32_32x32: 
    ptrue    p0.b

    mov x9, #0      // C_inter_row_idx 
    mov x8, #0      // loop_idx
    
    mul x12, x1, x2 // ldc * SVL_s

    add x13, x0, x2, LSL #2     // x0 + SVL_s * 4
    add x14, x0, x12, LSL #2    // x0 + SVL_s * ldc * 4
    add x15, x14, x2, LSL #2    
 
    mov x12, #0
    .load_c_i32_32x32_Loop:
        ld1w z0.s, p0/z, [x0, x9, LSL #2] 
        ld1w z1.s, p0/z, [x13, x9, LSL #2]
        ld1w z2.s, p0/z, [x14, x9, LSL #2] 
        ld1w z3.s, p0/z, [x15, x9, LSL #2]

        mov za0h.s[w12, 0], p0/m, z0.s
        mov za1h.s[w12, 0], p0/m, z1.s
        mov za2h.s[w12, 0], p0/m, z2.s  
        mov za3h.s[w12, 0], p0/m, z3.s 

        add w12, w12, #1    // ++ZA tile idx
        add x9, x9, x1      // ++C_inter_row_idx
        add x8, x8, #1      // ++loop_idx

        cmp x8, x2
        blt .load_c_i32_32x32_Loop  
    ret


// extern "C" void cal_s8s8s32_32x32(int8_t* A, int8_t* B, int K(?), int SVL_s);
// min_K = 8 because of loop unroll
.global cal_s8s8s32_32x32
.align 4
cal_s8s8s32_32x32:
    ptrue    p0.b

    mov x13, #4
    sdiv x9, x2, x13        // loop_max_idx: tile size: x9 = K / 4 
    mov x10, #0             // loop idx

    mul x13, x2, x3        
    mov x5, x0
    add x6, x0, x13         // a2: a1 + lda(L1_K) * SVL_s * sizeof(int8_t)
    mov x7, x1             
    add x8, x1, x13         // b2: b1 + ldb(L1_K) * SVL_s * sizeof(int8_t)

    .cal_s8s8s32_32x32_loop:
        ld1b   {z0.b}, p0/z, [x5]  // a1
        ld1b   {z1.b}, p0/z, [x6]  // a2
        ld1b   {z2.b}, p0/z, [x7]  // b1
        ld1b   {z3.b}, p0/z, [x8]  // b2
        
        add x5, x5, x3, LSL #2
        add x6, x6, x3, LSL #2
        add x7, x7, x3, LSL #2
        add x8, x8, x3, LSL #2
        
        ld1b   {z4.b}, p0/z, [x5]  // a1
        ld1b   {z5.b}, p0/z, [x6]  // a2
        ld1b   {z6.b}, p0/z, [x7]  // b1
        ld1b   {z7.b}, p0/z, [x8]  // b2
        
        add x5, x5, x3, LSL #2
        add x6, x6, x3, LSL #2
        add x7, x7, x3, LSL #2
        add x8, x8, x3, LSL #2

        smopa za0.s, p0/m, p0/m, z0.b, z2.b // za0: a1 * b1
        smopa za1.s, p0/m, p0/m, z0.b, z3.b // za1: a1 * b2
        smopa za2.s, p0/m, p0/m, z1.b, z2.b // za2: a2 * b1
        smopa za3.s, p0/m, p0/m, z1.b, z3.b // za3: a2 * b2

        smopa za0.s, p0/m, p0/m, z4.b, z6.b // za0: a1 * b1
        smopa za1.s, p0/m, p0/m, z4.b, z7.b // za1: a1 * b2
        smopa za2.s, p0/m, p0/m, z5.b, z6.b // za2: a2 * b1
        smopa za3.s, p0/m, p0/m, z5.b, z7.b // za3: a2 * b2        

        add    x10, x10, #2
        cmp    x10, x9
        blt    .cal_s8s8s32_32x32_loop

    ret 

// store_i32_32x32(int32_t* C, int ldc, int SVL_s=16)
.global store_i32_32x32
.align 4
store_i32_32x32:
    ptrue    p0.b       

    add x8, x0, x2, LSL #2
    mul x12, x1, x2     // ldc * SVL_s
    add x9, x0, x12, LSL #2
    add x10, x9, x2, LSL #2

    mov x7, #0
    mov w12, #0
    mov x13, #0
    .store_i32_32x32_Loop:

        st1w {za0h.s[w12, 0]}, p0, [x0, x7, LSL #2]     // 16 * 4(words)
        st1w {za1h.s[w12, 0]}, p0, [x8, x7, LSL #2]
        st1w {za2h.s[w12, 0]}, p0, [x9, x7, LSL #2]
        st1w {za3h.s[w12, 0]}, p0, [x10, x7, LSL #2]  

        add     w12, w12, #1    // za tile idx++
        add     x7, x7, x1      // add ldc to next row
        add     x13, x13, #1    // idx++

        cmp     x13, x2  // cmp idx < SVL_s
        blt     .store_i32_32x32_Loop

    ret    

// void pack_a_L2_kernel(int8_t* A_base, int8_t* buffer_base, int lda, int now_M, int max_M);
.global pack_a_L2_kernel
.align 4
pack_a_L2_kernel:
    whilelt     p1.b, x3, x4 
    ptrue   p0.b

    mov     x6, x0
    
    ld1b    {z0.b}, p1/z, [x6]
    add     x6, x6, x2          // add lda to A's next row 
    ld1b    {z1.b}, p1/z, [x6]
    add     x6, x6, x2
    ld1b    {z2.b}, p1/z, [x6]
    add     x6, x6, x2
    ld1b    {z3.b}, p1/z, [x6]

    trn1    z4.b, z0.b, z1.b    // even ele, count from zero 
    trn2    z5.b, z0.b, z1.b    // odd ele
    trn1    z6.b, z2.b, z3.b
    trn2    z7.b, z2.b, z3.b

    trn1    z8.h, z4.h, z6.h    // idx0
    trn2    z9.h, z4.h, z6.h    // idx2
    trn1    z10.h, z5.h, z7.h   // idx1
    trn2    z11.h, z5.h, z7.h   // idx3

    mov     x6, x1
    st1b    {z8.b}, p0, [x6]
    add     x6, x6, #64         // add SVL_s to buffer_A's next location
    st1b    {z10.b}, p0, [x6]
    add     x6, x6, #64
    st1b    {z9.b}, p0, [x6]
    add     x6, x6, #64
    st1b    {z11.b}, p0, [x6]

    ret

// extern "C" void load_c_i32_16x64(int32_t* C, int ldc, int SVL_s);
.global load_c_i32_16x64
.align 4
load_c_i32_16x64: 
    ptrue    p0.b

    mov x9, #0      // C_inter_row_idx 
    mov x8, #0      // loop_idx
    
    add x13, x0, x2, LSL #2     
    add x14, x13, x2, LSL #2    
    add x15, x14, x2, LSL #2    
 
    mov x12, #0
    .load_c_i32_16x64_Loop:
        ld1w z0.s, p0/z, [x0, x9, LSL #2] 
        ld1w z1.s, p0/z, [x13, x9, LSL #2]
        ld1w z2.s, p0/z, [x14, x9, LSL #2] 
        ld1w z3.s, p0/z, [x15, x9, LSL #2]

        mov za0h.s[w12, 0], p0/m, z0.s
        mov za1h.s[w12, 0], p0/m, z1.s
        mov za2h.s[w12, 0], p0/m, z2.s  
        mov za3h.s[w12, 0], p0/m, z3.s 

        add w12, w12, #1    // ++ZA tile idx
        add x9, x9, x1      // ++C_inter_row_idx
        add x8, x8, #1      // ++loop_idx

        cmp x8, x2
        blt .load_c_i32_16x64_Loop  
    ret

// extern "C" void cal_s8s8s32_16x64(int8_t* A, int8_t* B, int K(?), int SVL_s);
.global cal_s8s8s32_16x64
.align 4
cal_s8s8s32_16x64:
    ptrue    p0.b

    mov x13, #4
    sdiv x9, x2, x13        // loop_max_idx: tile size: x9 = K / 4 
    mov x10, #0             // loop idx
     
    mov x5, x0
    mov x7, x1 

    .cal_s8s8s32_16x64_loop:
        ld1b   {z0.b}, p0/z, [x5]  // a1
        add x5, x5, #256
        ld1b   {z2.b}, p0/z, [x7]  // b1
        add x7, x7, #64
        ld1b   {z3.b}, p0/z, [x7]  // b2
        add x7, x7, #64
        ld1b   {z4.b}, p0/z, [x7]  // b3
        add x7, x7, #64
        ld1b   {z5.b}, p0/z, [x7] // b4
        add x7, x7, #64

        smopa za0.s, p0/m, p0/m, z0.b, z2.b 
        smopa za1.s, p0/m, p0/m, z0.b, z3.b 
        smopa za2.s, p0/m, p0/m, z0.b, z4.b 
        smopa za3.s, p0/m, p0/m, z0.b, z5.b      

        add    x10, x10, #1
        cmp    x10, x9
        blt    .cal_s8s8s32_16x64_loop

    ret 

// store_i32_16x64(int32_t* C, int ldc, int SVL_s=16)
.global store_i32_16x64
.align 4
store_i32_16x64:
    ptrue    p0.b       

    add x8, x0, x2, LSL #2
    add x9, x8, x2, LSL #2
    add x10, x9, x2, LSL #2

    mov x7, #0
    mov w12, #0
    mov x13, #0
    .store_i32_16x64_Loop:

        st1w {za0h.s[w12, 0]}, p0, [x0, x7, LSL #2]     // 16 * 4(words)
        st1w {za1h.s[w12, 0]}, p0, [x8, x7, LSL #2]
        st1w {za2h.s[w12, 0]}, p0, [x9, x7, LSL #2]
        st1w {za3h.s[w12, 0]}, p0, [x10, x7, LSL #2]  

        add     w12, w12, #1    // za tile idx++
        add     x7, x7, x1      // add ldc to next row
        add     x13, x13, #1    // idx++

        cmp     x13, x2  // cmp idx < SVL_s
        blt     .store_i32_16x64_Loop

    ret    

// void store_i32_16x64_padding(int32_t* C, int ldc, int loop_max_idx, float alpha, svbool_t pg0, svbool_t pg1, svbool_t pg2, svbool_t pg3); 
.global store_i32_16x64_padding
.align 4
store_i32_16x64_padding:
    ptrue    p7.b
    add x8, x0, #64
    add x9, x8, #64
    add x10, x9, #64

    mov x7, #0
    mov w12, #0
    mov x13, #0

    sub sp, sp, #0x30          // peek svfdup's code
    str s0, [sp]         
    ld1rw {z8.s}, p7/z, [sp]   // Load and broadcast unsigned word to vector
    add sp, sp, #0x30       

    .store_i32_16x64_padding_Loop:
        mov  z0.s, p0/m, za0h.s[w12, 0]
        mov  z1.s, p1/m, za1h.s[w12, 0]
        mov  z2.s, p2/m, za2h.s[w12, 0]
        mov  z3.s, p3/m, za3h.s[w12, 0]

        scvtf  z4.s, p0/m, z0.s
        scvtf  z5.s, p1/m, z1.s
        scvtf  z6.s, p2/m, z2.s
        scvtf  z7.s, p3/m, z3.s

        fmul z4.s, p0/m, z4.s, z8.s
        fmul z5.s, p1/m, z5.s, z8.s
        fmul z6.s, p2/m, z6.s, z8.s
        fmul z7.s, p3/m, z7.s, z8.s

        st1w z4.s, p0, [x0, x7, LSL #2]
        st1w z5.s, p1, [x8, x7, LSL #2]
        st1w z6.s, p2, [x9, x7, LSL #2]
        st1w z7.s, p3, [x10, x7, LSL #2] 
         

        // st1w {za0h.s[w12, 0]}, p0, [x0, x7, LSL #2]     // 16 * 4(words)
        // st1w {za1h.s[w12, 0]}, p1, [x8, x7, LSL #2]
        // st1w {za2h.s[w12, 0]}, p2, [x9, x7, LSL #2]
        // st1w {za3h.s[w12, 0]}, p3, [x10, x7, LSL #2]  

        add     w12, w12, #1    // za tile idx++
        add     x7, x7, x1      // add ldc to next row
        add     x13, x13, #1    // idx++

        cmp     x13, x2  // cmp idx < SVL_s
        blt     .store_i32_16x64_padding_Loop

    ret        


// void store_i32_32x32_padding(int32_t* C, int ldc, int loop_max_idx1, int loop_max_idx2, svbool_t pg0, svbool_t pg1);
.global store_i32_32x32_padding
.align 4
store_i32_32x32_padding:
    ptrue    p7.b

    add x8, x0, #64
    
    add x9, x0, x1, LSL #6      // x0 + 16 * ldc * 4
    add x10, x9, #64

    mov x7, #0
    mov w12, #0
    mov x13, #0
    .store_i32_32x32_padding_Loop1:         
        st1w {za0h.s[w12, 0]}, p0, [x0, x7, LSL #2]     // 16 * 4(words)
        st1w {za1h.s[w12, 0]}, p1, [x8, x7, LSL #2]
         
        add     w12, w12, #1    // za tile idx++
        add     x7, x7, x1      // add ldc to next row
        add     x13, x13, #1    // idx++

        cmp     x13, x2  // cmp idx < max_idx(padding M) 
        blt     .store_i32_32x32_padding_Loop1

    mov x7, #0
    mov w12, #0
    mov x13, #0

    cmp x13, x3
    bge .store_i32_32x32_padding_Loop2_end
    .store_i32_32x32_padding_Loop2:
        st1w {za2h.s[w12, 0]}, p0, [x9, x7, LSL #2]
        st1w {za3h.s[w12, 0]}, p1, [x10, x7, LSL #2] 

        add     w12, w12, #1    // za tile idx++
        add     x7, x7, x1      // add ldc to next row
        add     x13, x13, #1    // idx++
        
        cmp     x13, x3  // cmp idx < max_idx(padding M)
        blt     .store_i32_32x32_padding_Loop2
    .store_i32_32x32_padding_Loop2_end:

    ret  
// void store_i32_32x32_padding_pack(int32_t* C);
.global store_i32_32x32_padding_pack_i32
.align 4
store_i32_32x32_padding_pack_i32:
    ptrue    p7.b

    mov x8, x0
    add x9, x0, #256   // next za tile num 
    add x10, x0, #2048
    add x11, x10, #256

    mov x7, #0
    mov w12, #0
    mov x13, #0
    mov x14, #16
    mov x15, #32
    mov x16, #48
    .store_i32_32x32_padding_pack_i32_Loop1:         
        st1w {za0v.s[w12, 0]}, p7, [x8]     // 16 * 4(words)
        st1w {za0v.s[w12, 1]}, p7, [x8, x14]    // x0 + 16 * 4
        st1w {za0v.s[w12, 2]}, p7, [x8, x15] // x0 + 32 * 4
        st1w {za0v.s[w12, 3]}, p7, [x8, x16]    // x0 + 48 * 4

        st1w {za2v.s[w12, 0]}, p7, [x9]     
        st1w {za2v.s[w12, 1]}, p7, [x9, x14]
        st1w {za2v.s[w12, 2]}, p7, [x9, x15]     
        st1w {za2v.s[w12, 3]}, p7, [x9, x16]

        st1w {za1v.s[w12, 0]}, p7, [x10]     
        st1w {za1v.s[w12, 1]}, p7, [x10, x14]
        st1w {za1v.s[w12, 2]}, p7, [x10, x15]
        st1w {za1v.s[w12, 3]}, p7, [x10, x16]

        st1w {za3v.s[w12, 0]}, p7, [x11]     
        st1w {za3v.s[w12, 1]}, p7, [x11, x14]
        st1w {za3v.s[w12, 2]}, p7, [x11, x15]
        st1w {za3v.s[w12, 3]}, p7, [x11, x16]

        add     x8, x8, #512
        add     x9, x9, #512
        add     x10, x10, #512
        add     x11, x11, #512

        add     w12, w12, #4    // za tile idx++
        add     x13, x13, #4    // idx++

        cmp     x13, #16  // smopa's res is paddinged, we just move all res including 0 to resC  
        blt     .store_i32_32x32_padding_pack_i32_Loop1

    ret  

// void store_i32_32x32_padding_pack(float* C, const float* alpha);
.global store_i32_32x32_padding_pack_fp32
.align 4
store_i32_32x32_padding_pack_fp32:
    ptrue    p7.b

    mov x8, x0
    add x9, x0, #256   // next za tile num 
    add x10, x0, #2048
    add x11, x10, #256

    ld1rw {z8.s}, p7/z, [x1]

    mov x7, #0
    mov w12, #0
    mov x13, #0
    mov x14, #16
    mov x15, #32
    mov x16, #48
    .store_i32_32x32_padding_pack_fp32_Loop1:         
        mov  z0.s, p7/m, za0v.s[w12, 0]
        mov  z1.s, p7/m, za0v.s[w12, 1]
        mov  z2.s, p7/m, za0v.s[w12, 2]
        mov  z3.s, p7/m, za0v.s[w12, 3]

        scvtf  z4.s, p7/m, z0.s
        scvtf  z5.s, p7/m, z1.s
        scvtf  z6.s, p7/m, z2.s
        scvtf  z7.s, p7/m, z3.s

        fmul z4.s, p7/m, z4.s, z8.s
        fmul z5.s, p7/m, z5.s, z8.s
        fmul z6.s, p7/m, z6.s, z8.s
        fmul z7.s, p7/m, z7.s, z8.s

        st1w z4.s, p7, [x8]     
        st1w z5.s, p7, [x8, x14, LSL #2]
        st1w z6.s, p7, [x8, x15, LSL #2]
        st1w z7.s, p7, [x8, x16, LSL #2]

        mov  z0.s, p7/m, za2v.s[w12, 0]
        mov  z1.s, p7/m, za2v.s[w12, 1]
        mov  z2.s, p7/m, za2v.s[w12, 2]
        mov  z3.s, p7/m, za2v.s[w12, 3]

        scvtf  z4.s, p7/m, z0.s
        scvtf  z5.s, p7/m, z1.s
        scvtf  z6.s, p7/m, z2.s
        scvtf  z7.s, p7/m, z3.s

        fmul z4.s, p7/m, z4.s, z8.s
        fmul z5.s, p7/m, z5.s, z8.s
        fmul z6.s, p7/m, z6.s, z8.s
        fmul z7.s, p7/m, z7.s, z8.s

        st1w z4.s, p7, [x9]     
        st1w z5.s, p7, [x9, x14, LSL #2]
        st1w z6.s, p7, [x9, x15, LSL #2] 
        st1w z7.s, p7, [x9, x16, LSL #2]

        mov  z0.s, p7/m, za1v.s[w12, 0]
        mov  z1.s, p7/m, za1v.s[w12, 1]
        mov  z2.s, p7/m, za1v.s[w12, 2]
        mov  z3.s, p7/m, za1v.s[w12, 3]

        scvtf  z4.s, p7/m, z0.s
        scvtf  z5.s, p7/m, z1.s
        scvtf  z6.s, p7/m, z2.s
        scvtf  z7.s, p7/m, z3.s

        fmul z4.s, p7/m, z4.s, z8.s
        fmul z5.s, p7/m, z5.s, z8.s
        fmul z6.s, p7/m, z6.s, z8.s
        fmul z7.s, p7/m, z7.s, z8.s

        st1w z4.s, p7, [x10]     
        st1w z5.s, p7, [x10, x14, LSL #2]
        st1w z6.s, p7, [x10, x15, LSL #2] 
        st1w z7.s, p7, [x10, x16, LSL #2]

        mov  z0.s, p7/m, za3v.s[w12, 0]
        mov  z1.s, p7/m, za3v.s[w12, 1]
        mov  z2.s, p7/m, za3v.s[w12, 2]
        mov  z3.s, p7/m, za3v.s[w12, 3]

        scvtf  z4.s, p7/m, z0.s
        scvtf  z5.s, p7/m, z1.s
        scvtf  z6.s, p7/m, z2.s
        scvtf  z7.s, p7/m, z3.s

        fmul z4.s, p7/m, z4.s, z8.s
        fmul z5.s, p7/m, z5.s, z8.s
        fmul z6.s, p7/m, z6.s, z8.s
        fmul z7.s, p7/m, z7.s, z8.s

        st1w z4.s, p7, [x11]     
        st1w z5.s, p7, [x11, x14, LSL #2]
        st1w z6.s, p7, [x11, x15, LSL #2] 
        st1w z7.s, p7, [x11, x16, LSL #2]       

        add     x8, x8, #512
        add     x9, x9, #512
        add     x10, x10, #512
        add     x11, x11, #512

        add     w12, w12, #4    // za tile idx++
        add     x13, x13, #4    // idx++

        cmp     x13, #16  // smopa's res is paddinged, we just move all res including 0 to resC  
        blt     .store_i32_32x32_padding_pack_fp32_Loop1

    ret  

// svfloat32_t store_i32_32x32_padding_pack_fp32_getmax(float* C, const float *alpha, const float* max);
.global store_i32_32x32_padding_pack_fp32_getmax
.align 4
store_i32_32x32_padding_pack_fp32_getmax:
    ptrue    p7.b

    st1w    {z8.s}, p7, [sp]
    sub     sp, sp, #64
    st1w    {z9.s}, p7, [sp]
    sub     sp, sp, #64

    mov x8, x0
    add x9, x0, #256   // next za tile num 
    add x10, x0, #2048
    add x11, x10, #256

    ld1rw {z8.s}, p7/z, [x1]

    mov x7, #0
    mov w12, #0
    mov x13, #0
    mov x14, #16
    mov x15, #32
    mov x16, #48

    //  fdup z9.s, #0.0
    mov z9.s, p7/m, #0
    .store_i32_32x32_padding_pack_fp32_getmax_Loop1:         
        mov  z0.s, p7/m, za0v.s[w12, 0]
        mov  z1.s, p7/m, za0v.s[w12, 1]
        mov  z2.s, p7/m, za0v.s[w12, 2]
        mov  z3.s, p7/m, za0v.s[w12, 3]

        scvtf  z4.s, p7/m, z0.s
        scvtf  z5.s, p7/m, z1.s
        scvtf  z6.s, p7/m, z2.s
        scvtf  z7.s, p7/m, z3.s

        fmul z4.s, p7/m, z4.s, z8.s
        fmul z5.s, p7/m, z5.s, z8.s
        fmul z6.s, p7/m, z6.s, z8.s
        fmul z7.s, p7/m, z7.s, z8.s

        st1w z4.s, p7, [x8]     
        st1w z5.s, p7, [x8, x14, LSL #2]
        st1w z6.s, p7, [x8, x15, LSL #2]
        st1w z7.s, p7, [x8, x16, LSL #2]

        fabs z4.s, p7/m, z4.s
        fabs z5.s, p7/m, z5.s
        fabs z6.s, p7/m, z6.s
        fabs z7.s, p7/m, z7.s

        fmax z9.s, p7/m, z9.s, z4.s
        fmax z9.s, p7/m, z9.s, z5.s
        fmax z9.s, p7/m, z9.s, z6.s
        fmax z9.s, p7/m, z9.s, z7.s

        mov  z0.s, p7/m, za2v.s[w12, 0]
        mov  z1.s, p7/m, za2v.s[w12, 1]
        mov  z2.s, p7/m, za2v.s[w12, 2]
        mov  z3.s, p7/m, za2v.s[w12, 3]

        scvtf  z4.s, p7/m, z0.s
        scvtf  z5.s, p7/m, z1.s
        scvtf  z6.s, p7/m, z2.s
        scvtf  z7.s, p7/m, z3.s

        fmul z4.s, p7/m, z4.s, z8.s
        fmul z5.s, p7/m, z5.s, z8.s
        fmul z6.s, p7/m, z6.s, z8.s
        fmul z7.s, p7/m, z7.s, z8.s

        st1w z4.s, p7, [x9]     
        st1w z5.s, p7, [x9, x14, LSL #2]
        st1w z6.s, p7, [x9, x15, LSL #2] 
        st1w z7.s, p7, [x9, x16, LSL #2]

        fabs z4.s, p7/m, z4.s
        fabs z5.s, p7/m, z5.s
        fabs z6.s, p7/m, z6.s
        fabs z7.s, p7/m, z7.s
        
        fmax z9.s, p7/m, z9.s, z4.s
        fmax z9.s, p7/m, z9.s, z5.s
        fmax z9.s, p7/m, z9.s, z6.s
        fmax z9.s, p7/m, z9.s, z7.s

        mov  z0.s, p7/m, za1v.s[w12, 0]
        mov  z1.s, p7/m, za1v.s[w12, 1]
        mov  z2.s, p7/m, za1v.s[w12, 2]
        mov  z3.s, p7/m, za1v.s[w12, 3]

        scvtf  z4.s, p7/m, z0.s
        scvtf  z5.s, p7/m, z1.s
        scvtf  z6.s, p7/m, z2.s
        scvtf  z7.s, p7/m, z3.s

        fmul z4.s, p7/m, z4.s, z8.s
        fmul z5.s, p7/m, z5.s, z8.s
        fmul z6.s, p7/m, z6.s, z8.s
        fmul z7.s, p7/m, z7.s, z8.s

        st1w z4.s, p7, [x10]     
        st1w z5.s, p7, [x10, x14, LSL #2]
        st1w z6.s, p7, [x10, x15, LSL #2] 
        st1w z7.s, p7, [x10, x16, LSL #2]

        fabs z4.s, p7/m, z4.s
        fabs z5.s, p7/m, z5.s
        fabs z6.s, p7/m, z6.s
        fabs z7.s, p7/m, z7.s

        fmax z9.s, p7/m, z9.s, z4.s
        fmax z9.s, p7/m, z9.s, z5.s
        fmax z9.s, p7/m, z9.s, z6.s
        fmax z9.s, p7/m, z9.s, z7.s  

        mov  z0.s, p7/m, za3v.s[w12, 0]
        mov  z1.s, p7/m, za3v.s[w12, 1]
        mov  z2.s, p7/m, za3v.s[w12, 2]
        mov  z3.s, p7/m, za3v.s[w12, 3]

        scvtf  z4.s, p7/m, z0.s
        scvtf  z5.s, p7/m, z1.s
        scvtf  z6.s, p7/m, z2.s
        scvtf  z7.s, p7/m, z3.s

        fmul z4.s, p7/m, z4.s, z8.s
        fmul z5.s, p7/m, z5.s, z8.s
        fmul z6.s, p7/m, z6.s, z8.s
        fmul z7.s, p7/m, z7.s, z8.s

        st1w z4.s, p7, [x11]     
        st1w z5.s, p7, [x11, x14, LSL #2]
        st1w z6.s, p7, [x11, x15, LSL #2] 
        st1w z7.s, p7, [x11, x16, LSL #2] 

        fabs z4.s, p7/m, z4.s
        fabs z5.s, p7/m, z5.s
        fabs z6.s, p7/m, z6.s
        fabs z7.s, p7/m, z7.s

        fmax z9.s, p7/m, z9.s, z4.s
        fmax z9.s, p7/m, z9.s, z5.s
        fmax z9.s, p7/m, z9.s, z6.s
        fmax z9.s, p7/m, z9.s, z7.s

        add     x8, x8, #512
        add     x9, x9, #512
        add     x10, x10, #512
        add     x11, x11, #512

        add     w12, w12, #4    // za tile idx++
        add     x13, x13, #4    // idx++

        cmp     x13, #16  // smopa's res is paddinged, we just move all res including 0 to resC  
        blt     .store_i32_32x32_padding_pack_fp32_getmax_Loop1

    mov z0.s, p7/m, z9.s
    // fmaxv  s0, p7, z8.s
    // ldr    s1, [x2]
    // fmax   s0, s0, s1      
    // str    s0, [x2]  

    ld1w    {z9.s}, p7/z, [sp]
    add     sp, sp, #64 
    ld1w    {z8.s}, p7/z, [sp]
    add     sp, sp, #64

    ret 

// svfloat32_t store_i32_32x32_padding_pack_fp16_getmax(float16_t* C, const float *alpha);
.global store_i32_32x32_padding_pack_fp16_getmax
.align 4
store_i32_32x32_padding_pack_fp16_getmax:
    ptrue    p7.b

    sub     sp, sp, #64
    st1w    {z8.s}, p7, [sp]
    sub     sp, sp, #64
    st1w    {z9.s}, p7, [sp]
    sub     sp, sp, #64
    st1w    {z10.s}, p7, [sp]
    sub     sp, sp, #64
    st1w    {z11.s}, p7, [sp]


    mov x8, x0
    add x9, x0, #128   // next za tile num: 64 fp32(64x4) -> 64 fp16(64x2) 
    add x10, x0, #1024   // 16x16x2x4(2048) -> 16x16x2x2(1024)
    add x11, x10, #128

    ld1rw {z8.s}, p7/z, [x1]

    mov x7, #0
    mov w12, #0
    mov x13, #0
    mov x14, #32

    //  fdup z9.s, #0.0
    mov z9.s, p7/m, #0
    .store_i32_32x32_padding_pack_fp16_getmax_Loop1:    
        //                                  za0v     
        mov  z0.s, p7/m, za0v.s[w12, 0]     // profile : ST1H { <Zt>.D }, <Pg>, [<Zn>.D{, #<imm>}]
        mov  z1.s, p7/m, za0v.s[w12, 1]
        mov  z2.s, p7/m, za0v.s[w12, 2]
        mov  z3.s, p7/m, za0v.s[w12, 3]
        // int32->fp32
        scvtf  z4.s, p7/m, z0.s
        scvtf  z5.s, p7/m, z1.s
        scvtf  z6.s, p7/m, z2.s
        scvtf  z7.s, p7/m, z3.s
        fmul z4.s, p7/m, z4.s, z8.s
        fmul z5.s, p7/m, z5.s, z8.s
        fmul z6.s, p7/m, z6.s, z8.s
        fmul z7.s, p7/m, z7.s, z8.s
        // fp32->fp16
        fcvt z10.h, p7/m, z4.s 
        fcvtnt  z10.h, p7/m, z6.s
        fcvt z11.h, p7/m, z5.s
        fcvtnt z11.h, p7/m, z7.s
        
        // st1h 
        st1h z10.h, p7, [x8]
        st1h z11.h, p7, [x8, x14, LSL #1]
        // get absmax(fp32)
        fabs z4.s, p7/m, z4.s
        fabs z5.s, p7/m, z5.s
        fabs z6.s, p7/m, z6.s
        fabs z7.s, p7/m, z7.s
        fmax z9.s, p7/m, z9.s, z4.s
        fmax z9.s, p7/m, z9.s, z5.s
        fmax z9.s, p7/m, z9.s, z6.s
        fmax z9.s, p7/m, z9.s, z7.s
        
        //                                  za2v
        mov  z0.s, p7/m, za2v.s[w12, 0]
        mov  z1.s, p7/m, za2v.s[w12, 1]
        mov  z2.s, p7/m, za2v.s[w12, 2]
        mov  z3.s, p7/m, za2v.s[w12, 3]

        scvtf  z4.s, p7/m, z0.s
        scvtf  z5.s, p7/m, z1.s
        scvtf  z6.s, p7/m, z2.s
        scvtf  z7.s, p7/m, z3.s
        fmul z4.s, p7/m, z4.s, z8.s
        fmul z5.s, p7/m, z5.s, z8.s
        fmul z6.s, p7/m, z6.s, z8.s
        fmul z7.s, p7/m, z7.s, z8.s
        // fp32->fp16
        fcvt z10.h, p7/m, z4.s 
        fcvtnt  z10.h, p7/m, z6.s
        fcvt z11.h, p7/m, z5.s
        fcvtnt z11.h, p7/m, z7.s
        // st1h 
        st1h z10.h, p7, [x9]
        st1h z11.h, p7, [x9, x14, LSL #1]
        // get absmax(fp32)
        fabs z4.s, p7/m, z4.s
        fabs z5.s, p7/m, z5.s
        fabs z6.s, p7/m, z6.s
        fabs z7.s, p7/m, z7.s
        fmax z9.s, p7/m, z9.s, z4.s
        fmax z9.s, p7/m, z9.s, z5.s
        fmax z9.s, p7/m, z9.s, z6.s
        fmax z9.s, p7/m, z9.s, z7.s

        //                                  za1v 
        mov  z0.s, p7/m, za1v.s[w12, 0]
        mov  z1.s, p7/m, za1v.s[w12, 1]
        mov  z2.s, p7/m, za1v.s[w12, 2]
        mov  z3.s, p7/m, za1v.s[w12, 3]

        scvtf  z4.s, p7/m, z0.s
        scvtf  z5.s, p7/m, z1.s
        scvtf  z6.s, p7/m, z2.s
        scvtf  z7.s, p7/m, z3.s
        fmul z4.s, p7/m, z4.s, z8.s
        fmul z5.s, p7/m, z5.s, z8.s
        fmul z6.s, p7/m, z6.s, z8.s
        fmul z7.s, p7/m, z7.s, z8.s
        // fp32->fp16
        fcvt z10.h, p7/m, z4.s 
        fcvtnt  z10.h, p7/m, z6.s
        fcvt z11.h, p7/m, z5.s
        fcvtnt z11.h, p7/m, z7.s
        // st1h 
        st1h z10.h, p7, [x10]     
        st1h z11.h, p7, [x10, x14, LSL #1]

        fabs z4.s, p7/m, z4.s
        fabs z5.s, p7/m, z5.s
        fabs z6.s, p7/m, z6.s
        fabs z7.s, p7/m, z7.s
        fmax z9.s, p7/m, z9.s, z4.s
        fmax z9.s, p7/m, z9.s, z5.s
        fmax z9.s, p7/m, z9.s, z6.s
        fmax z9.s, p7/m, z9.s, z7.s

        //                                  za3v
        mov  z0.s, p7/m, za3v.s[w12, 0]
        mov  z1.s, p7/m, za3v.s[w12, 1]
        mov  z2.s, p7/m, za3v.s[w12, 2]
        mov  z3.s, p7/m, za3v.s[w12, 3]
        scvtf  z4.s, p7/m, z0.s
        scvtf  z5.s, p7/m, z1.s
        scvtf  z6.s, p7/m, z2.s
        scvtf  z7.s, p7/m, z3.s
        fmul z4.s, p7/m, z4.s, z8.s
        fmul z5.s, p7/m, z5.s, z8.s
        fmul z6.s, p7/m, z6.s, z8.s
        fmul z7.s, p7/m, z7.s, z8.s
        // fp32->fp16
        fcvt z10.h, p7/m, z4.s 
        fcvtnt  z10.h, p7/m, z6.s
        fcvt z11.h, p7/m, z5.s
        fcvtnt z11.h, p7/m, z7.s
        // st1h 
        st1h z10.h, p7, [x11]      
        st1h z11.h, p7, [x11, x14, LSL #1]

        fabs z4.s, p7/m, z4.s
        fabs z5.s, p7/m, z5.s
        fabs z6.s, p7/m, z6.s
        fabs z7.s, p7/m, z7.s
        fmax z9.s, p7/m, z9.s, z4.s
        fmax z9.s, p7/m, z9.s, z5.s
        fmax z9.s, p7/m, z9.s, z6.s
        fmax z9.s, p7/m, z9.s, z7.s
      
        add     x8, x8, #256
        add     x9, x9, #256
        add     x10, x10, #256
        add     x11, x11, #256

        add     w12, w12, #4    // za tile idx++
        add     x13, x13, #4    // idx++

        cmp     x13, #16  // smopa's res is paddinged, we just move all res including 0 to resC  
        blt     .store_i32_32x32_padding_pack_fp16_getmax_Loop1

    mov z0.s, p7/m, z9.s

    ld1w    {z11.s}, p7/z, [sp]
    add     sp, sp, #64  
    ld1w    {z10.s}, p7/z, [sp]
    add     sp, sp, #64
    ld1w    {z9.s}, p7/z, [sp]
    add     sp, sp, #64  
    ld1w    {z8.s}, p7/z, [sp]
    add     sp, sp, #64
     
    ret 

// (int, int, svbool_t, svbool_t)
.global test_passing_args
.align 4
test_passing_args:

    whilelt p5.b, x0, x1
    mov     x11, x0
    mov     x12, x1
    mov     p3.b, p0.b
    mov     p4.b, p1.b
    ret


// void pack_cal_16x64(int8_t* A_base, int lda, int8_t* B_base, int ldb, int32_t* C, int ldc, svbool_t(b8)pg_M, svbool_t(b8)pg_N);
.global pack_cal_16x64
.align 4
pack_cal_16x64:
    
    ptrue p7.b 

    // load and trn A
    mov     x11, x0
    
    ld1b    {z0.b}, p0/z, [x11]
    add     x11, x11, x1          // add lda to A's next row 
    ld1b    {z1.b}, p0/z, [x11]
    add     x11, x11, x1
    ld1b    {z2.b}, p0/z, [x11]
    add     x11, x11, x1
    ld1b    {z3.b}, p0/z, [x11]
// 
    //trn1    z4.b, z0.b, z1.b    // even ele, count from zero 
    //trn2    z5.b, z0.b, z1.b    // odd ele
    //trn1    z6.b, z2.b, z3.b
    //trn2    z7.b, z2.b, z3.b
    //trn1    z8.h, z4.h, z6.h    // idx0
    //trn1    z9.h, z5.h, z7.h   // idx1
    //trn2    z10.h, z4.h, z6.h    // idx2
    //trn2    z11.h, z5.h, z7.h   // idx3

    // load and trn B
    mov     x12, x2

    ld1b    {z12.b}, p1/z, [x12]
    add     x12, x12, x3          // add lda to A's next row 
    ld1b    {z13.b}, p1/z, [x12]
    add     x12, x12, x3
    ld1b    {z14.b}, p1/z, [x12]
    add     x12, x12, x3
    ld1b    {z15.b}, p1/z, [x12]
// 
    //trn1    z16.b, z12.b, z13.b    // even ele, count from zero 
    //trn2    z17.b, z12.b, z13.b    // odd ele
    //trn1    z18.b, z14.b, z15.b
    //trn2    z19.b, z14.b, z15.b
    //trn1    z20.h, z16.h, z18.h    // idx0
    //trn1    z21.h, z17.h, z19.h   // idx1
    //trn2    z22.h, z16.h, z18.h    // idx2
    //trn2    z23.h, z17.h, z19.h   // idx3

    // load ori C to ZA tile
    // add x13, x4, #64     
    // add x14, x13, #64   
    // add x15, x14, #64    
    //mov x12, #0     // za_idx
    //mov x9, #0      // C_inter_row_idx 
    //mov x8, #0      // loop_idx
    //.pack_cal_16x64_load_Loop:
    //    ld1w z0.s, p7/z, [x4, x9, LSL #2] 
    //    ld1w z1.s, p7/z, [x13, x9, LSL #2]
    //    ld1w z2.s, p7/z, [x14, x9, LSL #2] 
    //    ld1w z3.s, p7/z, [x15, x9, LSL #2]
    //    mov za0h.s[w12, 0], p7/m, z0.s
    //    mov za1h.s[w12, 0], p7/m, z1.s
    //    mov za2h.s[w12, 0], p7/m, z2.s  
    //    mov za3h.s[w12, 0], p7/m, z3.s 
    //    add w12, w12, #1    // ++ZA tile idx
    //    add x9, x9, x5      // ++C_inter_row_idx
    //    add x8, x8, #1      // ++loop_idx
    //    cmp x8, #16
    //    blt .pack_cal_16x64_load_Loop  
        
    smopa za0.s, p7/m, p7/m, z8.b, z20.b 
    smopa za1.s, p7/m, p7/m, z8.b, z21.b 
    smopa za2.s, p7/m, p7/m, z8.b, z22.b 
    smopa za3.s, p7/m, p7/m, z8.b, z23.b


    add x13, x4, #64     
    add x14, x13, #64   
    add x15, x14, #64 
    mov x12, #0     // za_idx
    mov x9, #0      // C_inter_row_idx
    mov x8, #0      // loop_idx
    .pack_cal_16x64_store_loop:
        st1w {za0h.s[w12, 0]}, p0, [x4, x9, LSL #2]     // 16 * 4(words)
        st1w {za1h.s[w12, 0]}, p0, [x13, x9, LSL #2]
        st1w {za2h.s[w12, 0]}, p0, [x14, x9, LSL #2]
        st1w {za3h.s[w12, 0]}, p0, [x15, x9, LSL #2]  
        add     w12, w12, #1    // za tile idx++
        add     x9, x9, x5      // add ldc to next row
        add     x8, x8, #1      // idx++
        cmp     x8, #16  
        blt .pack_cal_16x64_store_loop


    ret

// void pack_cal_16xkx64(int8_t* A_base, int8_t* B_base, int32_t* C, int M, int K, int N, int8_t* buffer, svbool_t(b8)pg_M, svbool_t(b8)pg_N);
.global pack_cal_16xkx64
.align 4
pack_cal_16xkx64:
    stp x19, x20, [sp, #-16]!  // 保存 x19 和 x20
    stp x21, x22, [sp, #-16]!  // 保存 x21 和 x22
    stp x23, x24, [sp, #-16]!  // 保存 x23 和 x24
    stp x25, x26, [sp, #-16]!  // 保存 x25 和 x26
    stp x27, x28, [sp, #-16]!  // 保存 x27 和 x28

    ptrue p7.b 

    // load and trn B
    mov     x12, x2

    ld1b    {z12.b}, p1/z, [x12]
    add     x12, x12, x5          // add lda to A's next row 
    ld1b    {z13.b}, p1/z, [x12]
    add     x12, x12, x5
    ld1b    {z14.b}, p1/z, [x12]
    add     x12, x12, x5
    ld1b    {z15.b}, p1/z, [x12]
 
    trn1    z16.b, z12.b, z13.b    // even ele, count from zero 
    trn2    z17.b, z12.b, z13.b    // odd ele
    trn1    z18.b, z14.b, z15.b
    trn2    z19.b, z14.b, z15.b
    trn1    z20.h, z16.h, z18.h    // idx0
    trn1    z21.h, z17.h, z19.h   // idx1
    trn2    z22.h, z16.h, z18.h    // idx2
    trn2    z23.h, z17.h, z19.h   // idx3

    // load and trn A
    mov     x11, x0
    mov     x10, x6     // buffer_trn
    mov     x9, #0      // loop_idx
    .pack_cal_16xkx64_loop:

        ld1b    {z0.b}, p0/z, [x11]
        add     x11, x11, x3          // add lda to A's next row 
        ld1b    {z1.b}, p0/z, [x11]
        add     x11, x11, x3
        ld1b    {z2.b}, p0/z, [x11]
        add     x11, x11, x3
        ld1b    {z3.b}, p0/z, [x11]
        add     x11, x11, x3
        trn1    z4.b, z0.b, z1.b    // even ele, count from zero 
        trn2    z5.b, z0.b, z1.b    // odd ele
        trn1    z6.b, z2.b, z3.b
        trn2    z7.b, z2.b, z3.b
        trn1    z8.h, z4.h, z6.h    // idx0
        trn1    z9.h, z5.h, z7.h   // idx1
        trn2    z10.h, z4.h, z6.h    // idx2
        trn2    z11.h, z5.h, z7.h   // idx3

        smopa za0.s, p7/m, p7/m, z8.b, z20.b 
        smopa za1.s, p7/m, p7/m, z8.b, z21.b 
        smopa za2.s, p7/m, p7/m, z8.b, z22.b 
        smopa za3.s, p7/m, p7/m, z8.b, z23.b

        st1b  {z9.b}, p7, [x10]
        add x10, x10, #64
        st1b  {z10.b}, p7, [x10]
        add x10, x10, #64
        st1b  {z11.b}, p7, [x10]
        add x10, x10, #64

        add x9, x9, #4
        cmp x9, x4
        blt .pack_cal_16xkx64_loop

    add x16, x2, #64     
    add x17, x16, #64   
    add x18, x17, #64 
    mov x12, #0     // za_idx
    mov x13, #0
    mov x14, #0
    mov x15, #0
    mov x9, #0      // C_inter_row_idx
    mov x8, #0      // loop_idx

    .pack_cal_16xkx64_store_loop:
        st1w {za0h.s[w12, 0]}, p7, [x2, x9, LSL #2]     // 16 * 4(words)
        st1w {za1h.s[w13, 0]}, p7, [x16, x9, LSL #2]
        st1w {za2h.s[w14, 0]}, p7, [x17, x9, LSL #2]
        st1w {za3h.s[w15, 0]}, p7, [x18, x9, LSL #2]  
        add     w12, w12, #1    // za tile idx++
        add     w13, w13, #1
        add     w14, w14, #1
        add     w15, w15, #1
        add     x9, x9, x5      // add ldc to next row
        mov     z24.s, p7/m, za0h.s[w12, 0]
        mov     z25.s, p7/m, za1h.s[w13, 0]
        mov     z26.s, p7/m, za2h.s[w14, 0]
        mov     z27.s, p7/m, za3h.s[w15, 0]
        st1w    z24.s, p7, [x2, x9, LSL #2]
        st1w    z25.s, p7, [x16, x9, LSL #2]
        st1w    z26.s, p7, [x17, x9, LSL #2]
        st1w    z27.s, p7, [x18, x9, LSL #2]
        add     w12, w12, #1    // za tile idx++
        add     w13, w13, #1
        add     w14, w14, #1
        add     w15, w15, #1
        add     x9, x9, x5      // add ldc to next row  
        add     x8, x8, #2      // idx++
        cmp     x8, #16  
        blt .pack_cal_16xkx64_store_loop

    // next M of A
    mov     x10, x6     // buffer_trn
    mov     x20, #0      // loop_idx
    .pack_cal_16xkx64_M_loop:
        mov     x11, x10    
        add     x10, x10, #64  // next M of A            
        
        mov     x9, #0      // loop_idx
        
        zero {za0.s}
        zero {za1.s}
        zero {za2.s}
        zero {za3.s}
        .pack_cal_16xkx64_M_K_loop:
            ld1b    {z0.b}, p0/z, [x11]
            add   x11, x11, #192
            smopa za0.s, p7/m, p7/m, z0.b, z20.b 
            smopa za1.s, p7/m, p7/m, z0.b, z21.b 
            smopa za2.s, p7/m, p7/m, z0.b, z22.b 
            smopa za3.s, p7/m, p7/m, z0.b, z23.b

            add     x9, x9, #4
            cmp     x9, x4
            blt     .pack_cal_16xkx64_M_K_loop
        
        add x16, x2, x5, LSL #6         // C next M: C_base + 16 * ldc * 4
        add x17, x16, #64     
        add x18, x17, #64   
        add x19, x18, #64 

        mov x12, #0     // za_idx
        mov x13, #0     // za_idx
        mov x14, #0     // za_idx
        mov x15, #0     // za_idx

        mov x9, #0      // C_inter_row_idx
        mov x8, #0      // loop_idx
        .pack_cal_16xkx64_M_K_store_loop:
            st1w {za0h.s[w12, 0]}, p0, [x16, x9, LSL #2]     // 16 * 4(words)
            st1w {za1h.s[w13, 0]}, p0, [x17, x9, LSL #2]
            st1w {za2h.s[w14, 0]}, p0, [x18, x9, LSL #2]
            st1w {za3h.s[w15, 0]}, p0, [x19, x9, LSL #2]  

            add     x9, x9, x5      // add ldc to next row
            
            mov     z24.s, p7/m, za0h.s[w12, 1]
            mov     z25.s, p7/m, za1h.s[w13, 1]
            mov     z26.s, p7/m, za2h.s[w14, 1]
            mov     z27.s, p7/m, za3h.s[w15, 1]
            st1w    z24.s, p7, [x16, x9, LSL #2]
            st1w    z25.s, p7, [x17, x9, LSL #2]
            st1w    z26.s, p7, [x18, x9, LSL #2]
            st1w    z27.s, p7, [x19, x9, LSL #2] 
            
            add     w12, w12, #1    // za tile idx++
            add     w13, w13, #1    
            add     w14, w14, #1    
            add     w15, w15, #1
            add     x9, x9, x5      // add ldc to next row
            add     x8, x8, #2      // idx++
            cmp     x8, #16  
            blt .pack_cal_16xkx64_M_K_store_loop

        add x20, x20, #1
        cmp x20, #3
        blt .pack_cal_16xkx64_M_loop
 
    ldp x27, x28, [sp], #16    // 恢复 x27 和 x28
    ldp x25, x26, [sp], #16    // 恢复 x25 和 x26
    ldp x23, x24, [sp], #16    // 恢复 x23 和 x24
    ldp x21, x22, [sp], #16    // 恢复 x21 和 x22
    ldp x19, x20, [sp], #16    // 恢复 x19 和 x20
    ret

// .global cvti32toi8
// .align 4
// cvti32toi8:
//     uzp1  z4.s, z0.s, z1.s
//     uzp1  z5.s, z2.s, z3.s
//     uzp2  z9.s, z0.s, z1.s
//     uzp2  z10.s, z2.s, z3.s
// 
//     uzp1  z6.s, z4.s, z5.s
//     uzp2  z7.s, z4.s, z5.s
//     uzp1  z11.s, z9.s, z10.s
//     uzp2  z12.s, z9.s, z10.s
// 
//     sqxtnb z8.h, z6.s
//     sqxtnt z8.h, z7.s
// 
//     sqxtnb z13.h, z11.s
//     sqxtnt z13.h, z12.s
// 
//     sqxtnb z14.b, z8.h
//     sqxtnt z14.b, z13.h
// 
//     ret

.global cvti16toi8
.align 4
cvti16toi8:
    uzp1  z2.h, z0.h, z1.h
    uzp2  z3.h, z0.h, z1.h

    sqxtnb z4.b, z2.h
    sqxtnt z4.b, z3.h

    ret

// void smopa_32x32_packed_store(int8_t* A_base, int8_t* B_base, int32_t* C, int K, int ldc, const float* alpha, int max_idx1, int max_idx2, svbool_t pg0, svbool_t pg1);
.global smopa_32x32_packed_store
.align 4
smopa_32x32_packed_store:
    ptrue p7.b
    
    mov x8, x0
    add x9, x0, #64
    mov x10, x1
    add x11, x1, #64

    mov x12, #0
    .smopa_32x32_packed_cal_loop:
        ld1b    {z0.b}, p7/z, [x8]
        ld1b    {z1.b}, p7/z, [x9]
        ld1b    {z2.b}, p7/z, [x10]
        ld1b    {z3.b}, p7/z, [x11]

        smopa za0.s, p7/m, p7/m, z0.b, z2.b 
        smopa za1.s, p7/m, p7/m, z0.b, z3.b 
        smopa za2.s, p7/m, p7/m, z1.b, z2.b 
        smopa za3.s, p7/m, p7/m, z1.b, z3.b

        add     x8, x8, #128
        add     x9, x9, #128
        add     x10, x10, #128
        add     x11, x11, #128

        add     x12, x12, #4

        cmp     x12, x3
        blt .smopa_32x32_packed_cal_loop

    mov x8, x2
    add x9, x2, #64
    mov x10, #0
    mov x11, #0
    mov x12, #0     // za_idx
    ld1rw {z8.s}, p7/z, [x5]

    cmp     x11, x6
    bge     .smopa_32x32_packed_store_loop1_end
    .smopa_32x32_packed_store_loop1:
        mov  z0.s, p0/m, za0h.s[w12, 0]
        mov  z1.s, p1/m, za1h.s[w12, 0]
        scvtf  z4.s, p0/m, z0.s
        scvtf  z5.s, p1/m, z1.s
        fmul z4.s, p0/m, z4.s, z8.s
        fmul z5.s, p1/m, z5.s, z8.s
        st1w z4.s, p0, [x8, x10, LSL #2]
        st1w z5.s, p1, [x9, x10, LSL #2]
        add     x10, x10, x4    // C_idx++
        add     w12, w12, #1    // za tile idx++
        add     x11, x11, #1    
        cmp     x11, x6
        blt .smopa_32x32_packed_store_loop1
    .smopa_32x32_packed_store_loop1_end:


    add x8, x2, x4, LSL #6
    add x9, x8, #64
    mov x10, #0
    mov x11, #0
    mov x12, #0     // za_idx

    cmp     x11, x7
    bge     .smopa_32x32_packed_store_loop2_end
    .smopa_32x32_packed_store_loop2:
        mov  z2.s, p0/m, za2h.s[w12, 0]
        mov  z3.s, p1/m, za3h.s[w12, 0]
        scvtf  z6.s, p0/m, z2.s
        scvtf  z7.s, p1/m, z3.s
        fmul z6.s, p0/m, z6.s, z8.s
        fmul z7.s, p1/m, z7.s, z8.s
        st1w z6.s, p0, [x8, x10, LSL #2]
        st1w z7.s, p1, [x9, x10, LSL #2]
        add     x10, x10, x4    // C_idx++
        add     w12, w12, #1    // za tile idx++
        add     x11, x11, #1
        cmp     x11, x7
        blt .smopa_32x32_packed_store_loop2
    .smopa_32x32_packed_store_loop2_end:
    
    ret

// void smopa_32x32_packed_store_fp16(int8_t* A_base, int8_t* B_base, float16_t* C, int K, int ldc, const float* alpha, int max_idx1, int max_idx2, svbool_t pg0);
.global smopa_32x32_packed_store_fp16
.align 4
smopa_32x32_packed_store_fp16:
    ptrue p7.b
    
    mov x8, x0
    add x9, x0, #64
    mov x10, x1
    add x11, x1, #64

    mov x12, #0
    .smopa_32x32_packed_fp16_cal_loop:
        ld1b    {z0.b}, p7/z, [x8]
        ld1b    {z1.b}, p7/z, [x9]
        ld1b    {z2.b}, p7/z, [x10]
        ld1b    {z3.b}, p7/z, [x11]

        smopa za0.s, p7/m, p7/m, z0.b, z2.b 
        smopa za1.s, p7/m, p7/m, z0.b, z3.b 
        smopa za2.s, p7/m, p7/m, z1.b, z2.b 
        smopa za3.s, p7/m, p7/m, z1.b, z3.b

        add     x8, x8, #128
        add     x9, x9, #128
        add     x10, x10, #128
        add     x11, x11, #128

        add     x12, x12, #4

        cmp     x12, x3
        blt .smopa_32x32_packed_fp16_cal_loop

    mov x8, x2
    mov x10, #0
    mov x11, #0
    mov x12, #0     // za_idx

    ld1rw {z8.s}, p7/z, [x5]
    cmp     x11, x6
    bge     .smopa_32x32_packed_fp16_store_loop1_end
    .smopa_32x32_packed_fp16_store_loop1:
        mov  z0.s, p7/m, za0h.s[w12, 0]
        mov  z1.s, p7/m, za1h.s[w12, 0]

        scvtf  z2.s, p7/m, z0.s
        scvtf  z3.s, p7/m, z1.s

        fmul z2.s, p7/m, z2.s, z8.s
        fmul z3.s, p7/m, z3.s, z8.s

        uzp1 z4.s, z2.s, z3.s
        uzp2 z5.s, z2.s, z3.s

        fcvt z6.h, p7/m, z4.s
        fcvtnt z6.h, p7/m, z5.s
        
        st1h z6.h, p0, [x8, x10, LSL #1]
   
        add     x10, x10, x4    // C_idx++     
        add     w12, w12, #1    // za tile idx++
        add     x11, x11, #1    
        cmp     x11, x6
        blt .smopa_32x32_packed_fp16_store_loop1
    .smopa_32x32_packed_fp16_store_loop1_end:


    add x8, x2, x4, LSL #5  // 16*ldc*2
    mov x10, #0
    mov x11, #0
    mov x12, #0     // za_idx

    cmp     x11, x7
    bge     .smopa_32x32_packed_fp16_store_loop2_end
    .smopa_32x32_packed_fp16_store_loop2:
        mov  z0.s, p7/m, za2h.s[w12, 0]
        mov  z1.s, p7/m, za3h.s[w12, 0]

        scvtf  z2.s, p7/m, z0.s
        scvtf  z3.s, p7/m, z1.s
        fmul z2.s, p7/m, z2.s, z8.s
        fmul z3.s, p7/m, z3.s, z8.s

        uzp1 z4.s, z2.s, z3.s
        uzp2 z5.s, z2.s, z3.s
        fcvt z6.h, p7/m, z4.s
        fcvtnt z6.h, p7/m, z5.s

        st1h z6.h, p0, [x8, x10, LSL #1]

        add     x10, x10, x4    // C_idx++
        add     w12, w12, #1    // za tile idx++
        add     x11, x11, #1
        cmp     x11, x7
        blt .smopa_32x32_packed_fp16_store_loop2
    .smopa_32x32_packed_fp16_store_loop2_end:
    
    ret

// void smopa_32x32_packed_store_fp16_bias(int8_t* A_base, int8_t* B_base, float16_t* C, int K, int ldc, const float* alpha, int max_idx1, int max_idx2, float* bias, svbool_t pg0);
.global smopa_32x32_packed_store_fp16_bias
.align 4
smopa_32x32_packed_store_fp16_bias:
    stp    x29, x30, [sp, #-16]!   // SP←SP–16; store FP,LR
    mov    x29, sp
    ldr    x20, [x29, #32]        // x20 ← bias 指针

    ptrue p7.b
    
    mov x8, x0
    add x9, x0, #64
    mov x10, x1
    add x11, x1, #64

    mov x12, #0
    .smopa_32x32_packed_fp16_bias_cal_loop:
        ld1b    {z0.b}, p7/z, [x8]
        ld1b    {z1.b}, p7/z, [x9]
        ld1b    {z2.b}, p7/z, [x10]
        ld1b    {z3.b}, p7/z, [x11]

        smopa za0.s, p7/m, p7/m, z0.b, z2.b 
        smopa za1.s, p7/m, p7/m, z0.b, z3.b 
        smopa za2.s, p7/m, p7/m, z1.b, z2.b 
        smopa za3.s, p7/m, p7/m, z1.b, z3.b

        add     x8, x8, #128
        add     x9, x9, #128
        add     x10, x10, #128
        add     x11, x11, #128

        add     x12, x12, #4

        cmp     x12, x3
        blt .smopa_32x32_packed_fp16_bias_cal_loop

    mov x8, x2
    mov x10, #0
    mov x11, #0
    mov x12, #0     // za_idx

    ld1rw {z8.s}, p7/z, [x5]
    cmp     x11, x6
    bge     .smopa_32x32_packed_fp16_bias_store_loop1_end
    .smopa_32x32_packed_fp16_bias_store_loop1:
        mov  z0.s, p7/m, za0h.s[w12, 0]
        mov  z1.s, p7/m, za1h.s[w12, 0]

        scvtf  z2.s, p7/m, z0.s
        scvtf  z3.s, p7/m, z1.s

        fmul z2.s, p7/m, z2.s, z8.s
        fmul z3.s, p7/m, z3.s, z8.s

        uzp1 z4.s, z2.s, z3.s
        uzp2 z5.s, z2.s, z3.s

        fcvt z6.h, p7/m, z4.s
        fcvtnt z6.h, p7/m, z5.s
        
        st1h z6.h, p0, [x8, x10, LSL #1]
   
        add     x10, x10, x4    // C_idx++     
        add     w12, w12, #1    // za tile idx++
        add     x11, x11, #1    
        cmp     x11, x6
        blt .smopa_32x32_packed_fp16_bias_store_loop1
    .smopa_32x32_packed_fp16_bias_store_loop1_end:


    add x8, x2, x4, LSL #5  // 16*ldc*2
    mov x10, #0
    mov x11, #0
    mov x12, #0     // za_idx

    cmp     x11, x7
    bge     .smopa_32x32_packed_fp16_bias_tore_loop2_end
    .smopa_32x32_packed_fp16_bias_store_loop2:
        mov  z0.s, p7/m, za2h.s[w12, 0]
        mov  z1.s, p7/m, za3h.s[w12, 0]

        scvtf  z2.s, p7/m, z0.s
        scvtf  z3.s, p7/m, z1.s
        fmul z2.s, p7/m, z2.s, z8.s
        fmul z3.s, p7/m, z3.s, z8.s

        uzp1 z4.s, z2.s, z3.s
        uzp2 z5.s, z2.s, z3.s
        fcvt z6.h, p7/m, z4.s
        fcvtnt z6.h, p7/m, z5.s

        st1h z6.h, p0, [x8, x10, LSL #1]

        add     x10, x10, x4    // C_idx++
        add     w12, w12, #1    // za tile idx++
        add     x11, x11, #1
        cmp     x11, x7
        blt .smopa_32x32_packed_fp16_bias_store_loop2
    .smopa_32x32_packed_fp16_bias_tore_loop2_end:
    
    mov    sp, x29
    ldp    x29, x30, [sp], #16
    ret

// void smopa_16x64(int8_t* A_base, int8_t* B_base);
.global smopa_16x64
.align 4
smopa_16x64:
    ptrue p7.b
    mov     x8, x1

    ld1b    {z4.b}, p7/z, [x0]

    ld1b    {z0.b}, p7/z, [x8]
    add     x8, x8, #64          // add lda to A's next row 
    ld1b    {z1.b}, p7/z, [x8]
    add     x8, x8, #64
    ld1b    {z2.b}, p7/z, [x8]
    add     x8, x8, #64
    ld1b    {z3.b}, p7/z, [x8]
    add     x8, x8, #64

    smopa  za0.s, p7/m, p7/m, z4.b, z0.b 
    smopa  za1.s, p7/m, p7/m, z4.b, z1.b
    smopa  za2.s, p7/m, p7/m, z4.b, z2.b
    smopa  za3.s, p7/m, p7/m, z4.b, z3.b  

    ret


.global smopa_32x32
.align 4
smopa_32x32:
    ptrue p7.b
    mov     x8, x0
    mov     x9, x1
    add     x8, x8, #64
    add     x9, x9, #64

    ld1b    {z4.b}, p7/z, [x0]  // a1
    ld1b    {z5.b}, p7/z, [x8]  // a2
    ld1b    {z6.b}, p7/z, [x1]  // b1
    ld1b    {z7.b}, p7/z, [x9]  // b2

    smopa  za0.s, p7/m, p7/m, z4.b, z6.b 
    smopa  za1.s, p7/m, p7/m, z4.b, z7.b

    smopa  za2.s, p7/m, p7/m, z5.b, z6.b
    smopa  za3.s, p7/m, p7/m, z5.b, z7.b  

    ret


.global reset_za_tiles
.align 4
reset_za_tiles:
    zero {za0.s}
    zero {za1.s}
    zero {za2.s}
    zero {za3.s}

    ret

.global save2sp
.align 4
save2sp:
    mov     x1, x0
    ptrue   p0.b

    st1w    {z0.s}, p0, [x1]
    add     x1, x1, #64
    st1w    {z1.s}, p0, [x1]
    add     x1, x1, #64
    st1w    {z2.s}, p0, [x1]
    add     x1, x1, #64
    st1w    {z3.s}, p0, [x1]
    add     x1, x1, #64
    st1w    {z4.s}, p0, [x1]
    add     x1, x1, #64
    st1w    {z5.s}, p0, [x1]
    add     x1, x1, #64
    st1w    {z6.s}, p0, [x1]
    add     x1, x1, #64
    st1w    {z7.s}, p0, [x1]
    add     x1, x1, #64
    st1w    {z8.s}, p0, [x1]
    add     x1, x1, #64
    st1w    {z9.s}, p0, [x1]
    add     x1, x1, #64
    st1w    {z10.s}, p0, [x1]
    add     x1, x1, #64
    st1w    {z11.s}, p0, [x1]
    add     x1, x1, #64
    st1w    {z12.s}, p0, [x1]
    add     x1, x1, #64
    st1w    {z13.s}, p0, [x1]
    add     x1, x1, #64
    st1w    {z14.s}, p0, [x1]
    add     x1, x1, #64
    st1w    {z15.s}, p0, [x1]
    add     x1, x1, #64
    st1w    {z16.s}, p0, [x1]
    add     x1, x1, #64
    st1w    {z17.s}, p0, [x1]
    add     x1, x1, #64
    st1w    {z18.s}, p0, [x1]
    add     x1, x1, #64
    st1w    {z19.s}, p0, [x1]
    add     x1, x1, #64
    st1w    {z20.s}, p0, [x1]
    add     x1, x1, #64
    st1w    {z21.s}, p0, [x1]
    add     x1, x1, #64
    st1w    {z22.s}, p0, [x1]
    add     x1, x1, #64
    st1w    {z23.s}, p0, [x1]
    add     x1, x1, #64
    st1w    {z24.s}, p0, [x1]
    add     x1, x1, #64
    st1w    {z25.s}, p0, [x1]
    add     x1, x1, #64
    st1w    {z26.s}, p0, [x1]
    add     x1, x1, #64
    st1w    {z27.s}, p0, [x1]
    add     x1, x1, #64
    st1w    {z28.s}, p0, [x1]
    add     x1, x1, #64
    st1w    {z29.s}, p0, [x1]
    add     x1, x1, #64
    st1w    {z30.s}, p0, [x1]
    add     x1, x1, #64
    st1w    {z31.s}, p0, [x1]

    ret

.global restoresp
.align 4
restoresp:
    mov     x1, x0
    ptrue   p0.b

    ld1w    {z0.s}, p0/z, [x1]
    add     x1, x1, #64
    ld1w    {z1.s}, p0/z, [x1]
    add     x1, x1, #64
    ld1w    {z2.s}, p0/z, [x1]
    add     x1, x1, #64
    ld1w    {z3.s}, p0/z, [x1]
    add     x1, x1, #64
    ld1w    {z4.s}, p0/z, [x1]
    add     x1, x1, #64
    ld1w    {z5.s}, p0/z, [x1]
    add     x1, x1, #64
    ld1w    {z6.s}, p0/z, [x1]
    add     x1, x1, #64
    ld1w    {z7.s}, p0/z, [x1]
    add     x1, x1, #64
    ld1w    {z8.s}, p0/z, [x1]
    add     x1, x1, #64
    ld1w    {z9.s}, p0/z, [x1]
    add     x1, x1, #64
    ld1w    {z10.s}, p0/z, [x1]
    add     x1, x1, #64
    ld1w    {z11.s}, p0/z, [x1]
    add     x1, x1, #64
    ld1w    {z12.s}, p0/z, [x1]
    add     x1, x1, #64
    ld1w    {z13.s}, p0/z, [x1]
    add     x1, x1, #64
    ld1w    {z14.s}, p0/z, [x1]
    add     x1, x1, #64
    ld1w    {z15.s}, p0/z, [x1]
    add     x1, x1, #64
    ld1w    {z16.s}, p0/z, [x1]
    add     x1, x1, #64
    ld1w    {z17.s}, p0/z, [x1]
    add     x1, x1, #64
    ld1w    {z18.s}, p0/z, [x1]
    add     x1, x1, #64
    ld1w    {z19.s}, p0/z, [x1]
    add     x1, x1, #64
    ld1w    {z20.s}, p0/z, [x1]
    add     x1, x1, #64
    ld1w    {z21.s}, p0/z, [x1]
    add     x1, x1, #64
    ld1w    {z22.s}, p0/z, [x1]
    add     x1, x1, #64
    ld1w    {z23.s}, p0/z, [x1]
    add     x1, x1, #64
    ld1w    {z24.s}, p0/z, [x1]
    add     x1, x1, #64
    ld1w    {z25.s}, p0/z, [x1]
    add     x1, x1, #64
    ld1w    {z26.s}, p0/z, [x1]
    add     x1, x1, #64
    ld1w    {z27.s}, p0/z, [x1]
    add     x1, x1, #64
    ld1w    {z28.s}, p0/z, [x1]
    add     x1, x1, #64
    ld1w    {z29.s}, p0/z, [x1]
    add     x1, x1, #64
    ld1w    {z30.s}, p0/z, [x1]
    add     x1, x1, #64
    ld1w    {z31.s}, p0/z, [x1]

    ret


