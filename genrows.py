"""Writes rowkernels.inc: whole-row AVX2 dot products for Q4_K and Q6_K."""
STRIDE = 352          # SizeOf(TActChunk)
SAVE = 224            # 64 bytes of scratch + xmm6..xmm15

def const(reg, value):
    return [f"mov eax, ${value:08X}", f"vmovd xmm{reg}, eax", f"vpbroadcastd ymm{reg}, xmm{reg}"]

def prologue():
    a = ["{$IFDEF WIN64}", "mov r10, rcx", "mov r11, rdx", "mov rdx, r8", "mov r8, r9",
         "{$ELSE}", "mov r10, rdi", "mov r11, rsi", "mov r8, rcx", "{$ENDIF}",
         f"sub rsp, {SAVE}"]
    a += [f"vmovdqu [rsp + {64 + 16*i}], xmm{6+i}" for i in range(10)]   # callee saved on Win64
    a += ["vpxor xmm0, xmm0, xmm0", "vpxor xmm10, xmm10, xmm10", "vpxor xmm13, xmm13, xmm13",
          "vpcmpeqw ymm14, ymm14, ymm14", "vpsrlw ymm14, ymm14, 15"]
    return a

def epilogue():
    a = ["vaddps ymm0, ymm0, ymm10", "vaddps ymm0, ymm0, ymm13", "vextractf128 xmm1, ymm0, 1",
         "vaddps xmm0, xmm0, xmm1", "vhaddps xmm0, xmm0, xmm0", "vhaddps xmm0, xmm0, xmm0",
         "vmovss dword ptr [r8], xmm0"]
    a += [f"vmovdqu xmm{6+i}, [rsp + {64 + 16*i}]" for i in range(10)]
    a += [f"add rsp, {SAVE}", "vzeroupper"]
    return a

def dot(src, offset, acc, mult):   # src: ymm of unsigned bytes
    return [f"vpmaddubsw {src}, {src}, [r11 + {offset}]", f"vpmaddwd {src}, {src}, ymm14",
            f"vcvtdq2ps {src}, {src}", f"vfmadd231ps {acc}, {src}, {mult}"]

def q4k(five=False):
    a = prologue() + const(15, 0x0F0F0F0F) + const(12, 0x3F3F3F3F) + const(11, 0x30303030)
    a += ["@next:",
          "vmovd xmm1, dword ptr [r10]", "db $C4, $E2, $79, $13, $C9   // vcvtph2ps xmm1, xmm1",
          "vbroadcastss ymm2, xmm1", "vpshufd xmm3, xmm1, $55", "vbroadcastss ymm3, xmm3",
          "vmovd xmm4, dword ptr [r10 + 4]", "vmovd xmm5, dword ptr [r10 + 8]", "vmovd xmm6, dword ptr [r10 + 12]",
          # 6-bit sub-block scales
          "vpand xmm7, xmm4, xmm12", "vpsrld xmm8, xmm4, 2", "vpand xmm8, xmm8, xmm11",
          "vpand xmm9, xmm6, xmm15", "vpor xmm8, xmm8, xmm9", "vpunpckldq xmm7, xmm7, xmm8",
          "vpmovzxbd ymm7, xmm7", "vcvtdq2ps ymm7, ymm7", "vmulps ymm7, ymm7, ymm2",
          "vmulps ymm7, ymm7, [r11 + 256]", "vmovups [rsp], ymm7",
          # 6-bit sub-block minima
          "vpand xmm7, xmm5, xmm12", "vpsrld xmm8, xmm5, 2", "vpand xmm8, xmm8, xmm11",
          "vpsrld xmm9, xmm6, 4", "vpand xmm9, xmm9, xmm15", "vpor xmm8, xmm8, xmm9",
          "vpunpckldq xmm7, xmm7, xmm8", "vpmovzxbd ymm7, xmm7", "vcvtdq2ps ymm7, ymm7", "vmulps ymm7, ymm7, ymm3",
          "vmovups ymm9, [r11 + 288]", "vhaddps ymm9, ymm9, [r11 + 320]", "vpermpd ymm9, ymm9, $D8",
          "vfnmadd231ps ymm13, ymm9, ymm7"]
    if five:
        a += const(8,0x10101010) + ["vmovdqu ymm6, [r10 + 16]"]
    for j in range(4):
        acc = "ymm0" if j % 2 == 0 else "ymm10"
        a += [f"vmovdqu ymm1, [r10 + {(48 if five else 16) + 32*j}]", "vpsrlw ymm2, ymm1, 4",
              "vpand ymm1, ymm1, ymm15", "vpand ymm2, ymm2, ymm15",
              f"vbroadcastss ymm3, dword ptr [rsp + {8*j}]", f"vbroadcastss ymm4, dword ptr [rsp + {8*j+4}]"]
        if five:
            for lane in range(2):
                shift=4-2*j-lane
                op="vpsllw" if shift>=0 else "vpsrlw"
                a += [f"{op} ymm7, ymm6, {abs(shift)}","vpand ymm7, ymm7, ymm8",
                      f"vpor ymm{1+lane}, ymm{1+lane}, ymm7"]
        a += dot("ymm1", 64*j, acc, "ymm3") + dot("ymm2", 64*j + 32, acc, "ymm4")
    a += ["prefetcht0 [r10 + 1152]", "prefetcht0 [r10 + 1216]", "prefetcht0 [r10 + 1280]", "add r10, 176" if five else "add r10, 144", f"add r11, {STRIDE}", "dec rdx", "jnz @next"]
    return a + epilogue()

def q6k():
    a = prologue() + const(15, 0x0F0F0F0F) + const(11, 0x30303030) + const(12, 0x42000000)   # 32.0
    a += ["@next:",
          "vpbroadcastw xmm2, word ptr [r10 + 208]", "db $C4, $E2, $79, $13, $D2   // vcvtph2ps xmm2, xmm2",
          "vbroadcastss ymm2, xmm2",
          "vmovdqu xmm3, [r10 + 192]", "vpsrldq xmm4, xmm3, 8",
          "vpmovsxbd ymm3, xmm3", "vpmovsxbd ymm4, xmm4",
          "vcvtdq2ps ymm3, ymm3", "vcvtdq2ps ymm4, ymm4", "vmulps ymm3, ymm3, ymm2", "vmulps ymm4, ymm4, ymm2",
          "vmovups [rsp], ymm3", "vmovups [rsp + 32], ymm4",
          "vmulps ymm3, ymm3, ymm12", "vmulps ymm4, ymm4, ymm12",
          "vfnmadd231ps ymm13, ymm3, [r11 + 288]", "vfnmadd231ps ymm13, ymm4, [r11 + 320]"]
    for n in range(2):
        a += [f"vmovdqu ymm1, [r10 + {64*n}]", f"vmovdqu ymm5, [r10 + {64*n+32}]", f"vmovdqu ymm6, [r10 + {128+32*n}]"]
        parts = [("ymm1", False, "vpslld ymm9, ymm6, 4"), ("ymm5", False, "vpslld ymm9, ymm6, 2"),
                 ("ymm1", True, "vmovdqa ymm9, ymm6"), ("ymm5", True, "vpsrld ymm9, ymm6, 2")]
        for g, (ql, high, shift) in enumerate(parts):
            k = 4*n + g
            a += ([f"vpsrld ymm7, {ql}, 4", "vpand ymm7, ymm7, ymm15"] if high else [f"vpand ymm7, {ql}, ymm15"])
            a += [shift, "vpand ymm9, ymm9, ymm11", "vpor ymm7, ymm7, ymm9",
                  f"vbroadcastss xmm3, dword ptr [rsp + {8*k}]", f"vbroadcastss xmm4, dword ptr [rsp + {8*k+4}]",
                  "vinsertf128 ymm3, ymm3, xmm4, 1", f"vbroadcastss ymm4, dword ptr [r11 + {256+4*k}]",
                  "vmulps ymm3, ymm3, ymm4"]
            a += dot("ymm7", 32*k, "ymm0" if g % 2 == 0 else "ymm10", "ymm3")
    a += ["prefetcht0 [r10 + 1680]", "prefetcht0 [r10 + 1744]", "prefetcht0 [r10 + 1808]", "prefetcht0 [r10 + 1872]", "add r10, 210", f"add r11, {STRIDE}", "dec rdx", "jnz @next"]
    return a + epilogue()


def small_prologue():
    return ["{$IFDEF WIN64}", "mov r10, rcx", "mov r11, rdx", "mov rdx, r8", "mov rcx, r9",
            "{$ELSE}", "mov r10, rdi", "mov r11, rsi", "{$ENDIF}",
            "sub rsp, 40", "vmovdqu [rsp], xmm6", "vmovdqu [rsp + 16], xmm7",
            "vpxor xmm0, xmm0, xmm0", "vpxor xmm6, xmm6, xmm6",
            "vpcmpeqw ymm5, ymm5, ymm5", "vpsrlw ymm5, ymm5, 15", "xor r9, r9"]

def small_epilogue():
    return ["vaddps ymm0, ymm0, ymm6", "vextractf128 xmm1, ymm0, 1", "vaddps xmm0, xmm0, xmm1",
            "vhaddps xmm0, xmm0, xmm0", "vhaddps xmm0, xmm0, xmm0", "vmovss dword ptr [rcx], xmm0",
            "vmovdqu xmm6, [rsp]", "vmovdqu xmm7, [rsp + 16]", "add rsp, 40", "vzeroupper"]

def advance(size):
    return [f"add r10, {size}", "add r9, 32", "cmp r9, 256", "jne @skip", "xor r9, r9", f"add r11, {STRIDE}", "@skip:",
            "dec rdx", "jnz @next"]

def q8_0():
    # four groups per iteration with independent accumulators (the FMA chain is the bottleneck otherwise)
    a = ["{$IFDEF WIN64}", "mov r10, rcx", "mov r11, rdx", "mov rdx, r8", "mov rcx, r9",
         "{$ELSE}", "mov r10, rdi", "mov r11, rsi", "{$ENDIF}",
         "sub rsp, 72"] + [f"vmovdqu [rsp + {16*i}], xmm{6+i}" for i in range(4)] + [
         "vpxor xmm0, xmm0, xmm0", "vpxor xmm6, xmm6, xmm6", "vpxor xmm7, xmm7, xmm7", "vpxor xmm8, xmm8, xmm8",
         "vpcmpeqw ymm5, ymm5, ymm5", "vpsrlw ymm5, ymm5, 15", "xor r9, r9",
         "cmp rdx, 4", "jb @tail", "@main:"]
    accs = ["ymm0", "ymm6", "ymm7", "ymm8"]
    for u in range(4):
        acc = accs[u]
        a += [f"prefetcht0 [r10 + {1024 + 34*u}]" if u % 2 == 0 else "nop",
              f"vpbroadcastw xmm2, word ptr [r10 + {34*u}]", "db $C4, $E2, $79, $13, $D2   // vcvtph2ps xmm2, xmm2",
              "vbroadcastss ymm2, xmm2", "mov rax, r9", "shr rax, 3",
              f"vbroadcastss ymm3, dword ptr [r11 + rax + {256 + 4*u}]", "vmulps ymm2, ymm2, ymm3",
              f"vmovdqu ymm1, [r10 + {34*u + 2}]", f"vmovdqu ymm4, [r11 + r9 + {32*u}]",
              "vpsignb ymm4, ymm4, ymm1", "vpabsb ymm1, ymm1",
              "vpmaddubsw ymm1, ymm1, ymm4", "vpmaddwd ymm1, ymm1, ymm5", "vcvtdq2ps ymm1, ymm1",
              f"vfmadd231ps {acc}, ymm1, ymm2"]
    a += ["add r10, 136", "add r9, 128", "cmp r9, 256", "jne @skip4", "xor r9, r9", f"add r11, {STRIDE}", "@skip4:",
          "sub rdx, 4", "cmp rdx, 4", "jae @main",
          "@tail:", "test rdx, rdx", "jz @done", "@next:",
          "vpbroadcastw xmm2, word ptr [r10]", "db $C4, $E2, $79, $13, $D2   // vcvtph2ps xmm2, xmm2",
          "vbroadcastss ymm2, xmm2", "mov rax, r9", "shr rax, 3", "vbroadcastss ymm3, dword ptr [r11 + rax + 256]",
          "vmulps ymm2, ymm2, ymm3",
          "vmovdqu ymm1, [r10 + 2]", "vmovdqu ymm4, [r11 + r9]", "vpsignb ymm4, ymm4, ymm1", "vpabsb ymm1, ymm1",
          "vpmaddubsw ymm1, ymm1, ymm4", "vpmaddwd ymm1, ymm1, ymm5", "vcvtdq2ps ymm1, ymm1",
          "vfmadd231ps ymm0, ymm1, ymm2"] + advance(34) + [
          "@done:", "vaddps ymm0, ymm0, ymm6", "vaddps ymm7, ymm7, ymm8", "vaddps ymm0, ymm0, ymm7",
          "vextractf128 xmm1, ymm0, 1", "vaddps xmm0, xmm0, xmm1",
          "vhaddps xmm0, xmm0, xmm0", "vhaddps xmm0, xmm0, xmm0", "vmovss dword ptr [rcx], xmm0"] + [
          f"vmovdqu xmm{6+i}, [rsp + {16*i}]" for i in range(4)] + ["add rsp, 72", "vzeroupper"]
    return a

def q4_0():
    a = small_prologue() + const(7, 0x0F0F0F0F) + ["@next:", "prefetcht0 [r10 + 576]", "prefetcht0 [r10 + 640]",
        "vpbroadcastw xmm2, word ptr [r10]", "db $C4, $E2, $79, $13, $D2   // vcvtph2ps xmm2, xmm2",
        "mov rax, r9", "shr rax, 2", "vmovss xmm3, dword ptr [r11 + rax + 288]", "vaddss xmm3, xmm3, dword ptr [r11 + rax + 292]",
        "vmulss xmm3, xmm3, xmm2",                       # d * (bsum pair)
        "vmovd eax, xmm3", "vbroadcastss xmm3, xmm3",    # keep bias term in xmm3
        "vbroadcastss ymm2, xmm2", "mov rax, r9", "shr rax, 3", "vbroadcastss ymm4, dword ptr [r11 + rax + 256]",
        "vmulps ymm2, ymm2, ymm4",
        "vmovdqu xmm1, [r10 + 2]", "vpsrlw xmm4, xmm1, 4", "vinserti128 ymm1, ymm1, xmm4, 1", "vpand ymm1, ymm1, ymm7",
        "vpmaddubsw ymm1, ymm1, [r11 + r9]", "vpmaddwd ymm1, ymm1, ymm5", "vcvtdq2ps ymm1, ymm1",
        "vfmadd231ps ymm0, ymm1, ymm2"]
    # bias: acc6 -= 8 * d * (bsum[2g] + bsum[2g+1])
    a += const(4, 0x41000000)[:0]
    a += ["mov eax, $41000000", "vmovd xmm4, eax", "vfnmadd231ps xmm6, xmm3, xmm4"]
    return a + advance(18) + small_epilogue()

def iq4xs():
    # Decode signed lookup-table values and the eight 6-bit scales in registers.
    a=prologue()+const(15,0x0f0f0f0f)+const(12,15)+const(11,48)+const(9,32)
    for i in range(8):
        a += [f"mov dword ptr [rsp + {4*i}], {4*i}",f"mov dword ptr [rsp + {32+4*i}], {2*i}"]
    a += ["vmovdqu ymm7, [rsp]", "vmovdqu ymm8, [rsp + 32]"]
    lut=[-127,-104,-83,-65,-49,-35,-22,-10,1,13,25,38,53,69,89,113]
    for i in range(4):
        word=int.from_bytes(bytes(x&255 for x in lut[i*4:i*4+4]),'little')
        a += [f"mov dword ptr [rsp + {4*i}], ${word:08X}"]
    a += ["vbroadcasti128 ymm6, [rsp]", "@next:", "prefetcht0 [r10 + 1088]",
          "prefetcht0 [r10 + 1152]", "vpbroadcastd ymm1, dword ptr [r10 + 4]",
          "vpbroadcastw ymm2, word ptr [r10 + 2]", "vpsrlvd ymm1, ymm1, ymm7",
          "vpsrlvd ymm2, ymm2, ymm8", "vpslld ymm2, ymm2, 4",
          "vpand ymm1, ymm1, ymm12", "vpand ymm2, ymm2, ymm11",
          "vpor ymm1, ymm1, ymm2", "vpsubd ymm1, ymm1, ymm9","vcvtdq2ps ymm1, ymm1",
          "vpbroadcastw xmm2, word ptr [r10]", "db $C4,$E2,$79,$13,$D2",
          "vbroadcastss ymm2, xmm2", "vmulps ymm1, ymm1, ymm2",
          "vmulps ymm1, ymm1, [r11 + 256]", "vmovups [rsp], ymm1"]
    for j in range(8):
        a += [f"vmovdqu xmm1, [r10 + {8+16*j}]", "vpsrlw xmm2, xmm1, 4",
              "vinserti128 ymm1, ymm1, xmm2, 1", "vpand ymm1, ymm1, ymm15",
              "vpshufb ymm1, ymm6, ymm1", f"vmovdqu ymm2, [r11 + {32*j}]",
              "vpsignb ymm2, ymm2, ymm1","vpabsb ymm1, ymm1",
              "vpmaddubsw ymm1, ymm1, ymm2","vpmaddwd ymm1, ymm1, ymm14",
              "vcvtdq2ps ymm1, ymm1",f"vbroadcastss ymm3, dword ptr [rsp + {4*j}]",
              f"vfmadd231ps ymm{10 if j%2 else 0}, ymm1, ymm3"]
    return a+["add r10, 136",f"add r11, {STRIDE}", "dec rdx","jnz @next"]+epilogue()

out = ["{ Generated by genrows.py. acc^ := row . activations, one 256-weight block per activation chunk. }"]
for name, body in (("RowQ4_K", q4k()), ("RowQ5_K", q4k(True)), ("RowIQ4_XS", iq4xs()), ("RowQ6_K", q6k()), ("RowQ8_0", q8_0()), ("RowQ4_0", q4_0())):
    pn = "groups" if name in ("RowQ8_0","RowQ4_0") else "blocks"
    out += [f"procedure {name}(src, act: Pointer; {pn}: NativeInt; res: PSingle); assembler; nostackframe;", "asm"]
    out += [l if l.startswith("{") or l.startswith("@") else "  " + l for l in body]
    out += ["end;", ""]
open("rowkernels.inc", "w").write("\n".join(out))
