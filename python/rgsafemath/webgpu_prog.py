"""Bytecode for the WebGPU soft-float interpreter.

The Chrome device dropped when dot2 and erfcx were inlined into one pipeline.
These programs keep one call site per arithmetic operation. Branches and the
dot2 tail are jumps, so the pipeline is not unrolled.
"""

from __future__ import annotations

import struct

HALT, LOAD, ADD, SUB, MUL, DIV, FMA, NEG, COPY = range(9)
JMP, JGT, JGE, JNAN, JINF, JZ, I32, LDX, SCALE = range(9, 18)
SHR, ANDI, POW2 = range(18, 21)


def f64_bits(value: float) -> int:
    return struct.unpack("<Q", struct.pack("<d", float(value)))[0]


class Asm:
    def __init__(self) -> None:
        self.ins: list[list[int | str]] = []
        self.data: list[int] = []
        self.pool: dict[int, int] = {}
        self.labels: dict[str, int] = {}
        self.free: list[int] = []
        self.nreg = 16
        self.maxreg = 16
        self.reserved = set(range(16))

    def fresh(self) -> int:
        while self.free:
            reg = self.free.pop()
            if reg not in self.reserved and reg >= 16:
                return reg
        while self.nreg in self.reserved or self.nreg < 16:
            self.nreg += 1
        reg = self.nreg
        self.nreg += 1
        self.maxreg = max(self.maxreg, reg + 1)
        if self.maxreg > 256:
            raise RuntimeError("soft-float program needs more than 256 registers")
        return reg

    def kill(self, *regs: int) -> None:
        seen: set[int] = set()
        for reg in regs:
            if reg in seen or reg in self.reserved or reg in self.free:
                continue
            seen.add(reg)
            self.free.append(reg)

    def emit(self, op: int, rd: int = 0, ra: int = 0, rb: int = 0, rc: int = 0, imm: int | str = 0) -> None:
        self.ins.append([op, rd, ra, rb, rc, imm])

    def const(self, bits: int) -> int:
        if bits not in self.pool:
            self.pool[bits] = len(self.data)
            self.data.append(bits)
        reg = self.fresh()
        self.emit(LOAD, reg, 0, 0, 0, self.pool[bits])
        return reg

    def number(self, value: float) -> int:
        return self.const(f64_bits(value))

    def i32(self, value: int) -> int:
        if not -8388608 <= value < 8388608:
            raise ValueError(value)
        imm = value if value >= 0 else value + 16777216
        reg = self.fresh()
        self.emit(I32, reg, 0, 0, 0, imm)
        return reg

    def add(self, left: int, right: int) -> int:
        reg = self.fresh()
        self.emit(ADD, reg, left, right)
        self.kill(left, right)
        return reg

    def sub(self, left: int, right: int) -> int:
        reg = self.fresh()
        self.emit(SUB, reg, left, right)
        self.kill(left, right)
        return reg

    def mul(self, left: int, right: int) -> int:
        reg = self.fresh()
        self.emit(MUL, reg, left, right)
        self.kill(left, right)
        return reg

    def div(self, left: int, right: int) -> int:
        reg = self.fresh()
        self.emit(DIV, reg, left, right)
        self.kill(left, right)
        return reg

    def fma(self, left: int, mid: int, right: int) -> int:
        reg = self.fresh()
        self.emit(FMA, reg, left, mid, 0, 0)
        self.ins[-1][4] = right
        self.kill(left, mid, right)
        return reg

    def neg(self, reg: int) -> int:
        out = self.fresh()
        self.emit(NEG, out, reg)
        self.kill(reg)
        return out

    def copy(self, reg: int) -> int:
        out = self.fresh()
        self.emit(COPY, out, reg)
        return out

    def ldx(self, index: int) -> int:
        reg = self.fresh()
        self.emit(LDX, reg, index)
        self.kill(index)
        return reg

    def scale(self, hi: int, lo: int, exponent: int) -> int:
        reg = self.fresh()
        self.emit(SCALE, reg, hi, lo, exponent, 0)
        self.kill(hi, lo, exponent)
        return reg

    def shr(self, reg: int, amount: int) -> int:
        out = self.fresh()
        self.emit(SHR, out, reg, 0, 0, amount)
        return out

    def band(self, reg: int, mask: int) -> int:
        out = self.fresh()
        self.emit(ANDI, out, reg, 0, 0, mask)
        return out

    def pow2(self, reg: int) -> int:
        out = self.fresh()
        self.emit(POW2, out, reg)
        self.kill(reg)
        return out

    def label(self, name: str) -> None:
        self.labels[name] = len(self.ins)

    def jmp(self, name: str) -> None:
        self.emit(JMP, 0, 0, 0, 0, name)

    def jgt(self, left: int, right: int, name: str) -> None:
        self.emit(JGT, 0, left, right, 0, name)

    def jge(self, left: int, right: int, name: str) -> None:
        self.emit(JGE, 0, left, right, 0, name)

    def jnan(self, reg: int, name: str) -> None:
        self.emit(JNAN, 0, reg, 0, 0, name)

    def jinf(self, reg: int, name: str) -> None:
        self.emit(JINF, 0, reg, 0, 0, name)

    def jz(self, reg: int, name: str) -> None:
        self.emit(JZ, 0, reg, 0, 0, name)

    def move(self, dest: int, src: int) -> None:
        self.emit(COPY, dest, src)
        self.kill(src)

    def two_sum(self, left: int, right: int) -> tuple[int, int]:
        total = self.add(self.copy(left), self.copy(right))
        z = self.sub(self.copy(total), self.copy(left))
        err = self.add(
            self.sub(self.copy(left), self.sub(self.copy(total), self.copy(z))),
            self.sub(self.copy(right), self.copy(z)),
        )
        self.kill(left, right, z)
        return total, err

    def fast_two_sum(self, left: int, right: int) -> tuple[int, int]:
        total = self.add(self.copy(left), self.copy(right))
        err = self.sub(right, self.sub(self.copy(total), left))
        return total, err

    def two_prod(self, left: int, right: int) -> tuple[int, int]:
        prod = self.mul(self.copy(left), self.copy(right))
        err = self.fma(left, right, self.neg(self.copy(prod)))
        return prod, err

    def dd_add(self, ah: int, al: int, bh: int, bl: int) -> tuple[int, int]:
        total, err = self.two_sum(ah, bh)
        return self.fast_two_sum(total, self.add(err, self.add(al, bl)))

    def dd_mul(self, ah: int, al: int, bh: int, bl: int) -> tuple[int, int]:
        prod, err = self.two_prod(self.copy(ah), self.copy(bh))
        inner = self.fma(ah, bl, self.mul(al, bh))
        return self.fast_two_sum(prod, self.add(err, inner))

    def dd_div(self, ah: int, al: int, bh: int, bl: int) -> tuple[int, int]:
        q1 = self.div(self.copy(ah), self.copy(bh))
        p_hi, p_lo = self.two_prod(self.copy(q1), self.copy(bh))
        r_hi, r_lo = self.two_sum(self.copy(ah), self.neg(self.copy(p_hi)))
        mixed = self.sub(self.add(self.sub(r_lo, p_lo), al), self.mul(self.copy(q1), bl))
        remainder = self.add(r_hi, mixed)
        q2 = self.div(remainder, bh)
        self.kill(ah, p_hi)
        return self.fast_two_sum(q1, q2)

    def finish(self, result: int) -> list[int]:
        self.move(0, result)
        self.emit(HALT, 0)
        for item in self.ins:
            if isinstance(item[5], str):
                item[5] = self.labels[item[5]]
        words = [len(self.ins), 0]
        for op, rd, ra, rb, rc, imm in self.ins:
            words.append((int(op) & 255) | ((int(rd) & 255) << 8) | ((int(ra) & 255) << 16) | ((int(rb) & 255) << 24))
            words.append((int(rc) & 255) | ((int(imm) & 0xFFFFFF) << 8))
        words[1] = len(words)
        for bits in self.data:
            words.append(bits & 0xFFFFFFFF)
            words.append((bits >> 32) & 0xFFFFFFFF)
        if len(words) % 2:
            words.append(0)
        return words


def _add_prod(asm: Asm, acc_s: int, acc_c: int, xreg: int, yreg: int) -> None:
    high, rest = asm.two_prod(xreg, yreg)
    total, quot = asm.two_sum(asm.copy(acc_s), high)
    comp = asm.add(asm.copy(acc_c), asm.add(quot, rest))
    asm.move(acc_s, total)
    asm.move(acc_c, comp)


def _merge(asm: Asm, s: int, c: int, os: int, oc: int) -> tuple[int, int]:
    total, err = asm.two_sum(s, os)
    return total, asm.add(c, asm.add(err, oc))


def _zero(asm: Asm, reg: int) -> None:
    asm.emit(I32, reg, 0, 0, 0, 0)


def _reduce4(asm: Asm, ps: list[int], pc: list[int]) -> tuple[int, int]:
    a0s, a0c = _merge(asm, asm.copy(ps[0]), asm.copy(pc[0]), asm.copy(ps[2]), asm.copy(pc[2]))
    a1s, a1c = _merge(asm, asm.copy(ps[1]), asm.copy(pc[1]), asm.copy(ps[3]), asm.copy(pc[3]))
    return _merge(asm, a0s, a0c, a1s, a1c)


def _reduce8(asm: Asm, ps: list[int], pc: list[int]) -> tuple[int, int]:
    folded = [
        _merge(asm, asm.copy(ps[k]), asm.copy(pc[k]), asm.copy(ps[k + 4]), asm.copy(pc[k + 4]))
        for k in range(4)
    ]
    return _reduce4(asm, [item[0] for item in folded], [item[1] for item in folded])


def _reduce16(asm: Asm, ps: list[int], pc: list[int]) -> tuple[int, int]:
    folded = [
        _merge(asm, asm.copy(ps[k]), asm.copy(pc[k]), asm.copy(ps[k + 8]), asm.copy(pc[k + 8]))
        for k in range(8)
    ]
    return _reduce8(asm, [item[0] for item in folded], [item[1] for item in folded])


def _store_acc(asm: Asm, dest_s: int, dest_c: int, src: tuple[int, int]) -> None:
    asm.move(dest_s, src[0])
    asm.move(dest_c, src[1])


def program_dot2(xs: list[float], ys: list[float]) -> list[int]:
    """One interpreter program. Data is x then y."""
    if len(xs) != len(ys):
        raise ValueError("dot2: slice lengths differ")
    asm = Asm()
    for reg in range(16, 48):
        asm.reserved.add(reg)
    n = len(xs)
    for value in list(xs) + list(ys):
        asm.data.append(f64_bits(value))
    acc_s, acc_c, idx, nreg = 1, 2, 3, 4
    _zero(asm, acc_s)
    _zero(asm, acc_c)
    _zero(asm, idx)
    asm.emit(I32, nreg, 0, 0, 0, n)
    eight = asm.i32(8)
    sixteen = asm.i32(16)
    asm.jge(nreg, eight, "at_least_8")
    asm.jmp("seq")
    asm.label("at_least_8")
    asm.jge(nreg, sixteen, "fill16")
    asm.jmp("fill8")

    asm.label("seq")
    asm.label("seq_loop")
    asm.jge(idx, nreg, "done")
    _add_prod(
        asm,
        acc_s,
        acc_c,
        asm.ldx(asm.copy(idx)),
        asm.ldx(asm.add(asm.copy(idx), asm.i32(n))),
    )
    asm.move(idx, asm.add(asm.copy(idx), asm.i32(1)))
    asm.jmp("seq_loop")

    lane_s = list(range(16, 32))
    lane_c = list(range(32, 48))
    asm.label("fill8")
    for k in range(8):
        _zero(asm, lane_s[k])
        _zero(asm, lane_c[k])
        _add_prod(asm, lane_s[k], lane_c[k], asm.ldx(asm.i32(k)), asm.ldx(asm.i32(n + k)))
    _store_acc(asm, acc_s, acc_c, _reduce8(asm, lane_s[:8], lane_c[:8]))
    asm.emit(I32, idx, 0, 0, 0, 8)
    asm.jmp("tail")

    asm.label("fill16")
    for k in range(16):
        _zero(asm, lane_s[k])
        _zero(asm, lane_c[k])
        _add_prod(asm, lane_s[k], lane_c[k], asm.ldx(asm.i32(k)), asm.ldx(asm.i32(n + k)))
    asm.emit(I32, idx, 0, 0, 0, 16)
    asm.label("block16")
    asm.jge(nreg, asm.add(asm.copy(idx), asm.i32(16)), "do16")
    asm.jmp("after16")
    asm.label("do16")
    for k in range(16):
        _add_prod(
            asm,
            lane_s[k],
            lane_c[k],
            asm.ldx(asm.add(asm.copy(idx), asm.i32(k))),
            asm.ldx(asm.add(asm.add(asm.copy(idx), asm.i32(k)), asm.i32(n))),
        )
    asm.move(idx, asm.add(asm.copy(idx), asm.i32(16)))
    asm.jmp("block16")
    asm.label("after16")
    asm.jge(nreg, asm.add(asm.copy(idx), asm.i32(8)), "do8")
    asm.jmp("reduce16")
    asm.label("do8")
    for k in range(8):
        _add_prod(
            asm,
            lane_s[k],
            lane_c[k],
            asm.ldx(asm.add(asm.copy(idx), asm.i32(k))),
            asm.ldx(asm.add(asm.add(asm.copy(idx), asm.i32(k)), asm.i32(n))),
        )
    asm.move(idx, asm.add(asm.copy(idx), asm.i32(8)))
    asm.label("reduce16")
    _store_acc(asm, acc_s, acc_c, _reduce16(asm, lane_s, lane_c))
    asm.jmp("tail")

    asm.label("tail")
    asm.label("tail_loop")
    asm.jge(idx, nreg, "done")
    _add_prod(
        asm,
        acc_s,
        acc_c,
        asm.ldx(asm.copy(idx)),
        asm.ldx(asm.add(asm.copy(idx), asm.i32(n))),
    )
    asm.move(idx, asm.add(asm.copy(idx), asm.i32(1)))
    asm.jmp("tail_loop")

    asm.label("done")
    asm.kill(eight, sixteen)
    return asm.finish(asm.add(asm.copy(acc_s), asm.copy(acc_c)))


def _is_nan(bits: int) -> bool:
    hi = (bits >> 32) & 0xFFFFFFFF
    lo = bits & 0xFFFFFFFF
    return (hi & 0x7FF00000) == 0x7FF00000 and ((hi & 0xFFFFF) != 0 or lo != 0)


def _is_inf(bits: int) -> bool:
    hi = (bits >> 32) & 0xFFFFFFFF
    lo = bits & 0xFFFFFFFF
    return (hi & 0x7FFFFFFF) == 0x7FF00000 and lo == 0


def _is_zero(bits: int) -> bool:
    return (bits & 0x7FFFFFFFFFFFFFFF) == 0


def _f64_lt(left: int, right: int) -> bool:
    left_sign = (left >> 63) & 1
    right_sign = (right >> 63) & 1
    if left_sign != right_sign:
        if _is_zero(left) and _is_zero(right):
            return False
        return left_sign == 1
    if left_sign == 0:
        return left < right
    return right < left


def _f64_to_i32(bits: int) -> int:
    sign = (bits >> 63) & 1
    biased = (bits >> 52) & 0x7FF
    if biased == 0:
        return 0
    exponent = biased - 1023
    sig = (bits & ((1 << 52) - 1)) | (1 << 52)
    shift = exponent - 52
    if shift >= 0:
        sig <<= shift
    else:
        sig >>= -shift
    low = sig & 0xFFFFFFFF
    if low >= 0x80000000:
        low -= 0x100000000
    if sign:
        low = -low
    return low


def _i32_to_f64(value: int) -> int:
    if value == 0:
        return 0
    sign = 0
    mag = value
    if value < 0:
        sign = 1
        mag = -value
    top = mag.bit_length() - 1
    shift = 52 - top
    sig = mag << shift if shift >= 0 else mag >> -shift
    lo = sig & 0xFFFFFFFF
    hi = (sign << 31) | ((top + 1023) << 20) | ((sig >> 32) & 0xFFFFF)
    return lo | (hi << 32)


def _pow2_normal(exponent: int) -> int:
    return (exponent + 1023) << 52


def _scale_pow2(hi: int, lo: int, exponent: int) -> int:
    import sf64

    total = sf64.f64_add(hi, lo)
    err = sf64.f64_sub(lo, sf64.f64_sub(total, hi))
    bits = total
    biased = (bits >> 52) & 0x7FF
    effective = (biased - 1023) + exponent
    if effective >= -1022:
        if -1022 <= exponent <= 1023:
            return sf64.f64_mul(total, _pow2_normal(exponent))
        half = int(exponent / 2)
        return sf64.f64_mul(
            sf64.f64_mul(total, _pow2_normal(half)),
            _pow2_normal(exponent - half),
        )
    shift = -1022 - effective
    if shift == 1:
        if (bits & 1) != 0:
            if _f64_lt(0, err) or (_is_zero(err) and (bits & 2) != 0):
                bits = (bits + 1) & 0xFFFFFFFFFFFFFFFF
            else:
                bits = (bits - 1) & 0xFFFFFFFFFFFFFFFF
            total = bits
    elif shift <= 54:
        if not _is_zero(err) and (bits & 1) == 0:
            if _f64_lt(0, err):
                bits = (bits + 1) & 0xFFFFFFFFFFFFFFFF
            else:
                bits = (bits - 1) & 0xFFFFFFFFFFFFFFFF
            total = bits
    else:
        return 0
    if exponent >= -1022:
        return sf64.f64_mul(total, _pow2_normal(exponent))
    if exponent >= -1074:
        return sf64.f64_mul(total, 1 << (exponent + 1074))
    return sf64.f64_mul(sf64.f64_mul(total, _pow2_normal(exponent + 1074)), 1)


def execute(words: list[int], limit: int = 1000000) -> int:
    """Run one program with the same integer operations the shader calls."""
    import sf64

    count = words[0]
    data_off = words[1]
    regs = [0] * 256
    pc = 0
    for _step in range(limit):
        if pc >= count:
            break
        word0 = words[2 + pc * 2]
        word1 = words[2 + pc * 2 + 1]
        op = word0 & 255
        rd = (word0 >> 8) & 255
        ra = (word0 >> 16) & 255
        rb = (word0 >> 24) & 255
        rc = word1 & 255
        imm = word1 >> 8
        nxt = pc + 1
        if op == HALT:
            return regs[rd]
        if op == LOAD:
            base = data_off + imm * 2
            regs[rd] = words[base] | (words[base + 1] << 32)
        elif op == ADD:
            regs[rd] = sf64.f64_add(regs[ra], regs[rb])
        elif op == SUB:
            regs[rd] = sf64.f64_sub(regs[ra], regs[rb])
        elif op == MUL:
            regs[rd] = sf64.f64_mul(regs[ra], regs[rb])
        elif op == DIV:
            regs[rd] = sf64.f64_div(regs[ra], regs[rb])
        elif op == FMA:
            regs[rd] = sf64.f64_fma(regs[ra], regs[rb], regs[rc])
        elif op == NEG:
            regs[rd] = regs[ra] ^ (1 << 63)
        elif op == COPY:
            regs[rd] = regs[ra]
        elif op == JMP:
            nxt = imm
        elif op == JGT:
            if not _is_nan(regs[ra]) and not _is_nan(regs[rb]) and _f64_lt(regs[rb], regs[ra]):
                nxt = imm
        elif op == JGE:
            if not _is_nan(regs[ra]) and not _is_nan(regs[rb]) and not _f64_lt(regs[ra], regs[rb]):
                nxt = imm
        elif op == JNAN:
            if _is_nan(regs[ra]):
                nxt = imm
        elif op == JINF:
            if _is_inf(regs[ra]):
                nxt = imm
        elif op == JZ:
            if _is_zero(regs[ra]):
                nxt = imm
        elif op == I32:
            value = imm if imm < 0x800000 else imm - 16777216
            regs[rd] = _i32_to_f64(value)
        elif op == LDX:
            index = _f64_to_i32(regs[ra])
            base = data_off + index * 2
            regs[rd] = words[base] | (words[base + 1] << 32)
        elif op == SCALE:
            regs[rd] = _scale_pow2(regs[ra], regs[rb], _f64_to_i32(regs[rc]))
        elif op == SHR:
            regs[rd] = _i32_to_f64(_f64_to_i32(regs[ra]) >> imm)
        elif op == ANDI:
            regs[rd] = _i32_to_f64(_f64_to_i32(regs[ra]) & imm)
        elif op == POW2:
            regs[rd] = _pow2_normal(_f64_to_i32(regs[ra]))
        else:
            raise RuntimeError(f"opcode {op} at {pc}")
        pc = nxt
    raise RuntimeError("program did not halt")


EXP2_BITS = (
    (0x3FF0000000000000, 0x0000000000000000),
    (0x3FF059B0D3158574, 0x3C8D73E2A475B465),
    (0x3FF0B5586CF9890F, 0x3C98A62E4ADC610B),
    (0x3FF11301D0125B51, 0xBC96C51039449B3A),
    (0x3FF172B83C7D517B, 0xBC819041B9D78A76),
    (0x3FF1D4873168B9AA, 0x3C9E016E00A2643C),
    (0x3FF2387A6E756238, 0x3C99B07EB6C70573),
    (0x3FF29E9DF51FDEE1, 0x3C8612E8AFAD1255),
    (0x3FF306FE0A31B715, 0x3C86F46AD23182E4),
    (0x3FF371A7373AA9CB, 0xBC963AEABF42EAE2),
    (0x3FF3DEA64C123422, 0x3C8ADA0911F09EBC),
    (0x3FF44E086061892D, 0x3C489B7A04EF80D0),
    (0x3FF4BFDAD5362A27, 0x3C7D4397AFEC42E2),
    (0x3FF5342B569D4F82, 0xBC807ABE1DB13CAD),
    (0x3FF5AB07DD485429, 0x3C96324C054647AD),
    (0x3FF6247EB03A5585, 0xBC9383C17E40B497),
    (0x3FF6A09E667F3BCD, 0xBC9BDD3413B26456),
    (0x3FF71F75E8EC5F74, 0xBC816E4786887A99),
    (0x3FF7A11473EB0187, 0xBC841577EE04992F),
    (0x3FF82589994CCE13, 0xBC9D4C1DD41532D8),
    (0x3FF8ACE5422AA0DB, 0x3C96E9F156864B27),
    (0x3FF93737B0CDC5E5, 0xBC675FC781B57EBC),
    (0x3FF9C49182A3F090, 0x3C7C7C46B071F2BE),
    (0x3FFA5503B23E255D, 0xBC9D2F6EDB8D41E1),
    (0x3FFAE89F995AD3AD, 0x3C97A1CD345DCC81),
    (0x3FFB7F76F2FB5E47, 0xBC75584F7E54AC3B),
    (0x3FFC199BDD85529C, 0x3C811065895048DD),
    (0x3FFCB720DCEF9069, 0x3C7503CBD1E949DB),
    (0x3FFD5818DCFBA487, 0x3C82ED02D75B3707),
    (0x3FFDFC97337B9B5F, 0xBC91A5CD4F184B5C),
    (0x3FFEA4AFA2A490DA, 0xBC9E9C23179C2893),
    (0x3FFF50765B6E4540, 0x3C99D3E12DD8A18B),
)
ERFCX_P_BITS = (
    (0x3FF12F21DDD9F5E2, 0xBC9961E615856590),
    (0xBFD4D78E7808EC33, 0x3C7AB8857804FAF4),
    (0x3FF01AD78CACAD4E, 0x3C75038F8C79845E),
    (0xBFD0E2CF836B20F0, 0x3C7DFAD3C9A71B03),
    (0x3FD792C8102B62EA, 0x3C7BD21ED36E93FD),
    (0xBFB6284FDD900327, 0x3C574A3C38450620),
    (0x3FAFD2BA61B3B644, 0x3C4249B7E199BE6C),
    (0xBF8927535DFFBEFD, 0x3C1A9E56FC1C9743),
    (0x3F71BA2A9B38742A, 0xBC18D74CF5AEA768),
    (0xBF43B7293867811B, 0xBBE6025773DA0E50),
    (0x3F15520E3CEC3C8A, 0xBB4FA54BBDB44062),
    (0xBED27584C0DD9F43, 0x3B535401A481A6E9),
)
ERFCX_Q_BITS = (
    (0x3FF0000000000000, 0x0000000000000000),
    (0x3FE09E27061778F4, 0x3C87211C715EA291),
    (0x3FEA12A83ED58F60, 0xBC8A07B66F96F280),
    (0x3FDB678D9A2EEFDC, 0xBC7F36E4A1BEAB4C),
    (0x3FD2514DFD5BC5E3, 0xBC51FB222F7B96AD),
    (0x3FBF4A20C346E6A0, 0xBC5589DB33E8F723),
    (0x3FA8BCFF9D51FDC8, 0xBC3F545F3DF47A2A),
    (0x3F8D59FCB2525157, 0xBC06F261CDB90742),
    (0x3F6BE0A4B166C76F, 0xBC00EADFD12647AE),
    (0x3F43095F2196A818, 0xBBDC8610C12343DE),
    (0x3F11180094A59AA7, 0x3BAAC5DBA45D3D18),
    (0x3ECDFBC5CB96C8E3, 0xBB0CF2B07B276F5D),
)
EXP_POLY_BITS = (
    0x3FE0000000000000,
    0x3FC555555554AFD0,
    0x3FA55555555534C2,
    0x3F8111156A7AA42D,
    0x3F56C16F8EE77865,
)
SERIES_BITS = (
    0x3FF8000000000000,
    0x400E000000000000,
    0x402A400000000000,
    0x404D880000000000,
    0x40744D8000000000,
    0x40A07EF800000000,
    0x40CEEE1100000000,
    0x41006E7908000000,
    0x4133832FB9800000,
    0x41699C2EA3780000,
    0x41A26841857E4000,
    0x41DCC2E660954400,
    0x42184472617DF160,
    0x4255FE07A85A22BF,
    0x42954E176B1751A9,
    0x42D5F88826700C36,
)
_INV_HI = 0x3FE20DD750429B6D
_INV_LO = 0x3C61AE3A914FED80
_THRESH = 0x403AA0F4D2E063CF
_POS_INF = 0x7FF0000000000000
_NEG_ZERO = 0x8000000000000000


def _pair(asm: Asm, table: tuple[tuple[int, int], ...], index: int) -> tuple[int, int]:
    return asm.const(table[index][0]), asm.const(table[index][1])


def _emit_rational(asm: Asm, xreg: int) -> tuple[int, int]:
    den_h, den_l = asm.two_sum(asm.copy(xreg), asm.number(3.0))
    num_h, num_l = asm.two_sum(asm.copy(xreg), asm.number(-3.0))
    t_h, t_l = asm.dd_div(num_h, num_l, asm.copy(den_h), asm.copy(den_l))
    t2_h, t2_l = asm.dd_mul(asm.copy(t_h), asm.copy(t_l), asm.copy(t_h), asm.copy(t_l))
    pe = _pair(asm, ERFCX_P_BITS, 10)
    po = _pair(asm, ERFCX_P_BITS, 11)
    qe = _pair(asm, ERFCX_Q_BITS, 10)
    qo = _pair(asm, ERFCX_Q_BITS, 11)
    for index in (8, 6, 4, 2, 0):
        pe = asm.dd_add(*asm.dd_mul(pe[0], pe[1], asm.copy(t2_h), asm.copy(t2_l)), *_pair(asm, ERFCX_P_BITS, index))
        po = asm.dd_add(
            *asm.dd_mul(po[0], po[1], asm.copy(t2_h), asm.copy(t2_l)),
            *_pair(asm, ERFCX_P_BITS, index + 1),
        )
        qe = asm.dd_add(*asm.dd_mul(qe[0], qe[1], asm.copy(t2_h), asm.copy(t2_l)), *_pair(asm, ERFCX_Q_BITS, index))
        qo = asm.dd_add(
            *asm.dd_mul(qo[0], qo[1], asm.copy(t2_h), asm.copy(t2_l)),
            *_pair(asm, ERFCX_Q_BITS, index + 1),
        )
    p_h, p_l = asm.dd_add(pe[0], pe[1], *asm.dd_mul(asm.copy(t_h), asm.copy(t_l), po[0], po[1]))
    q_h, q_l = asm.dd_add(qe[0], qe[1], *asm.dd_mul(t_h, t_l, qo[0], qo[1]))
    quot_h, quot_l = asm.dd_div(p_h, p_l, q_h, q_l)
    result = asm.dd_div(quot_h, quot_l, den_h, den_l)
    asm.kill(t2_h, t2_l)
    return result


def _emit_pos(asm: Asm, xreg: int, dest_h: int, dest_l: int, tag: str) -> None:
    asm.jz(xreg, f"zero_{tag}")
    asm.jgt(xreg, asm.const(0x430C6BF526340000), f"huge_{tag}")
    pair = _emit_rational(asm, xreg)
    asm.move(dest_h, pair[0])
    asm.move(dest_l, pair[1])
    asm.jmp(f"join_{tag}")
    asm.label(f"zero_{tag}")
    asm.move(dest_h, asm.number(1.0))
    asm.move(dest_l, asm.number(0.0))
    asm.jmp(f"join_{tag}")
    asm.label(f"huge_{tag}")
    pair = asm.dd_div(asm.const(_INV_HI), asm.const(_INV_LO), asm.copy(xreg), asm.number(0.0))
    asm.move(dest_h, pair[0])
    asm.move(dest_l, pair[1])
    asm.label(f"join_{tag}")


def _emit_exp(asm: Asm, xreg: int) -> tuple[int, int, int]:
    c2, c3, c4, c5, c6 = EXP_POLY_BITS
    scaled = asm.mul(asm.copy(xreg), asm.const(0x40471547652B82FE))
    kf = asm.sub(asm.add(scaled, asm.const(0x4338000000000000)), asm.const(0x4338000000000000))
    r_hi = asm.sub(asm.copy(xreg), asm.mul(asm.copy(kf), asm.const(0x3F962E42FF000000)))
    p_lo, p_err = asm.two_prod(asm.copy(kf), asm.const(0xBD7718432A1B0E26))
    reduced, dr1 = asm.two_sum(r_hi, asm.neg(p_lo))
    dr = asm.sub(dr1, asm.add(p_err, asm.mul(asm.copy(kf), asm.const(0xBA09FF0342542FC3))))
    exponent = asm.shr(kf, 5)
    index = asm.band(kf, 31)
    asm.kill(kf)
    hi_index = asm.add(asm.mul(index, asm.i32(2)), asm.i32(1))
    lo_index = asm.add(asm.copy(hi_index), asm.i32(1))
    th = asm.ldx(hi_index)
    tl = asm.ldx(lo_index)
    poly = asm.fma(asm.const(c6), asm.copy(reduced), asm.const(c5))
    for coeff in (c4, c3, c2):
        poly = asm.fma(poly, asm.copy(reduced), asm.const(coeff))
    poly_hi = asm.add(dr, asm.mul(asm.mul(asm.copy(reduced), asm.copy(reduced)), poly))
    pr_hi, pr_lo = asm.two_prod(asm.copy(th), asm.copy(reduced))
    s_hi, s_lo = asm.fast_two_sum(asm.copy(th), pr_hi)
    mixed = asm.add(asm.mul(asm.copy(th), poly_hi), asm.mul(asm.copy(tl), asm.copy(reduced)))
    hi, lo = asm.fast_two_sum(s_hi, asm.add(asm.add(s_lo, pr_lo), asm.add(tl, mixed)))
    asm.kill(reduced, th)
    return hi, lo, exponent


def program_erfcx(value: float) -> list[int]:
    """One interpreter program. Data[0] is x and the exp2 table follows it."""
    asm = Asm()
    asm.data.append(f64_bits(float(value)))
    for hi, lo in EXP2_BITS:
        asm.data.append(hi)
        asm.data.append(lo)
    asm.emit(LOAD, 1, 0, 0, 0, 0)
    asm.jnan(1, "retx")
    asm.jinf(1, "inf")
    asm.jge(1, asm.i32(0), "positive")
    ax = asm.neg(asm.copy(1))
    asm.jge(ax, asm.const(_THRESH), "neginf")
    x2_h, x2_l = asm.two_prod(asm.copy(ax), asm.copy(ax))
    eh, el, exponent = _emit_exp(asm, x2_h)
    asm.kill(x2_h)
    corr = asm.add(
        asm.copy(x2_l),
        asm.mul(asm.mul(asm.number(0.5), asm.copy(x2_l)), x2_l),
    )
    eu_h, eu_l = asm.dd_mul(eh, el, asm.number(1.0), corr)
    two_e_hi = asm.scale(asm.copy(eu_h), asm.copy(eu_l), asm.add(asm.copy(exponent), asm.i32(1)))
    asm.jgt(ax, asm.const(0x401A000000000000), "big")
    scale = asm.pow2(asm.add(exponent, asm.i32(1)))
    te_h = asm.mul(eu_h, asm.copy(scale))
    te_l = asm.mul(eu_l, scale)
    _emit_pos(asm, ax, 2, 3, "n")
    res_h, res_l = asm.dd_add(te_h, te_l, asm.neg(asm.copy(2)), asm.neg(asm.copy(3)))
    asm.move(0, asm.add(res_h, res_l))
    asm.jmp("end")
    asm.label("big")
    asm.move(0, two_e_hi)
    asm.jmp("end")
    asm.label("neginf")
    asm.move(0, asm.const(_POS_INF))
    asm.jmp("end")
    asm.label("positive")
    _emit_pos(asm, 1, 2, 3, "p")
    asm.move(0, asm.add(asm.copy(2), asm.copy(3)))
    asm.jmp("end")
    asm.label("inf")
    asm.jge(1, asm.i32(0), "pinf")
    asm.move(0, asm.const(_POS_INF))
    asm.jmp("end")
    asm.label("pinf")
    asm.move(0, asm.i32(0))
    asm.jmp("end")
    asm.label("retx")
    asm.move(0, asm.copy(1))
    asm.label("end")
    if asm.maxreg > 128:
        raise RuntimeError(f"erfcx program uses {asm.maxreg} registers")
    return asm.finish(0)


def program_erfcx_deriv(x_value: float, y_value: float) -> list[int]:
    """One interpreter program. Data is x then y, and y is erfcx(x)."""
    asm = Asm()
    asm.data.append(f64_bits(float(x_value)))
    asm.data.append(f64_bits(float(y_value)))
    asm.emit(LOAD, 1, 0, 0, 0, 0)
    asm.emit(LOAD, 2, 0, 0, 0, 1)
    asm.jge(1, asm.const(0x4024000000000000), "asym")
    two_y = asm.mul(asm.i32(2), asm.copy(2))
    prod = asm.mul(asm.copy(1), asm.copy(two_y))
    asm.jnan(prod, "retp")
    asm.jinf(prod, "retp")
    p_lo = asm.fma(asm.copy(1), two_y, asm.neg(asm.copy(prod)))
    total, total_lo = asm.two_sum(prod, asm.neg(asm.mul(asm.i32(2), asm.const(_INV_HI))))
    inner = asm.sub(asm.add(total_lo, p_lo), asm.mul(asm.i32(2), asm.const(_INV_LO)))
    asm.move(0, asm.add(total, inner))
    asm.jmp("end")
    asm.label("retp")
    asm.move(0, asm.copy(prod))
    asm.jmp("end")
    asm.label("asym")
    asm.jgt(1, asm.const(0x6191C835BD3F7D78), "negzero")
    recip = asm.div(asm.number(1.0), asm.copy(1))
    inv_hi = asm.const(_INV_HI)
    inv_lo = asm.const(_INV_LO)
    a = asm.mul(asm.copy(inv_hi), asm.copy(recip))
    a_lo = asm.mul(
        asm.add(asm.fma(asm.neg(asm.copy(a)), asm.copy(1), asm.copy(inv_hi)), inv_lo),
        asm.copy(recip),
    )
    b = asm.mul(asm.copy(a), asm.copy(recip))
    b_lo = asm.mul(
        asm.add(asm.fma(asm.neg(asm.copy(b)), asm.copy(1), asm.copy(a)), asm.copy(a_lo)),
        asm.copy(recip),
    )
    t = asm.mul(asm.copy(recip), asm.copy(recip))
    t_lo = asm.add(
        asm.fma(asm.copy(recip), asm.copy(recip), asm.neg(asm.copy(t))),
        asm.mul(
            asm.mul(asm.number(2.0), asm.copy(t)),
            asm.fma(asm.neg(recip), asm.copy(1), asm.number(1.0)),
        ),
    )
    tail = asm.const(SERIES_BITS[15])
    for coeff in reversed(SERIES_BITS[1:15]):
        tail = asm.fma(asm.neg(asm.copy(t)), tail, asm.const(coeff))
    neg_t = asm.neg(asm.copy(t))
    quot = asm.fma(asm.copy(neg_t), asm.copy(tail), asm.const(SERIES_BITS[0]))
    quot_lo = asm.fma(neg_t, tail, asm.sub(asm.const(SERIES_BITS[0]), asm.copy(quot)))
    w = asm.mul(asm.copy(t), asm.copy(quot))
    w_lo = asm.add(
        asm.fma(asm.copy(t), asm.copy(quot), asm.neg(asm.copy(w))),
        asm.add(asm.mul(t_lo, asm.copy(quot)), asm.mul(t, quot_lo)),
    )
    cross = asm.add(asm.mul(asm.copy(b), w_lo), asm.mul(asm.copy(b_lo), asm.copy(w)))
    mixed = asm.fma(asm.copy(b), asm.neg(w), asm.sub(b_lo, cross))
    asm.move(0, asm.neg(asm.add(b, mixed)))
    asm.jmp("end")
    asm.label("negzero")
    asm.move(0, asm.const(_NEG_ZERO))
    asm.label("end")
    if asm.maxreg > 128:
        raise RuntimeError(f"erfcx_deriv program uses {asm.maxreg} registers")
    return asm.finish(0)
