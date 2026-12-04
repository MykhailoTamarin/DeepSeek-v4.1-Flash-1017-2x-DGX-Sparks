const std = @import("std");
pub const splits: usize = 16;
pub const stage_kb: usize = 2;
pub const pk_kb_bytes: usize = 1280;
pub const blocks_per_stage: usize = splits * 3;
/// The packed `fnp` size for a fn with K = fn.len / 24 columns: stage-major [stage][48][kb_in_stage][1280].
pub fn packedLen(k: usize) !usize {
    if (k % (64 * splits) != 0) return error.BadK;
    const kbps = k / (64 * splits);
    const stages = (kbps + stage_kb - 1) / stage_kb;
    var n: usize = 0;
    for (0..stages) |stage| {
        const lo = stage * stage_kb;
        const kb_n = @min(stage_kb, kbps - lo);
        n += blocks_per_stage * kb_n * pk_kb_bytes;
    }
    return n;
}

/// pack_fn from the reference mhc_det.py: fn [24, K] f32 -> the kernel's stage-major packed RNE-TF32 bytes.
/// `out` must be exactly `packedLen(K)` bytes; it is zeroed first (the low nibbles of odd i are OR'd in).
pub fn packFn(w: []const f32, out: []u8) !void {
    if (w.len % 24 != 0) return error.BadRows;
    const k = w.len / 24;
    const kbps = k / (64 * splits);
    if (k % (64 * splits) != 0) return error.BadK;
    if (out.len != try packedLen(k)) return error.BadOut;
    @memset(out, 0);
    var stage_base: usize = 0;
    const stages = (kbps + stage_kb - 1) / stage_kb;
    for (0..stages) |stage| {
        const lo_kb = stage * stage_kb;
        const kb_n = @min(stage_kb, kbps - lo_kb);
        for (0..blocks_per_stage) |block| {
            const s = block / 3;
            const nt = block % 3;
            const block_base = stage_base + block * kb_n * pk_kb_bytes;
            for (0..kb_n) |j| {
                const kb = lo_kb + j;
                const base = block_base + j * pk_kb_bytes;
                for (0..32) |lane| {
                    for (0..16) |i| {
                        const row = nt * 8 + (lane >> 2);
                        const col = (s * kbps + kb) * 64 + (i >> 1) * 8 + (lane & 3) + 4 * (i & 1);
                        const bits: u32 = @bitCast(w[row * k + col]);
                        const rounded = (bits + 0xFFF + ((bits >> 13) & 1)) & ~@as(u32, 0x1FFF);
                        const hi: u16 = @truncate(rounded >> 16);
                        const hi_index = ((i >> 3) * 32 + lane) * 8 + (i & 7);
                        out[base + hi_index * 2] = @truncate(hi & 0xFF);
                        out[base + hi_index * 2 + 1] = @truncate(hi >> 8);
                        const nib: u8 = @truncate((rounded >> 13) & 0x7);
                        const lo_index = lane * 8 + (i >> 1);
                        if (i & 1 == 0) out[base + 1024 + lo_index] = nib else out[base + 1024 + lo_index] |= nib << 4;
                    }
                }
            }
        }
        stage_base += blocks_per_stage * kb_n * pk_kb_bytes;
    }
}


fn report(name: []const u8, raw: []const u8) !void {
    const f = @as([*]const f32, @ptrCast(@alignCast(raw.ptr)))[0 .. raw.len / 4];
    const packed_len = try packedLen(f.len / 24);
    const buf = try std.heap.page_allocator.alloc(u8, packed_len);
    try packFn(f, buf);
    var h: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(buf, &h, .{});
    const hexchars = "0123456789abcdef";
    var hex: [64]u8 = undefined;
    for (h, 0..) |b, i| {
        hex[2 * i] = hexchars[b >> 4];
        hex[2 * i + 1] = hexchars[b & 15];
    }
    std.debug.print("{s} len={d} sha256={s}\n", .{ name, packed_len, hex[0..] });
}

pub fn main() !void {
    try report("attn", @embedFile("hc_attn0_fn.raw"));
    try report("ffn", @embedFile("hc_ffn0_fn.raw"));
}
