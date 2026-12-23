const std = @import("std");
const fingerprint = @import("security/fingerprint.zig");
const ed25519 = @import("security/ed25519.zig");
const cache_detect = @import("runtime/cache_detect.zig");
const smart_cache = @import("runtime/smart_cache.zig");

pub fn main() !void {
    const allocator = std.heap.page_allocator;
    const detection = cache_detect.detect(allocator);
    const plan = smart_cache.makePlan(detection.info, 4);

    std.debug.print("NVB Nano Q4 1B — Navaja Labs\n", .{});
    std.debug.print("Motor de inferencia: pendiente.\n", .{});
    std.debug.print("Huella de clave pública: 50 dígitos decimales.\n", .{});
    std.debug.print("Verificador Ed25519: disponible ({d} bytes de firma).\n", .{ed25519.signature_length});
    std.debug.print("SmartCache: {s}\n", .{detection.source});
    std.debug.print("CPU: {d} procesadores lógicos\n", .{detection.info.logical_cores});
    std.debug.print("Caché detectada: L1d={d} KiB | L2={d} KiB | L3={d} KiB\n", .{
        detection.info.l1_data_bytes / 1024,
        detection.info.l2_bytes / 1024,
        detection.info.l3_bytes / 1024,
    });
    std.debug.print("Bloques objetivo: L1={d} KiB | L2={d} KiB | reutilización L3={d} KiB\n", .{
        plan.l1_tile_bytes / 1024,
        plan.l2_working_set_bytes / 1024,
        plan.l3_reuse_budget_bytes / 1024,
    });
    _ = fingerprint;
}
