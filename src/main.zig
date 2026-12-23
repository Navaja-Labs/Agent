const std = @import("std");
const fingerprint = @import("security/fingerprint.zig");

pub fn main() !void {
    const stdout = std.io.getStdOut().writer();
    try stdout.writeAll("NVB Nano Q4 1B — Navaja Labs\n");
    try stdout.writeAll("Motor de inferencia: pendiente.\n");
    try stdout.writeAll("Seguridad: formato de identidad de 50 dígitos preparado.\n");
    try stdout.writeAll("Firma criptográfica: Ed25519 (64 bytes), verificación pendiente de integrar.\n");
    _ = fingerprint;
}
