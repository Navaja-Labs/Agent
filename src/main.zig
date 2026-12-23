const std = @import("std");
const fingerprint = @import("security/fingerprint.zig");
const ed25519 = @import("security/ed25519.zig");

pub fn main() !void {
    const stdout = std.io.getStdOut().writer();
    try stdout.writeAll("NVB Nano Q4 1B — Navaja Labs\n");
    try stdout.writeAll("Motor de inferencia: pendiente.\n");
    try stdout.writeAll("Huella de clave pública: 50 dígitos decimales.\n");
    try stdout.print("Verificador Ed25519: disponible ({d} bytes de firma).\n", .{ed25519.signature_length});
    _ = fingerprint;
}
