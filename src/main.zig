const std = @import("std");

pub fn main() void {
    std.debug.print(
        "NVB Trainer — Navaja Labs\n" ++
            "Estado: inicializado; motor de entrenamiento pendiente.\n" ++
            "Objetivo: entrenar modelos propios desde inicialización aleatoria.\n",
        .{},
    );
}
