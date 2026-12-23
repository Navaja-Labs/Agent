const std = @import("std");

pub fn main() void {
    std.debug.print(
        "NVB Trainer — Navaja Labs\n" ++
            "Núcleo tensorial f32: implementado (sujeto a compilación y pruebas).\n" ++
            "Autodiff y entrenamiento: pendientes.\n" ++
            "Objetivo: entrenar modelos propios desde inicialización aleatoria.\n",
        .{},
    );
}
