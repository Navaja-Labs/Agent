# NVB Nano Q4 1B

Primer modelo local de uso general de Navaja Labs, desarrollado en Zig.

## Estado
La rama prioriza la cadena de confianza antes del motor de inferencia:
- Huella decimal de 50 dígitos para identificar claves públicas.
- Verificación de firmas Ed25519.
- Manifiesto canónico V1 con rutas seguras y hashes SHA-256.
- Pruebas automatizadas mediante `zig build test`.

El motor de inferencia y la carga GGUF/Q4 todavía no están implementados.

## Compilar y probar
Requiere Zig 0.13 o posterior:
```sh
zig build
zig build test
```
Consulta SECURITY.md para el diseño de confianza y sus limitaciones.

La meta aproximada de 1.25 GB de RAM es un objetivo de diseño que deberá medirse, no una garantía.
