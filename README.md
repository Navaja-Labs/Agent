# NVB Nano Q4 1B

Primer modelo local de uso general de Navaja Labs. El proyecto está escrito en Zig.

## Formato oficial de modelos

Navaja Labs utilizará **GGUF** para distribuir modelos de lenguaje. Cada paquete de modelo contiene exactamente un archivo GGUF; el tokenizer y los metadatos que GGUF soporte viajan dentro del propio archivo.

No crearemos por ahora un contenedor propietario `.ia`. NVB Launcher seguirá siendo software propio y verificará el manifiesto firmado del paquete antes de permitir que un runtime compatible lo abra.

## Estado del proyecto

La rama prioriza la cadena de confianza antes del motor de inferencia:
- Huella decimal de 50 dígitos para identificar claves públicas.
- Verificación de firmas Ed25519.
- Manifiesto canónico V1 con rutas seguras y hashes SHA-256.
- El parser de paquete exige exactamente un modelo con extensión `.gguf`.
- Pruebas automatizadas mediante `zig build test`.

La configuración candidata del Transformer ya está descrita en `src/model/config.zig` y cuenta parámetros de forma comprobable: 19 capas, dimensión oculta 2048, 16 cabezas, MLP 5504, vocabulario 32000 y contexto 2048. La estimación es de 1,026,897,920 parámetros con embeddings compartidos. Esta configuración es una línea base de diseño, todavía revisable antes de entrenar.

El tokenizer, el motor de inferencia Zig y la lectura real de GGUF/Q4 todavía no están implementados. No existen pesos entrenados todavía.

## Compilar y probar

Requiere Zig 0.13 o posterior:

```sh
zig build
zig build test
```

Consulta [GGUF-PACKAGING.md](GGUF-PACKAGING.md) y [SECURITY.md](SECURITY.md).

La meta aproximada de 1.25 GB de RAM es un objetivo de diseño que deberá medirse, no una garantía.
