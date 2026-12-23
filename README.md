# NVB Launcher

Launcher de terminal de Navaja Labs, desarrollado en Zig 0.17.1 y diseñado para funcionar sin Internet ni dependencias remotas.

## Uso

```sh
zig build
zig build test
zig build run
```

El programa solicita la ruta de un archivo `.gguf`. Busca dos archivos adyacentes:

- `<modelo>.gguf.nvb-manifest`: manifiesto canónico firmado.
- `<modelo>.gguf.nvb-manifest.sig`: firma Ed25519 binaria de 64 bytes.

El manifiesto contiene:

```text
NAVAJA-NVB-MANIFEST-V1
package=nvb-nano-q4-1b
version=0.1.0
platform=linux-x86_64
file=<sha256-en-hex-minuscula>\t<nombre-modelo.gguf>
```

Entre el hash y el nombre se usa un tabulador real.

## Seguridad y estado

- Comprueba extensión, cabecera GGUF (versiones 2 y 3), manifiesto, nombre de archivo y SHA-256.
- Verifica Ed25519 sobre los bytes exactos del manifiesto.
- Falla de forma cerrada mientras no se configure la clave pública raíz oficial en `src/main.zig`. La clave placeholder no autentica ningún modelo.
- Nunca confía en una clave pública suministrada por el propio modelo.
- La carga del modelo y la inferencia todavía no están integradas; esta primera entrega valida el paquete.

La clave privada de firma debe permanecer fuera del repositorio. No se debe publicar ni distribuir.
