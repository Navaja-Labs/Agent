# NVB Nano Q4 1B

Primer modelo planeado de la familia NVB de Navaja Labs.

Esta rama prepara la base del proyecto en Zig y comienza por la identidad y la confianza del software. El motor de inferencia se desarrollará después.

## Seguridad

- Huella de clave pública: exactamente 50 dígitos decimales.
- Autenticación real prevista: firmas Ed25519 de 64 bytes.
- Los paquetes deberán incluir un manifiesto firmado y hashes SHA-256.
- Las claves privadas nunca se almacenan en este repositorio.

Consulta [SECURITY.md](SECURITY.md) para el diseño y el estado.

## Compilar

Requiere Zig 0.13.0 o posterior:

```sh
zig build
zig build test
```

## Estado

La huella de 50 dígitos está implementada. La firma y verificación Ed25519, el manifiesto y el motor de inferencia aún están pendientes.
