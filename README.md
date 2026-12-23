# NVB Nano Q4 1B

Primer modelo planeado de la familia NVB de Navaja Labs.

Esta rama prepara la base del proyecto en Zig y prioriza la identidad y la autenticidad de los paquetes. El motor de inferencia se desarrollará después.

## Seguridad implementada

- Huella de clave pública: exactamente 50 dígitos decimales, derivada de SHA-256.
- Verificación Ed25519: firma de 64 bytes y clave pública de 32 bytes.
- Rechazo de longitudes incorrectas y mensajes/manifiestos alterados.
- Pruebas automatizadas de aceptación y rechazo de firmas.

La clave pública confiable tendrá que venir fijada en el Launcher oficial. No se debe confiar en una clave pública que venga únicamente dentro del paquete descargado.

Consulta [SECURITY.md](SECURITY.md).

## Compilar y probar

Requiere Zig 0.13.0 o posterior:

```sh
zig build
zig build test
```

## Pendiente

- Formato canónico del manifiesto y hashes SHA-256 de archivos.
- Herramienta de publicación para firmar manifiestos fuera del repositorio.
- Clave raíz oficial fijada en el Launcher.
- Integración de verificación en el Launcher.
- Motor de inferencia NVB Nano.
