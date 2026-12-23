# Navaja Labs — confianza NVB

## Huella de identidad

Cada clave pública Ed25519 se identifica con una huella decimal fija de 50 dígitos, derivada de SHA-256. La huella ayuda a reconocer la clave correcta; no es un secreto y no autentica archivos.

## Firma Ed25519

- Clave pública: 32 bytes.
- Firma: 64 bytes.
- El verificador compara la firma con el contenido exacto recibido.
- Cualquier alteración del mensaje invalida la firma.

El módulo `src/security/ed25519.zig` implementa la verificación y contiene pruebas que firman un mensaje de prueba, verifican el mensaje original y rechazan el mensaje alterado.

## Raíz de confianza

La clave pública oficial debe estar fijada en el Launcher distribuido por Navaja Labs. No debe aceptarse una clave suministrada por el mismo paquete que se está verificando: eso permitiría que un paquete falso trajera su propia clave.

## Protección de claves privadas

- La clave privada/semilla de publicación nunca se sube a GitHub.
- No se guarda en el binario del Launcher.
- La firma se realiza en un entorno de publicación controlado.
- La rotación de claves requiere autorización de una clave raíz ya confiable.

## Estado

- [x] Huella decimal de 50 dígitos.
- [x] Verificación Ed25519 de firmas de manifiesto.
- [x] Pruebas para firma válida, contenido alterado y longitud inválida.
- [ ] Manifiesto canónico con hashes SHA-256.
- [ ] Firma de manifiestos desde herramienta de publicación segura.
- [ ] Clave raíz fijada e integrada en Launcher.
- [ ] Verificación de paquetes desde Launcher.
