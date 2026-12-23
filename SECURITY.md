# Navaja Labs — confianza NVB

## Huella de identidad
Cada clave pública Ed25519 se identifica con una huella decimal fija de 50 dígitos, derivada de SHA-256. La huella ayuda a reconocer la clave correcta; no es un secreto y no autentica archivos.

## Firma Ed25519
- Clave pública: 32 bytes.
- Firma: 64 bytes.
- Se verifica el contenido exacto del manifiesto.
- Cualquier alteración invalida la firma.
- La clave pública debe proceder de la raíz de confianza fijada en el Launcher.

## Manifiesto canónico V1
Formato:
NAVAJA-NVB-MANIFEST-V1
package=nvb-nano-q4-1b
version=0.1.0
platform=linux-x86_64
file=<64 caracteres hex SHA-256><TAB><ruta/relativa>

Reglas: UTF-8, LF, salto final obligatorio, metadatos en orden fijo, SHA-256 hexadecimal minúsculo, rutas relativas sin '..', componentes vacíos, rutas absolutas, barras invertidas ni prefijos de unidad. Los archivos deben estar ordenados lexicográficamente, sin duplicados. Límite: 4096 entradas y 1 MiB.

El parser estricto y la validación SHA-256 están en src/security/manifest.zig. El Launcher debe verificar primero la firma Ed25519 del manifiesto y después validar cada archivo.

## Raíz de confianza
La clave pública oficial debe estar fijada en el Launcher. Nunca se acepta como raíz una clave incluida en el paquete que se está verificando.

## Claves privadas
- La semilla privada de publicación nunca se sube a GitHub.
- No se guarda en el binario del Launcher.
- La firma se realiza en un entorno de publicación controlado.
- La rotación requiere autorización de una clave raíz confiable.

## Estado
- [x] Huella decimal de 50 dígitos.
- [x] Verificación Ed25519.
- [x] Manifiesto canónico V1 y parser estricto.
- [x] Validación SHA-256 de archivos.
- [x] Pruebas de formato, rutas, orden y hashes.
- [ ] Herramienta segura de publicación y firma.
- [ ] Clave raíz fijada en Launcher.
- [ ] Verificación integral de paquetes desde Launcher.

La implementación aún debe compilarse y probarse con la versión de Zig objetivo antes de considerarse lista para producción.
