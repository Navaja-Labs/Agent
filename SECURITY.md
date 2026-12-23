# Navaja Labs — seguridad y confianza de modelos NVB

## Formato de distribución

El formato oficial de pesos/modelos de lenguaje será **GGUF**. Cada paquete NVB referencia exactamente un archivo `.gguf`; GGUF contiene los tensores y los metadatos que defina la arquitectura, incluyendo los datos del tokenizer cuando estén soportados por esa arquitectura.

GGUF no autentica al editor ni protege por sí solo contra modificaciones. Por eso NVB Launcher utiliza un manifiesto externo firmado. El archivo GGUF no debe considerarse confiable solo por su extensión o por sus metadatos internos.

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

```text
NAVAJA-NVB-MANIFEST-V1
package=nvb-nano-q4-1b
version=0.1.0
platform=any
file=<64 caracteres hex SHA-256><TAB>model.gguf
```

Reglas: UTF-8, LF, salto final obligatorio, metadatos en orden fijo, SHA-256 hexadecimal minúsculo y una única entrada de archivo cuyo nombre termine en `.gguf`. La ruta debe ser relativa y segura. Límite del manifiesto: 1 MiB.

El parser está en `src/security/manifest.zig`. El Launcher debe verificar primero la firma Ed25519 del manifiesto y después validar el SHA-256 del archivo GGUF antes de entregarlo al runtime.

## Raíz de confianza y claves privadas

- La clave pública oficial debe estar fijada en el Launcher. Nunca se acepta como raíz una clave incluida en el paquete que se está verificando.
- La semilla privada de publicación nunca se sube a GitHub ni se guarda en el binario del Launcher.
- La firma se realiza en un entorno de publicación controlado.
- La rotación requiere autorización de una clave raíz confiable.

## Política universal de agentes

Todos los agentes de Navaja Labs pueden analizar y preparar acciones sobre el equipo, pero no ejecutar modificaciones sin aprobación explícita del usuario. Un controlador confiable externo al modelo debe imponer esta regla: vista previa de cambios, autorización, cancelación, permisos mínimos y registro de acciones. El modelo no puede modificar ni desactivar ese controlador.

## Estado

- [x] Huella decimal de 50 dígitos.
- [x] Verificación Ed25519.
- [x] Manifiesto canónico V1 y parser estricto.
- [x] Validación SHA-256 de archivos.
- [x] Restricción del paquete a un único archivo GGUF.
- [ ] Herramienta segura de publicación y firma.
- [ ] Clave raíz fijada en Launcher.
- [ ] Verificación integral de paquetes desde Launcher.
- [ ] Lector GGUF y runtime propio en Zig.

La implementación aún debe compilarse y probarse con la versión de Zig objetivo antes de considerarse lista para producción.
