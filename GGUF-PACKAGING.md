# Distribución GGUF de Navaja Labs

**Decisión:** GGUF es el formato oficial de los archivos de modelo NVB. No se desarrollará por ahora un contenedor propietario `.ia`.

## Unidad de distribución

- Un paquete NVB representa un único modelo/agente.
- El paquete contiene exactamente un archivo de modelo `.gguf`.
- GGUF almacena los tensores y metadatos del modelo; la disponibilidad y codificación de tokenizer/configuración dependen de la arquitectura GGUF utilizada.
- No se deben asumir nombres de tensor, dimensiones, tipos de cuantización ni claves de metadatos sin validarlos contra la arquitectura declarada.
- La cuantización inicial planeada para NVB Nano es Q4, pero el tipo Q4 exacto se seleccionará según los tipos de tensor soportados por el lector.

## Cadena de confianza

GGUF es el formato de datos del modelo, no una firma de confianza. La distribución NVB añade un manifiesto canónico firmado:

1. NVB Launcher recibe el manifiesto y el archivo GGUF.
2. Comprueba la firma Ed25519 del manifiesto usando una clave pública raíz fijada en el Launcher.
3. Comprueba SHA-256 del archivo GGUF y rechaza cualquier discrepancia.
4. Comprueba límites de tamaño y compatibilidad de arquitectura/runtime.
5. Solo entonces entrega el archivo al lector GGUF.

Nunca se confía en una clave pública incluida únicamente dentro del paquete. La clave privada de publicación no se almacena en Git ni en el Launcher.

## Alcance actual

Implementado en esta rama: parser del manifiesto canónico, verificación SHA-256 y verificación Ed25519 independiente. El parser ahora exige una única entrada `.gguf`.

Pendiente: parser binario GGUF en Zig, validación de cabecera/metadatos/tensores, herramienta de empaquetado y firma, raíz pública oficial y conexión con NVB Launcher/runtime.

## Referencias técnicas

La implementación debe seguir la especificación pública GGUF del proyecto llama.cpp como referencia del formato de archivo, sin incorporar llama.cpp como dependencia del runtime. GGUF es un formato abierto que evoluciona; el lector debe declarar explícitamente las versiones y arquitecturas que soporta y rechazar las desconocidas.
