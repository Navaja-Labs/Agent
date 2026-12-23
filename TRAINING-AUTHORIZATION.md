# NVB Trainer — autorización de entrenamiento

## Regla de confianza

El entrenamiento de modelos reales debe pasar por `src/security/training_authorization.zig`.
No se debe exponer un camino de entrenamiento de producción que omita esta verificación.

El manifiesto firmado usa UTF-8, saltos LF y newline final. Su formato exacto es:

```text
NAVAJA-NVB-TRAINING-V1
publisher=Navaja-Labs
trainer=nvb-trainer
model=nvb-nano-q4-1b
architecture_sha256=<64 caracteres hexadecimales minúsculos>
dataset_sha256=<64 caracteres hexadecimales minúsculos>
```

La firma Ed25519 binaria de 64 bytes se entrega en un archivo separado. La firma cubre los bytes exactos del manifiesto; cambiar un solo byte invalida la autorización.

## Controles

- La clave pública raíz está compilada en el Trainer; nunca se confía en una clave pública adjunta al manifiesto.
- Solo se aceptan publisher `Navaja-Labs`, trainer `nvb-trainer` e identificadores de modelo con prefijo `nvb-`.
- El manifiesto liga la autorización al hash SHA-256 de la arquitectura y del dataset.
- `verifyPackage` es el punto de entrada recomendado: valida la firma y comprueba que los archivos locales coincidan con los hashes mediante `verifyTrainingInputs`.
- Una firma ausente, inválida o emitida por otra clave debe detener el entrenamiento.
- No se necesita Internet: manifiesto, firma, archivos y clave pública están localmente.

## Estado de la clave raíz

La clave pública oficial todavía no está provisionada. Por seguridad, el valor inicial es cero y el verificador de producción devuelve `TrustKeyNotConfigured`: falla cerrado y no acepta ninguna firma hasta que Navaja Labs establezca la misma clave pública raíz en Trainer, Launcher y runtime.

La clave privada correspondiente nunca debe guardarse en este repositorio ni distribuirse con los modelos. Debe mantenerse fuera de línea y usarse únicamente para firmar autorizaciones y manifiestos de publicación.

## Alcance actual

El ejemplo de regresión lineal de `zig build run` es una demostración sintética del optimizador; no carga un modelo ni un dataset externo y no es un entrenamiento de IA. El pipeline real de Transformers aún no está implementado. Cuando se añada, su punto de entrada deberá exigir `verify` y `verifyTrainingInputs` antes de crear o actualizar checkpoints.

Los datasets grandes deberán verificarse con SHA-256 incremental por bloques, sin cargarlos enteros en RAM, antes de habilitar el pipeline de producción.
