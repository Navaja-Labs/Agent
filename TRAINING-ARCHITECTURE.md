# NVB Trainer — Arquitectura técnica inicial

## 1. Separación de responsabilidades

NVB Trainer será el sistema de entrenamiento. El runtime Zig de NVB será el
sistema de inferencia. Compartirán especificaciones de arquitectura y
formatos documentados, pero no se confundirá un checkpoint de entrenamiento
con un GGUF listo para inferencia.

## 2. Capas previstas

```
CLI / configuración de experimento
              |
       Experiment Runner
              |
    Dataset + Batch Pipeline
              |
       Model Definition
              |
       Tensor Operations
              |
     Autodiff / Gradients
              |
       Optimizers (SGD/Adam)
              |
       Checkpoint Manager
              |
       Metrics / Resource Monitor
```

## 3. Principios del núcleo numérico

- Las dimensiones y el número de elementos deben validarse antes de reservar
  memoria o ejecutar operaciones.
- Los tamaños se calcularán con comprobación de overflow.
- La propiedad y liberación de memoria deben ser explícitas.
- Las operaciones deben devolver errores; no ocultar fallos con resultados
  parciales.
- Las pruebas deben incluir casos pequeños con resultados calculables a mano.
- La precisión numérica inicial será f32; otras precisiones se añadirán solo
  con pruebas y mediciones.

## 4. Diferenciación automática

La primera implementación será reverse-mode autodiff para grafos pequeños.
Cada operación que participe en el grafo definirá cómo propagar gradientes.
Los gradientes se acumularán de forma determinista.

La corrección se comprobará comparando gradientes analíticos con diferencias
finitas en funciones pequeñas. No se considerará terminado por el simple
hecho de compilar.

## 5. Reproducibilidad

Cada experimento deberá registrar:

- semilla aleatoria;
- arquitectura y sus dimensiones;
- tokenizer y versión del vocabulario, cuando aplique;
- identificador y procedencia del dataset;
- hiperparámetros;
- versión de NVB Trainer y versión de Zig;
- estado del optimizador y número de pasos.

Reanudar un checkpoint debe restaurar también el estado del optimizador y el
generador aleatorio, no solamente los pesos.

## 6. Datos y entrenamiento responsable

Solo se usarán conjuntos de datos cuya procedencia y condiciones de uso
puedan documentarse. Se mantendrá un registro de fuentes, licencias, filtros
y transformaciones.

## 7. Recursos

La carga de datos será incremental. El tamaño de batch y las dimensiones del
modelo tendrán límites configurables. El monitor reportará consumo observado;
no prometerá que un límite de RAM sea estricto hasta que las asignaciones del
proceso estén controladas y probadas.

## 8. Exportación

El checkpoint nativo será la fuente de verdad durante el entrenamiento.
GGUF será una exportación posterior para inferencia. La exportación requiere
una arquitectura identificada y un mapeo validado de tensores y metadatos.
