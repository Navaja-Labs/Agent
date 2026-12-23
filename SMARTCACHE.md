# NVB SmartCache Scheduler

## Objetivo

SmartCache es un planificador de acceso a memoria para el runtime NVB. Organiza los bloques de trabajo para mejorar la reutilización de datos y la localidad espacial/temporal en L1, L2 y L3.

## Detección multiplataforma

`src/runtime/cache_detect.zig` obtiene la topología de caché en:

- **Linux:** lee los descriptores de `/sys/devices/system/cpu/cpu0/cache/` (nivel, tipo y tamaño).
- **Windows 10/11:** consulta `GetLogicalProcessorInformation` de Windows para obtener los descriptores de caché.
- **Otros casos o fallos:** usa tamaños conservadores y detecta el número de procesadores lógicos cuando el sistema lo permite.

La detección informa su fuente y el número de procesadores lógicos. Si no se puede leer la topología, NVB continúa con fallback en lugar de detenerse.

## Límite de hardware

El contenido real de L1/L2/L3 lo administra automáticamente la CPU. SmartCache no puede reservar esas cachés, decidir exactamente qué líneas permanecen dentro ni vaciarlas manualmente. No ejecuta instrucciones de flush como estrategia normal.

## Planificación

`src/runtime/smart_cache.zig` define:

- `CacheInfo`: topología detectada o valores conservadores de respaldo.
- `makePlan`: objetivos de tamaño para tiles L1, conjunto de trabajo L2 y presupuesto de reutilización L3.
- `temporaryBudgetBytes`: límite recomendado para el conjunto temporal de una operación.

Estos tamaños son objetivos de planificación, no asignaciones automáticas ni garantías de residencia en caché. El siguiente paso de integración será aplicarlos a kernels tensoriales y multiplicación de matrices por bloques.

## Pruebas

`zig build test` incluye pruebas de SmartCache y del parser de tamaños de caché. Se deben ejecutar en Linux y también compilar/probar para Windows x86_64 antes de publicar binarios.

## Próximas etapas

1. Validar la detección en máquinas Intel y AMD de Windows y Linux.
2. Conectar el planificador a kernels tensoriales y matmul por bloques.
3. Medir rendimiento con benchmarks reproducibles y comparar con una ruta sin SmartCache.
4. Ajustar dinámicamente según CPU, hilos y presión de memoria.
5. Coordinar buffers temporales con el gestor de memoria y conservar KV cache solo mientras el contexto la necesite.

SmartCache no debe reservar memoria sin uso ni asumir que un modelo completo cabe en la caché del procesador.
