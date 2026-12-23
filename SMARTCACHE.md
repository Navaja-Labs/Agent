# NVB SmartCache Scheduler

## Objetivo

SmartCache es un planificador de acceso a memoria para el runtime NVB. Organiza los bloques de trabajo para mejorar la reutilización de datos y la localidad espacial/temporal en las cachés L1, L2 y L3.

## Límite de hardware

El contenido real de L1/L2/L3 lo administra automáticamente la CPU. SmartCache no puede reservar esas cachés, decidir exactamente qué líneas permanecen dentro ni vaciarlas manualmente. No ejecutará instrucciones de flush como estrategia normal.

## Primera implementación

`src/runtime/smart_cache.zig` define:

- `CacheInfo`: topología conocida o valores conservadores de respaldo.
- `makePlan`: calcula objetivos de tamaño para tiles L1, conjunto de trabajo L2 y presupuesto de reutilización L3.
- `temporaryBudgetBytes`: limita el conjunto temporal recomendado para una operación.
- Pruebas unitarias para fallback, alineación por tamaño de elemento y límites del presupuesto.

Estos tamaños son objetivos de planificación, no asignaciones automáticas ni garantías de residencia en caché.

## Próximas etapas

1. Detectar topología real por sistema operativo (Linux sysfs y CPUID cuando corresponda).
2. Conectar el planificador a kernels de operaciones tensoriales y matmul por bloques.
3. Medir rendimiento con benchmarks reproducibles y comparar contra una ruta sin SmartCache.
4. Ajustar dinámicamente según CPU, número de hilos y presión de memoria.
5. Coordinar buffers temporales con el gestor de memoria y conservar KV cache solo mientras el contexto la necesite.

El planificador debe usar fallback seguro si la detección falla. No debe reservar memoria sin uso ni asumir que un modelo completo cabe en la caché del procesador.
