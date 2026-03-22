# 🚀 Propuesta de Mejora para el Bot de Trading Bitunix

Este documento detalla el funcionamiento actual del bot y las estrategias propuestas para maximizar el **PnL** (Profit and Loss) y el **WR** (Win Rate).

---

### Flujo de Ejecución

1. **Sincronización:** Descarga de velas (Klines) y cálculo de indicadores técnicos.
2. **Análisis:** La estrategia evalúa si se cumplen las condiciones de entrada.
3. **Validación:** Verifica balance, posición abierta actual y restricciones de calendario.
4. **Ejecución:** Envía orden de mercado y establece automáticamente **Take Profit (TP)** y **Stop Loss (SL)** basados en el ATR.

---

## 🚀 Estrategias para aumentar PnL y Win Rate

### 1. Optimización de Entradas (Win Rate)

* **Filtro Multi-Timeframe:** Confirmar señales de 5m con la tendencia de 1h. Si la de 1h es bajista, solo permitir señales de SELL en 5m.

### 2. Optimización de Salidas (PnL)

* **Trailing Stop Automático:** Una vez el trade esté en beneficio (ej. 1x ATR), mover el Stop Loss a precio de entrada (Break Even) y seguir el precio con un margen dinámico.
* **TP Escalonado:** Cerrar el 50% de la posición en TP1 y dejar correr el resto con un Trailing Stop para capturar movimientos grandes.

## 🛠️ Plan de Acción Recomendado

1. **Bug Fix:** Corregir el formato de los logs en `main_bot.py` para que el TP/SL no muestre `$0.00` cuando existen.
2. **Trailing Stop:** Implementar la lógica de actualización de órdenes en el exchange para asegurar ganancias.
3. **Backtesting:** Usar los datos históricos de Bitunix para validar si un filtro de tendencia de 1h realmente aumenta el Win Rate.
4. **Dashboard de Métricas:** Crear un sistema simple de registro en CSV para analizar qué días y horas son los más rentables.

### Mejoras Estructurales Basadas en la Arquitectura Actual (V3)

* **WebSockets vs REST:** Actualmente el bot hace peticiones REST cada 30 segundos. Implementar WebSockets para recibir Klines y actualizaciones de estado de órdenes (User Data Stream) reduciría la latencia a milisegundos, evitaría los Rate Limits y permitiría detectar la ejecución de los TPs/SLs instantáneamente.
* **Gestión de Estado Persistente (SQLite):** Puesto que la API de Bitunix no retorna `tpPrice` ni `slPrice` en `get_pending_positions()` (el motivo detrás de los logs de "$0.00"), introducir una tabla en SQLite (junto con Optuna) registraría el estado exacto de cada trade activo, blindando al bot frente a reinicios inesperados.
* **Reducción de Fees (Market vs Limit):** Las entradas actuales se ejecutan como `"orderType": "MARKET"` (Taker fee). Adaptar el motor para usar órdenes LIMIT compensadas (Post-Only) en los niveles de cruce de EMA o VWAP disminuiría significativamente las comisiones (~0.06% Taker a ~0.02% Maker), disparando la efectividad del interés compuesto.
* **Trailing Stop Estructural Dinámico:** Reemplazar el cálculo del Trailing Stop que depende ciegamente del ATR en TP1, por un trigger dinámico anclado a indicadores de cierre de ciclo, por ejemplo, cuando una vela cierra debajo de la EMA de 8 periodos o se cruza el Parabolic SAR en timeframe menor (15m).
* **Escalabilidad Multi-Par:** La lógica está completamente acoplada a `SYMBOL = "ETHUSDT"`. Desvincular esto para que el motor procese concurrentemente una "Whitelist" de pares (ej. `['BTCUSDT', 'SOLUSDT', 'NEARUSDT']`) mitigaría los días de mercado consolidado, permitiendo ejecutar órdenes únicamente en el activo que alcance el mayor `MIN_SIGNAL_SCORE`.

---
*Documento actualizado y generado para la optimización del Bot Bitunix V3.*
