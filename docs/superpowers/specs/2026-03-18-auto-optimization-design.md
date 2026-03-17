# Auto-Optimizacion Nocturna con Optuna

## Resumen

Modulo `bot/optimizer.py` que cada noche (3:00 AM UTC) ejecuta 300 trials de optimizacion bayesiana (Optuna) sobre los ultimos 90 dias de velas 15M de ETHUSDT. Encuentra la mejor combinacion de ~25 parametros de estrategia usando walk-forward validation y reemplaza la config activa si supera a la actual. El bot no se detiene durante la optimizacion.

## Arquitectura

### Nuevo modulo: `bot/optimizer.py`

Clase `AutoOptimizer` con:
- `run_optimization()` — orquesta el flujo completo
- `_objective(trial)` — funcion objetivo para Optuna (1 backtest por trial)
- `_download_fresh_candles()` — descarga 90 dias de velas desde Bitunix API
- `_apply_config(params)` — escribe nueva config y recarga en caliente
- `_save_config_history(old, new)` — versiona config anterior
- `_notify_results(old_metrics, new_metrics, params)` — Telegram con antes/despues

### Integracion con main_bot.py

En el loop principal (cada 30s):
1. `check_optimization_time()` verifica si son las 3:00 AM UTC y no se ha optimizado hoy
2. Si es hora, lanza `AutoOptimizer.run_optimization()` en un `threading.Thread`
3. El bot sigue operando normalmente mientras optimiza
4. Al terminar, el thread actualiza los parametros en memoria (hot-reload)
5. Flag `last_optimization_date` evita re-ejecucion el mismo dia

### Persistencia

- **Optuna study:** `data/optuna_study.db` (SQLite). Acumula conocimiento de todas las noches anteriores
- **Config history:** `configs/history/YYYY-MM-DD_HHmm.py` — snapshot antes de cada cambio
- **Config activa:** `bot/config.py` se sobrescribe con los nuevos valores

## Parametros a Optimizar (~25)

### SL/TP (nucleo)
| Parametro | Tipo | Rango |
|---|---|---|
| ATR_SL_MULTIPLIER | float | [1.0, 5.0] |
| ATR_TP1_MULTIPLIER | float | [0.5, 4.0] |

### Leverage y sizing
| Parametro | Tipo | Rango |
|---|---|---|
| LEVERAGE | int | [1, 10] |
| MIN_RR_RATIO | float | [0.1, 1.0] |

### Umbrales de senal
| Parametro | Tipo | Rango |
|---|---|---|
| MIN_SIGNAL_SCORE | float | [4.0, 10.0] |
| WEIGHT_EMA_ALIGNMENT | float | [0.0, 2.0] |
| WEIGHT_ADX | float | [0.0, 2.0] |
| WEIGHT_EMA_SLOPE | float | [0.0, 2.0] |
| WEIGHT_PRICE_VS_EMA | float | [0.0, 2.0] |
| WEIGHT_MACD | float | [0.0, 2.0] |
| WEIGHT_RSI | float | [0.0, 2.0] |
| WEIGHT_BOLLINGER | float | [0.0, 2.0] |
| WEIGHT_RSI_DIVERGENCE | float | [0.0, 2.0] |
| WEIGHT_BOS | float | [0.0, 2.0] |
| WEIGHT_STOCHRSI | float | [0.0, 2.0] |
| WEIGHT_EMA_PULLBACK | float | [0.0, 2.0] |
| WEIGHT_VWAP | float | [0.0, 2.0] |
| WEIGHT_ORDER_BLOCKS | float | [0.0, 2.0] |

### Filtros de tiempo
| Parametro | Tipo | Rango |
|---|---|---|
| SKIP_MONDAY | bool | true/false |
| SKIP_TUESDAY | bool | true/false |
| SKIP_WEDNESDAY | bool | true/false |
| SKIP_THURSDAY | bool | true/false |
| SKIP_FRIDAY | bool | true/false |
| SKIP_SATURDAY | bool | true/false |
| SKIP_SUNDAY | bool | true/false |

### Timeframes
| Parametro | Tipo | Opciones |
|---|---|---|
| TREND_TF | categorical | ["1H", "4H"] |
| CONFIRM_TF | categorical | ["30M", "1H"] |
| ENTRY_TF | categorical | ["5M", "15M", "30M"] |

## Metrica Objetivo

```python
score = total_return * (win_rate / 100) * (1 - max_drawdown)
```

Donde:
- `total_return` = retorno total como multiplicador (ej: 3.26 para +326%)
- `win_rate` = porcentaje de trades ganadores (0-100)
- `max_drawdown` = maximo drawdown como fraccion (0-1)

Esto penaliza configs con alto drawdown aunque tengan alto retorno, y premia consistencia (win rate alto).

## Validacion Walk-Forward

Los 90 dias de datos se dividen:
- **Entrenamiento (70 dias):** Optuna optimiza sobre estos datos
- **Validacion (20 dias):** La config ganadora se testea aqui

La metrica de validacion es la que decide si se aplica o no. Esto protege contra overfitting.

### Reglas de aplicacion
- La config nueva solo reemplaza la actual si su **score de validacion** es estrictamente superior
- Si genera menos de **15 trades** en validacion, se descarta (muestra insuficiente)
- Si ninguna config supera la actual, no cambia nada

## Flujo Nocturno Detallado

```
3:00 AM UTC — check_optimization_time() detecta que es hora
    |
    v
Thread separado lanzado (bot sigue operando)
    |
    v
1. Descargar 90 dias de velas 15M desde Bitunix API
    |
    v
2. Dividir datos: 70 dias train + 20 dias validation
    |
    v
3. Crear/cargar Optuna study desde data/optuna_study.db
    |
    v
4. Ejecutar 300 trials:
   - Optuna sugiere parametros
   - Backtester corre con esos parametros sobre datos train
   - Retorna score al study
    |
    v
5. Mejor trial → correr backtest en datos validation
    |
    v
6. Comparar score validacion vs config actual:
   - Si mejor Y >= 15 trades → aplicar
   - Si no → mantener config actual
    |
    v
7. Si aplica:
   - Guardar config anterior en configs/history/
   - Sobrescribir bot/config.py
   - Recargar parametros en memoria (hot-reload)
    |
    v
8. Notificar por Telegram (cambios o "sin cambios")
```

## Modificaciones a Modulos Existentes

### bot/config.py
Anadir parametros de pesos de indicadores (WEIGHT_*) con valores por defecto = 1.0.
Anadir funcion `reload_config()` para hot-reload.

### bot/strategy.py
Modificar el scoring para usar pesos configurables en vez de +1 fijo por indicador.
Aceptar timeframes dinamicos.

### bot/backtester.py
Refactorizar para aceptar parametros como diccionario externo (override de config.py).
Debe poder correr con un subset de datos (date range).

### bot/main_bot.py
Anadir `check_optimization_time()` en el loop principal.
Anadir logica de thread para optimizacion.
Anadir hot-reload de config tras optimizacion.

### bot/telegram_notifier.py
Anadir metodo `notify_optimization_result()` con formato antes/despues.

## Dependencias Nuevas

- `optuna` — motor de optimizacion bayesiana
- (SQLite ya viene con Python, no necesita instalacion)

## Estructura de Archivos

```
bot/
  optimizer.py          (NUEVO - 300-400 lineas)
  config.py             (MODIFICADO - reload + weights)
  strategy.py           (MODIFICADO - pesos dinamicos)
  backtester.py         (MODIFICADO - params externos)
  main_bot.py           (MODIFICADO - trigger nocturno)
  telegram_notifier.py  (MODIFICADO - notif optimizacion)

configs/
  history/              (NUEVO - directorio para snapshots)

data/
  optuna_study.db       (NUEVO - creado automaticamente)
```

## Notificacion Telegram

```
🧬 AUTO-OPTIMIZACION COMPLETADA
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

📊 Backtest (90d, 300 trials):
   Retorno: +326% -> +385%
   WR: 76.1% -> 79.3%
   MaxDD: 28.1% -> 22.5%
   Score: 1.78 -> 2.34

🔧 Cambios aplicados:
   SL: 2.5 ATR -> 2.3 ATR
   TP: 1.3 ATR -> 1.5 ATR
   Leverage: 3x -> 3x (sin cambio)
   Skip: [Lun] -> [Lun, Mie]
   Score min: 7.0 -> 7.5
   Pesos: EMA 1.0->1.5, ADX 1.0->0.8, ...

📁 Config anterior guardada en:
   configs/history/2026-03-18_0300.py
```

Si no cambia:
```
🧬 OPTIMIZACION NOCTURNA
━━━━━━━━━━━━━━━━━━━━━━━━

✅ Config actual sigue siendo optima
   Score actual: 1.78
   Mejor encontrado: 1.65
   Sin cambios aplicados
```
