import sys
sys.path.insert(0, 'src')

from inferencia import inferir_talhao_data

r = inferir_talhao_data('grao_40', '2026-01-06')

print("=" * 50)
print(f"Talhao          : {r['talhao']}")
print(f"Data            : {r['data']}")
print(f"Fase fenologica : {r['fase_fenologica']}")
print(f"NDVI medio      : {r['ndvi_medio']}")
print(f"NDVI minimo     : {r['ndvi_min']}")
print(f"NDVI maximo     : {r['ndvi_max']}")
print(f"Pixels talhao   : {r['pixels_talhao']}")
print(f"Pixels anomalos : {r['pixels_anomalos']}")
print(f"Percentual      : {r['pct_anomalia']}%")
print(f"Desvio anomalias: {r['desvio_medio_anomalias']:.3f} sigma")
print("=" * 50)
