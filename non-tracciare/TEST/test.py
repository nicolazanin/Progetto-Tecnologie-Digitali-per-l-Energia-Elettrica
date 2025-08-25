n = 10  # Numero di campioni
Delta = 30 / 1e6  # Periodo di campionamento in secondi (30 microsecondi convertiti in secondi)

# Calcoliamo i valori di tempo per ogni campione
tempi = [k * Delta for k in range(n)]

# Stampiamo i valori di tempo per ogni campione
for k, tempo in enumerate(tempi):
    print(f"Campionamento {k+1}: Tempo = {tempo} secondi")



