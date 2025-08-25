import numpy as np

# Impostazioni del segnale
Delta = 30e-6  # Intervallo di campionamento (30 microsecondi)
f_signal = 65  # Frequenza del segnale sinusoidale (Hz)
amplitude = 1  # Amplitude del segnale sinusoidale
rumore_std = 0.1  # Deviazione standard del rumore bianco gaussiano

# Numero di campioni
n = int(1 / Delta)

# Creazione dell'asse temporale
t = np.arange(n) * Delta

# Generazione del segnale sinusoidale
signal = amplitude * np.sin(2 * np.pi * f_signal * t)

# Generazione del rumore bianco gaussiano
noise = np.random.normal(0, rumore_std, n)

# Aggiunta del rumore al segnale sinusoidale
signal_with_noise = signal + noise

# Salvataggio dei dati su file
with open('dati_test.DAT', 'w') as file:
    for sample in signal_with_noise:
        file.write(f"{sample}\n")
