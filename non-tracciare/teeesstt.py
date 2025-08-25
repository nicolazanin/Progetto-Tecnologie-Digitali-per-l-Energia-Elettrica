import numpy as np

# Parametri della modulazione vettoriale
amplitude = 1.0  # Amplitude of the modulating signal
frequency = 50.0  # Frequency of the modulating signal (Hz)
phase_shift = np.pi / 4  # Phase shift of the modulating signal

# Frequenza di campionamento
sampling_frequency = 1000.0  # Hz
time = np.arange(0, 1, 1/sampling_frequency)

# Segnale modulante
modulating_signal = amplitude * np.sin(2 * np.pi * frequency * time + phase_shift)

# Segnale modulato
vector_modulation = np.zeros_like(time)

# Fattore di modulazione vettoriale
modulation_factor = 0.5

# Modulazione vettoriale
for i in range(len(time)):
    if modulating_signal[i] >= 0:
        vector_modulation[i] = modulation_factor
    else:
        vector_modulation[i] = -modulation_factor

# Plotting
import matplotlib.pyplot as plt

plt.figure(figsize=(10, 6))
plt.plot(time, modulating_signal, label='Modulating Signal')
plt.plot(time, vector_modulation, label='Vector Modulation')
plt.title('Vector Modulation')
plt.xlabel('Time (s)')
plt.ylabel('Amplitude')
plt.legend()
plt.grid(True)
plt.show()
