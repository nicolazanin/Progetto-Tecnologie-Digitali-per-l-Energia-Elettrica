import numpy as np
import matplotlib.pyplot as plt

# Generiamo un segnale di prova (ad esempio, una sinusoide)
fs = 1000  # Frequenza di campionamento (Hz)
f_signal = 50  # Frequenza del segnale (Hz)
t = np.linspace(0, 1, fs, endpoint=False)  # Asse temporale
signal = np.sin(2 * np.pi * f_signal * t)  # Segnale di prova (sinusoide)

# Definiamo una finestra coerente (ad esempio, finestra di Hamming)
window = np.hamming(len(signal))

# Applichiamo la finestra al segnale
windowed_signal = signal * window

# Calcoliamo la trasformata di Fourier del segnale non finestrato e finestrato
fft_signal = np.fft.fft(signal)
fft_windowed_signal = np.fft.fft(windowed_signal)

# Calcoliamo le frequenze corrispondenti alla trasformata di Fourier
freqs = np.fft.fftfreq(len(signal), 1/fs)

# Plot dei segnali e delle loro trasformate di Fourier
plt.figure(figsize=(12, 8))

plt.subplot(2, 2, 1)
plt.plot(t, signal)
plt.title('Segnale originale')
plt.xlabel('Tempo [s]')
plt.ylabel('Amplitude')

plt.subplot(2, 2, 2)
plt.plot(t, windowed_signal)
plt.title('Segnale finestrato')
plt.xlabel('Tempo [s]')
plt.ylabel('Amplitude')

plt.subplot(2, 2, 3)
plt.plot(freqs, np.abs(fft_signal))
plt.title('Spettro del segnale originale')
plt.xlabel('Frequenza [Hz]')
plt.ylabel('Amplitude')

plt.subplot(2, 2, 4)
plt.plot(freqs, np.abs(fft_windowed_signal))
plt.title('Spettro del segnale finestrato')
plt.xlabel('Frequenza [Hz]')
plt.ylabel('Amplitude')

plt.tight_layout()
plt.show()
