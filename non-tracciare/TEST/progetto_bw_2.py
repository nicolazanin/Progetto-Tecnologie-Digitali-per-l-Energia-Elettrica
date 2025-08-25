import numpy as np
from scipy.signal import iirfilter as iir 
from scipy.signal import filtfilt, lfilter, freqz
import matplotlib.pyplot as plt

# Leggi i dati dal file
data = np.loadtxt('progetto_td/PROV_A1.DAT')
#data = np.loadtxt('progetto_td/PROV_A1 copy.DAT')
#data = np.loadtxt('dati_test.DAT')

n_data = len(data)


# Definire le specifiche del filtro
Delta = 30 / 1e6 # Periodo di campionamento in secondi (30 microsecondi convertiti in secondi)
print(Delta)
fc = 1 / Delta  # Tempo di campionamento di 30 micro-secondi
print(fc)

cutoff = 70 # Frequenza di taglio superiore - 3dB a 70 Hz
start_freq = 2000  # Frequenza di inizio di banda oscura a 2 kHz

# Calcoliamo i valori di tempo per ogni campione
t = [k * Delta for k in range(len(data))]

# Calcola la frequenza di Nyquist
nyquist = 0.5 * fc

# Calcola la frequenza di taglio normalizzata
normal_cutoff = cutoff / nyquist

# Ordine del filtro necessario
N = 2

Wn = normal_cutoff

# Calcola i coefficienti del filtro
b, a = iir(N, cutoff, rp=None, rs=None, btype='lowpass', analog=False, ftype='butter', output='ba',fs=fc)
print(a)
print(b)
z,p,k = iir(N, cutoff, rp=None, rs=None, btype='lowpass', analog=False, ftype='butter', output='zpk',fs=fc)
print(z)
print(p)
print(k)


# Applica il filtro ai dati
filtered_data = lfilter(b, a, data)

# Plot dei dati originali e dei dati filtrati
plt.figure(figsize=(10, 6))
plt.plot(t, data, 'b', alpha=0.5, label='Dati originali')
plt.plot(t, filtered_data, 'r', label='Dati filtrati')
plt.title('Filtro Passa-Basso di Butterworth')
plt.xlabel('Tempo [s]')
plt.ylabel('Ampiezza')
plt.legend()
plt.grid(True)
plt.show()

w, h = freqz(b, a, worN=8000)
# Plot della risposta in frequenza del filtro
plt.figure(figsize=(10, 6))
plt.plot(nyquist * w / np.pi, np.abs(h), 'b')
plt.plot([0, nyquist], [np.sqrt(0.5), np.sqrt(0.5)], color='r',linestyle='--', label='sqrt(0.5)')
plt.axvline(x=cutoff, color='r', linestyle='--', label='Retta verticale')
plt.title('Risposta in Frequenza del Filtro Passa-Basso di Butterworth')
plt.xlim(0,2200)
plt.xlabel('Frequenza [Hz]')
plt.ylabel('Gain')
plt.grid(True)
plt.show()

db_gain = 20 * np.log10(abs(h))
# Plot della risposta in frequenza del filtro in dB
plt.figure(figsize=(10, 6))
plt.plot(nyquist * w / np.pi, db_gain, 'b')
plt.plot([0, nyquist], [-3, -3], color='r',linestyle='--', label='sqrt(-3 [dB])')
plt.axvline(x=cutoff, color='r', linestyle='--', label='Retta verticale')
plt.xlim(0,2200)
plt.ylim(-100, 1)
plt.title('Risposta in Frequenza del Filtro Passa-Basso di Butterworth (dB)')
plt.xlabel('Frequenza [Hz]')
plt.ylabel('Guadagno [dB]')
plt.grid(True)
plt.show()

# Calcola la FFT dei dati non filtrati
fft_data = np.fft.fft(data)
freq_data = np.fft.fftfreq(len(data), d=1/fc)

# Calcola la FFT dei dati filtrati
fft_filtered_data = np.fft.fft(filtered_data)
freq_filtered_data = np.fft.fftfreq(len(filtered_data), d=1/fc)

# Plot delle FFT
plt.figure(figsize=(12, 8))

# FFT dei dati non filtrati
plt.subplot(2, 1, 1)
plt.plot(freq_data[:len(freq_data)//2], np.abs(fft_data)[:len(fft_data)//2], 'b')
plt.xlim(0,2200)
plt.title('FFT dei Dati Non Filtrati')
plt.xlabel('Frequenza [Hz]')
plt.ylabel('Amplitude')
plt.grid(True)

# FFT dei dati filtrati
plt.subplot(2, 1, 2)
plt.plot(freq_filtered_data[:len(freq_filtered_data)//2], np.abs(fft_filtered_data)[:len(fft_filtered_data)//2], 'r')
plt.xlim(0,2200)
plt.title('FFT dei Dati Filtrati')
plt.xlabel('Frequenza [Hz]')
plt.ylabel('Amplitude')
plt.grid(True)

plt.tight_layout()
plt.show()