import numpy as np
from scipy.signal import butter, freqz
import matplotlib.pyplot as plt

# Dati
data = np.loadtxt('DATI.dat')

def butterworth_lowpass(cutoff, fs, order=5):
    nyquist = 0.5 * fs
    normal_cutoff = cutoff / nyquist
    b, a = butter(order, normal_cutoff, btype='low', analog=False)
    return b, a

def butterworth_lowpass_filter(data, cutoff, fs, order=5):
    b, a = butterworth_lowpass(cutoff, fs, order=order)
    y = filter(b, a, data)
    return y

# Impostazioni del filtro
order = 4
fs = 1000.0  # Frequenza di campionamento
cutoff = 100.0  # Frequenza di taglio

# Calcola la risposta in frequenza del filtro
b, a = butterworth_lowpass(cutoff, fs, order)
w, h = freqz(b, a, worN=8000)
plt.plot(0.5 * fs * w / np.pi, np.abs(h), 'b')
plt.plot(cutoff, 0.5 * np.sqrt(2), 'ko')
plt.axvline(cutoff, color='k')
plt.xlim(0, 0.5 * fs)
plt.title("Filtro Lowpass di Butterworth")
plt.xlabel('Frequenza [Hz]')
plt.ylabel('Ganho')
plt.grid()
plt.show()
