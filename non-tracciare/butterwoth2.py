import numpy as np
import math
from scipy.signal import lfilter, freqz, butter, tf2zpk, sosfreqz
import matplotlib.pyplot as plt

data = np.loadtxt('progetto_td/PROV_A1.DAT') # Caricamento dati

#----- DATI DI PROGETTO -----
Delta = 30 / 1e6 # Periodo di campionamento in secondi (30 microsecondi convertiti in secondi)
fs = 1 / Delta  # Frequenza di campionamento
cutoff_freq = 70 # Frequenza di taglio superiore - 3dB a 70 Hz
cutoff_gain_db = -3 
bo_freq = 2000  # Frequenza di inizio di banda oscura -30dB a 2 kHz
bo_gain_db = -30
#----------------------------

#----- CALCOLI -----
# Frequenza di Nyquist
nyquist = 0.5 * fs

# Valori di tempo
t = np.arange(len(data)) * Delta

def calc_gain(gain_db):
    gain = (10**(gain_db / 20))**2
    return gain

def calc_fa(freq_normal, k):
    analog_freq = k * np.tan(np.pi * freq_normal)
    return analog_freq

#----- CALCOLO ORDINE DEL FILTRO (N) -----
k = 2 / Delta # Costante della trasformata bilineare

# Frequenze analogiche
cutoff_omega = calc_fa(cutoff_freq / nyquist, k)
bo_omega = calc_fa(bo_freq / nyquist, k)

# Conversione da dB
cutoff_gain = calc_gain(cutoff_gain_db)
bo_gain = calc_gain(bo_gain_db)

# N ottenuto arrotondando per eccesso (ceil)
N = math.ceil(0.5*(np.log10(((1 / bo_gain) - 1) / ((1 / cutoff_gain) - 1)) / np.log10(bo_omega / cutoff_omega)))
print('Ordine del filtro: ', N)

#----- FILTRO BUTTERWORTH ------
sos = butter(N=N, Wn=cutoff_freq, btype='low', analog=False, fs=fs, output='sos') # Second-order sections (SOS) format
# Dati filtrati (convoluzione)
filtered_data = lfilter(sos, data) 

# Risposta in frequenza
w, h = sosfreqz(sos, worN=8000) 
gd = -np.diff(np.unwrap(np.angle(h))) / np.diff(w)  # Group delay (numerical derivative of phase)
gd = np.append(gd, gd[-1])  # Extend to match the length of w

# Zeri e poli di W(z)
zeros, poles, _ = tf2zpk(sos)


# ----- GRAFICI -----
# Plot dei dati originali e dei dati filtrati
plt.figure(figsize=(10, 6))
plt.plot(t, data, 'b', alpha=0.5, label='Dati originali')
plt.plot(t, filtered_data, 'r', label='Dati filtrati')
plt.title('Filtro Passa-Basso di Butterworth')
plt.xlabel('Tempo [s]')
plt.ylabel('Ampiezza')
plt.legend()
plt.grid(True)

# Plot della risposta in frequenza del filtro
plt.figure(figsize=(10, 6))
plt.plot(nyquist * w / np.pi, np.abs(h), 'b', label='Magnitude')
plt.plot(nyquist * w[:-1] / np.pi, gd, 'g', label='Group delay')
plt.axvline(x=cutoff_freq, color='r', linestyle='--', label='Cutoff frequency')
plt.title('Risposta in Frequenza del Filtro Passa-Basso di Butterworth')
plt.xlabel('Frequenza [Hz]')
plt.ylabel('Magnitude / Delay')
plt.legend()
plt.grid(True)

# Plot poli e zeri nel piano complesso
plt.figure(figsize=(6, 6))
plt.plot(np.real(poles), np.imag(poles), 'rx', label='Poli')
plt.plot(np.real(zeros), np.imag(zeros), 'bo', label='Zeri')
theta = np.linspace(0, 2 * np.pi, 100)
plt.plot(np.cos(theta), np.sin(theta), color='black', linestyle='--', linewidth=1)
plt.xlabel('Parte Reale')
plt.ylabel('Parte Immaginaria')
plt.title('Poli e Zeri nel piano z')
plt.grid(True)
plt.legend()
plt.axis('equal')

# Mostra i grafici
plt.show()
