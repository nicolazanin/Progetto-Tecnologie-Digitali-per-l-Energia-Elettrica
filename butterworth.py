import numpy as np
import math
from scipy.signal import lfilter, freqz, butter, tf2zpk
import matplotlib.pyplot as plt
import cmath

data = np.loadtxt('PROV_A1.DAT') # Caricamento dati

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
print('nyquist: ', nyquist)

# Calcolo le frequenze di taglio e banda oscura normalizzate
normal_cutoff = cutoff_freq / nyquist
normal_bo = bo_freq / nyquist

# Valori di tempo
t = [kk * Delta for kk in range(len(data))]

def calc_gain(gain_db): # Conversione da dB
    gain = (10**(gain_db / 20))
    return gain

def calc_fa(freq_normal, k):
    analog_freq = k*np.tan(np.pi*freq_normal)
    return analog_freq

#-------------------

#----- CALCOLO ORDINE DEL FILTRO (N) -----

k = 2 / Delta # Costante della trasformata bilineare

# Frequenze analogiche
cutoff_omega = calc_fa(normal_cutoff, k)
bo_omega = calc_fa(normal_bo, k)
print('cutoff analogica: ', cutoff_omega, 'banda oscura analogica: ', bo_omega)

# Conversione da dB
cutoff_gain = calc_gain(cutoff_gain_db)
bo_gain = calc_gain(bo_gain_db)
print('cutoff gain: ', cutoff_gain, 'banda oscura gain: ', bo_gain)

# N ottenuto arrotondando per eccesso (ceil)
N = (0.5*(np.log10(((10**(np.abs(bo_gain_db)/10)) - 1) /
                             ((10**(np.abs(cutoff_gain_db)/10)) - 1)) / np.log10(bo_omega / cutoff_omega)))
print(N)
N = math.ceil(N)
print('Ordine del filtro: ', N)

#------------------------------------------

#----- FILTRO BUTTERWORTH ------

b, a = butter(N=N, Wn=cutoff_freq, btype='low', analog=False, fs=fs, output='ba') # Filtro ottenuto con traformazione bilineare (Tustin)
numerator = b  # Coefficienti del numeratore W(z)
denominator = a  # Coefficienti del denominatore W(z)
print('numerator: ', numerator)
print('denominator: ', denominator)

# Dati filtrati (convoluzione)
filtered_data = lfilter(b, a, data) 

# Risposta in frequenza
w, h = freqz(b, a, worN=8000) 
db_gain = 20 * np.log10(abs(h)) # Ampiezza di H(z) in dB
phase_response = np.angle(h) # Fase di H(z)

# Zeri e poli di W(z)
zeros, poles, _ = tf2zpk(numerator, denominator)
poles_2 = [cmath.polar(jj) for jj in poles]
print('poli: ', poles, 'zeri: ',zeros)
print('poli 2: ', poles_2)
#-------------------------------

#----- FFT -----

# Calcola la FFT dei dati non filtrati
fft_data = np.fft.fft(data)
freq_data = np.fft.fftfreq(len(data), d=Delta)

# Calcola la FFT dei dati filtrati
fft_filtered_data = np.fft.fft(filtered_data)
freq_filtered_data = np.fft.fftfreq(len(filtered_data), d=Delta)

#----------------

#----- FDT 3D -----

x = np.linspace(-2, 2, 500)  # Parte reale
y = np.linspace(-2, 2, 500)  # Parte immaginaria
X, Y = np.meshgrid(x, y) # Griglia nel piano complesso
Z = X + 1j * Y

# Calcolo FDT in ogni punto della griglia nel piano complesso
numerator_eval = np.polyval(numerator, Z)
denominator_eval = np.polyval(denominator, Z)
transfer_function = numerator_eval / denominator_eval
magnitude_dB = 20 * np.log10(np.abs(transfer_function))

#-------------------

#----- RITARDO DI FASE E DI GRUPPO -----

# Calcolo del ritardo di fase e di gruppo 
pd = -np.unwrap(np.angle(h[1:])) / w[1:]
gd = -np.gradient(np.unwrap(np.angle(h[1:])), w[1:])

#---------------------------------------



#----- GRAFICI -----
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
plt.plot(nyquist * w / np.pi, np.abs(h), 'b')
plt.plot([0, nyquist], [np.sqrt(0.5), np.sqrt(0.5)], color='r', linestyle='--', label='sqrt(0.5)')
plt.axvline(x=cutoff_freq, color='r', linestyle='--', label='Retta verticale')
plt.title('Risposta in Frequenza del Filtro Passa-Basso di Butterworth')
plt.xlim(0, 1000)
plt.xlabel('Frequenza [Hz]')
plt.ylabel('Gain')
plt.grid(True)

# Plot della risposta in frequenza dell'ampiezza in dB
plt.figure(figsize=(10, 6))
plt.plot(nyquist * w / np.pi, db_gain, 'b')
plt.plot([0, nyquist], [-3, -3], color='r', linestyle='--', label='sqrt(-3 [dB])')
plt.title('Risposta in Frequenza del Filtro Passa-Basso di Butterworth (dB)')
plt.xlabel('Frequenza [Hz]')
plt.xlim(0, 1000)
plt.ylabel('Guadagno [dB]')
plt.grid(True)

# Plot della risposta in frequenza della fase
plt.figure(figsize=(10, 6))
plt.plot(nyquist * w / np.pi, phase_response, 'b')
plt.title('Risposta in Frequenza della Fase del Filtro Passa-Basso di Butterworth')
plt.xlabel('Frequenza [Hz]')
plt.xlim(0, 1000)
plt.ylabel('Fase [radianti]')
plt.grid(True)

# Plot del ritardo di fase e del gruppo 
plt.figure(figsize=(10, 6))
plt.plot(nyquist * w[1:] / np.pi, gd, 'b', label='Ritardo di gruppo')
plt.plot(nyquist * w[1:] / np.pi, pd, 'r', label='Ritardo di fase')
plt.axvline(x=cutoff_freq, color='r', linestyle='--', label='Banda del segnale')
plt.title('Ritardo di fase e ritardo di gruppo')
plt.xlabel('Frequenza [Hz]')
plt.xlim(0, 1000)
plt.ylabel('ritardo [campioni]')
plt.legend()
plt.grid(True)

# Plot delle FFT
plt.figure(figsize=(10, 8))
# FFT dei dati
plt.subplot(2, 1, 1)
plt.stem(freq_data[:len(freq_data) // 2], np.abs(fft_data)[:len(fft_data) // 2], 'b')
plt.xlim(0, 2000)
plt.title('FFT dei Dati Non Filtrati')
plt.xlabel('Frequenza [Hz]')
plt.ylabel('Ampiezza')
plt.grid(True)
# FFT dei dati filtrati
plt.subplot(2, 1, 2)
plt.stem(freq_filtered_data[:len(freq_filtered_data) // 2], np.abs(fft_filtered_data)[:len(fft_filtered_data) // 2], 'r')
plt.xlim(0, 2000)
plt.title('FFT dei Dati Filtrati')
plt.xlabel('Frequenza [Hz]')
plt.ylabel('Ampiezza')
plt.grid(True)
plt.tight_layout()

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

# Plot della ampiezza in dB della FDT 3D
fig = plt.figure(figsize=(10, 6))
ax = fig.add_subplot(111, projection='3d')
surf = ax.plot_surface(X, Y, magnitude_dB, cmap='viridis')
fig.colorbar(surf, ax=ax, shrink=0.5, aspect=5)
ax.set_xlabel('Re')
ax.set_ylabel('Im')
ax.set_zlabel('Ampiezza [dB]')
ax.set_title('Ampiezza nel piano complesso')

# Ampiezza e Fase
plt.figure(figsize=(10, 8))
# Ampiezza
plt.subplot(2, 1, 1)
plt.semilogx(nyquist * w / np.pi, db_gain, 'b')
plt.plot([0, nyquist], [-3, -3], color='r', linestyle='--', label='-3 [dB]')
plt.axvline(x=cutoff_freq, color='r', linestyle='--', label='Frequenza di taglio')
plt.plot([0, nyquist], [-58.444, -58.444], color='b', linestyle='--', label='-3 [dB]')
plt.axvline(x=bo_freq, color='b', linestyle='--', label='Frequenza di banda oscura')
plt.xlim(1, 10000)
plt.ylim(-70, 3)
plt.title('Risposta in freqenza di ampiezza')
plt.xlabel('Frequenza [Hz]')
plt.ylabel('Ampiezza [dB]')
plt.grid(True)
# Fase
plt.subplot(2, 1, 2)
plt.semilogx(nyquist * w / np.pi, phase_response*180/np.pi, 'r')
plt.xlim(1, 10000)
plt.title('Risposta in freqenza di fase')
plt.xlabel('Frequenza [Hz]')
plt.ylabel('Fase [°]')
plt.grid(True)
plt.tight_layout()

#'''''

plt.figure(figsize=(10, 6))
plt.plot(t, data, 'b', alpha=0.5, label='Dati originali')
plt.plot(t, filtered_data, 'r', label='Dati filtrati')
plt.grid(False)

# Mostra i grafici

# Ritardo campioni
plt.figure(figsize=(10, 6))
plt.plot(data, 'b', label='Dati originali')
plt.plot(filtered_data, 'r', label='Dati filtrati')
plt.plot([160,160],[-3,3], linestyle='--', linewidth=2.3, color='b', label='campione n° 160 dati originali')
plt.plot([274,274],[-3,3], linestyle='--', linewidth=2.3, color='r',label='campione n° 274 dati filtrati')
plt.xlim(154, 280)
plt.ylim(0.2, 1.1)
plt.title('Filtro Passa-Basso di Butterworth')
plt.xlabel('Campioni')
plt.ylabel('Ampiezza')
plt.legend()
plt.grid(True)

plt.show()