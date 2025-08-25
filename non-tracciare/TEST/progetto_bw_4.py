import numpy as np
import math
from scipy.signal import iirfilter as iir 
from scipy.signal import filtfilt, freqz, butter, bilinear
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D

# Leggi i dati dal file
data = np.loadtxt('progetto_td/PROV_A1.DAT')

# Definire le specifiche del filtro
Delta = 30 / 1e6 # Periodo di campionamento in secondi (30 microsecondi convertiti in secondi)
k = 2 / Delta
fc = 1 / Delta  # Tempo di campionamento di 30 micro-secondi

cutoff_freq = 70 # Frequenza di taglio superiore - 3dB a 70 Hz
bo_freq = 2000  # Frequenza di inizio di banda oscura a 2 kHz

# Calcoliamo i valori di tempo per ogni campione
t = [k * Delta for k in range(len(data))]

# Calcola la frequenza di Nyquist
nyquist = 0.5 * fc

# Calcola la frequenza di taglio e banda oscura normalizzata
normal_cutoff = cutoff_freq / nyquist
normal_bo = bo_freq / nyquist

# Freq
cutoff_omega = k*np.tan(np.pi*normal_cutoff)
bo_omega = k*np.tan(np.pi*normal_bo)

# Stima N
cutoff_gain_db = -3
bo_gain_db = -30
cutoff_gain= (10**(cutoff_gain_db / 20))**2
bo_gain= (10**(bo_gain_db / 20))**2

N = math.ceil(0.5*(np.log10(((1 / bo_gain) - 1) / ((1 / cutoff_gain) - 1)) / np.log10(bo_omega / cutoff_omega)))


# Butter analogico
b_analog, a_analog = butter(N=N, Wn=cutoff_freq*np.pi*2, btype='low', analog=True, output='ba')  

# Conversione a digitale 
b, a = bilinear(b_analog, a_analog, fs=fc)

# Calcola poli, zeri e guadagno del filtro
zeros, poles, gain = butter(N=N, Wn=cutoff_freq, btype='low', analog=False, fs=fc, output='zpk')
b_bis, a_bis = butter(N=N, Wn=cutoff_freq, btype='low', analog=False, fs=fc, output='ba')
print(zeros)
print(poles)
print(gain)

print(b_bis, a_bis)


# Define your transfer function coefficients in Z-domain
numerator = b  # Coefficients of the numerator
denominator = a  # Coefficients of the denominator

print(numerator)
print(denominator)

# Generate grid of complex numbers for evaluation
x = np.linspace(-2, 2, 1000)  # Real part
y = np.linspace(-2, 2, 1000)  # Imaginary part
X, Y = np.meshgrid(x, y)
Z = X + 1j * Y

# Evaluate the transfer function at each point in the complex plane
numerator_eval = np.polyval(numerator, Z)
denominator_eval = np.polyval(denominator, Z)
transfer_function = numerator_eval / denominator_eval

# Calculate the magnitude of the transfer function
magnitude_dB = 20 * np.log10(np.abs(transfer_function))

# Plot the magnitude response in the complex plane
fig = plt.figure(figsize=(10, 6))
ax = fig.add_subplot(111, projection='3d')

# Plot
surf = ax.plot_surface(X, Y, magnitude_dB, cmap='viridis')
fig.colorbar(surf, ax=ax, shrink=0.5, aspect=5)

# Set labels
ax.set_xlabel('Real')
ax.set_ylabel('Imaginary')
ax.set_zlabel('Magnitude')
ax.set_title('Magnitude Response in Complex Plane')

plt.show()

# Plot poles and zeros in z-plane
plt.figure(figsize=(6, 6))
plt.plot(np.real(poles), np.imag(poles), 'rx', label='Poli')
plt.plot(np.real(zeros), np.imag(zeros), 'bo', label='Zeri')

# Plot unit circle
theta = np.linspace(0, 2*np.pi, 100)
plt.plot(np.cos(theta), np.sin(theta), 'g--', label='Circonferenza Unitaria')

plt.xlabel('Parte Reale')
plt.ylabel('Parte Immaginaria')
plt.title('Poli e Zeri nel piano z')
plt.grid(True)
plt.legend()
plt.axis('equal')  # Equal aspect ratio
plt.show()



